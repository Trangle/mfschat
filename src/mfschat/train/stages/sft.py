"""SFT stage：transformers Trainer + DataCollatorForLanguageModeling.

labels mask：优先用 mfschat.data.pipelines.TextPipeline（另一 agent 并行开发，
duck-typing 探测），不可用则用 _common.tokenize_sft_example 精确切分法。

cfg.extra 参数（-> 默认值）：
    model.dtype: bfloat16 | float16 | float32 -> bfloat16
    model.attn_implementation: auto | sdpa | flash_attention_2 | eager -> auto
        （auto 由 transformers 选择；指定值失败自动降级 sdpa -> eager）
    model.trust_remote_code: bool -> True
    data.format: auto | sharegpt | alpaca | openai_messages | pretrain_text -> auto
    data.max_length: int -> 4096
    data.packing: bool -> False
    lora.finetuning_type: full | lora | qlora | dora | rslora | pissa | freeze -> full
        （非 full 时调用 mfschat.train.lora.init_adapter(model, lora_cfg)）
    lora.lora_rank / lora_alpha / lora_dropout / lora_target / use_unsloth
        -> 由 mfschat.train.lora 模块解释
    train.lr -> 2e-4 | train.epochs -> 3 | train.batch_size -> 2
    train.grad_accum -> 8 | train.warmup_ratio -> 0.03
    train.logging_steps -> 10 | train.save_steps -> 500
    train.gradient_checkpointing -> False | train.seed -> 42
    train.report_to: none | tensorboard | wandb -> none
    train.optim: adamw_torch | muon -> adamw_torch
        （muon 时矩阵参数用 Muon 大 lr=muon_lr（默认 lr*100），其余走 AdamW）
    多模态：样本含图片时自动走 VisionPipeline + processor + _mm_collator，
        模型用 load_vlm 加载（model.auto_class 可指定 transformers 类名）。
    parallel.backend: deepspeed | none -> deepspeed
    parallel.zero_stage: 1 | 2 | 3 -> 2
    parallel.cpu_offload: bool -> False
"""

from __future__ import annotations

from typing import Any

from ._common import (
    build_training_args,
    load_causal_lm,
    load_processor,
    load_samples,
    load_tokenizer,
    load_vlm,
    make_stable_ce_trainer,
    maybe_apply_lora,
    maybe_muon_optimizers,
    msgs_to_dicts,
    pack_to_blocks,
    resolve_attn_implementation,
    section,
    tokenize_sft_example,
    train_with_resume,
)
from .base import StageConfig, register_stage


def _tokenize_samples(samples, tokenizer, max_length: int) -> list[dict]:
    # 优先用数据管道层的 TextPipeline（并行开发中，duck-typing 探测）
    try:
        from mfschat.data.pipelines import TextPipeline  # type: ignore

        pipe = TextPipeline(tokenizer, max_length=max_length)
        for meth in ("encode_with_labels_mask", "encode_for_sft", "encode"):
            if hasattr(pipe, meth):
                out = [getattr(pipe, meth)(s) for s in samples]
                return [e for e in out if e]
    except (ImportError, AttributeError, TypeError):
        pass
    out = []
    for s in samples:
        ex = tokenize_sft_example(msgs_to_dicts(s.messages), tokenizer, max_length)
        if ex:
            out.append(ex)
    return out


def _sample_media_kind(s) -> str | None:
    """样本的媒体类型：audio > video > image（按样本字段与 content block 判断）。"""
    from mfschat.data.schema import Modality

    kinds = set()
    if getattr(s, "audios", None):
        kinds.add("audio")
    if getattr(s, "videos", None):
        kinds.add("video")
    if getattr(s, "images", None):
        kinds.add("image")
    for m in getattr(s, "messages", []) or []:
        for b in getattr(m, "content", []) or []:
            mod = getattr(b, "modality", None)
            if mod == Modality.AUDIO:
                kinds.add("audio")
            elif mod == Modality.VIDEO:
                kinds.add("video")
            elif mod == Modality.IMAGE:
                kinds.add("image")
    for kind in ("audio", "video", "image"):
        if kind in kinds:
            return kind
    return None


def _tokenize_mm_samples(samples, tokenizer, processor, max_length: int) -> list[dict]:
    """多模态 SFT 编码：按样本媒体类型分派 Vision/Audio/VideoPipeline。

    音频/视频 pipeline 产出原始 payload（audios/videos），由 collator 在
    batch 级用 processor 转换（feature_extractor / video 处理）。
    """
    from mfschat.data.pipelines.audio import AudioPipeline
    from mfschat.data.pipelines.video import VideoPipeline
    from mfschat.data.pipelines.vision import VisionPipeline

    pipes: dict[str, Any] = {}

    def pipe_for(kind: str):
        if kind not in pipes:
            if kind == "audio":
                pipes[kind] = AudioPipeline()
            elif kind == "video":
                pipes[kind] = VideoPipeline()
            else:
                pipes[kind] = VisionPipeline(tokenizer)
        return pipes[kind]

    out = []
    for s in samples:
        kind = _sample_media_kind(s) or "image"
        try:
            ex = pipe_for(kind).process(
                s, tokenizer=tokenizer, processor=processor, max_length=max_length
            )
        except Exception as e:  # noqa: BLE001 - 单样本失败跳过，不中断整批
            print(f"[mfschat][sft] 多模态样本编码失败已跳过: {str(e)[:120]}")
            continue
        if ex and ex.get("input_ids"):
            out.append(ex)
    return out


class _MmCollator:
    """_mm_collator 的可 pickle 实现（理由同 _common.CausalLmCollator）。

    多模态 collator：pad 文本三件套 + 媒体特征。

    - processor 已编码的张量键（pixel_values 等）：逐样本堆叠；
    - audios 原始 payload：batch 级过 feature_extractor -> input_features；
    - videos 原始 payload：batch 级过 processor(videos=...) ->
      pixel_values_videos / video_grid_thw（不支持时退化为帧图 pixel_values）。
    """

    def __init__(self, tokenizer, processor=None) -> None:
        self.processor = processor
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def __call__(self, features: list[dict]) -> dict:
        import torch

        pad_id = self.pad_id
        processor = self.processor
        batch: dict[str, object] = {}
        for key in ("input_ids", "labels", "attention_mask"):
            vals = [f[key] for f in features if key in f and f[key] is not None]
            if not vals:
                continue
            max_len = max(len(v) for v in vals)
            pad_val = -100 if key == "labels" else (0 if key == "attention_mask" else pad_id)
            batch[key] = torch.tensor(
                [list(v) + [pad_val] * (max_len - len(v)) for v in vals],
                dtype=torch.long,
            )
        # 视觉特征：processor 返回 np 数组，逐样本堆叠。
        # 不同样本分辨率/图片数不同会导致形状不一致，此时明确报错
        # （混分辨率 batch 需先统一预处理），不静默丢弃。
        vis_keys = set()
        for f in features:
            vis_keys.update(
                k
                for k in f
                if k not in ("input_ids", "labels", "attention_mask", "images", "audios", "videos")
            )
        for key in sorted(vis_keys):
            vals = [f[key] for f in features if key in f]
            try:
                batch[key] = torch.stack([torch.as_tensor(v) for v in vals])
            except Exception as e:  # noqa: BLE001
                raise ValueError(
                    f"多模态 collate 失败：各样本 '{key}' 形状不一致 "
                    f"（{[getattr(v, 'shape', None) for v in vals]}），"
                    f"请统一图片分辨率/数量。原始错误：{e}"
                ) from e
        _add_audio_features(batch, features, processor)
        _add_video_features(batch, features, processor)
        return batch


def _mm_collator(tokenizer, processor=None) -> _MmCollator:
    return _MmCollator(tokenizer, processor)


def _add_audio_features(batch: dict, features: list[dict], processor) -> None:
    """audios payload -> input_features（batch 级 feature_extractor）。"""
    import torch

    arrays: list = []
    srs: set[int] = set()
    for f in features:
        for a in f.get("audios") or []:
            arrays.append(a["array"])
            srs.add(int(a.get("sampling_rate", 16000)))
    if not arrays:
        return
    if processor is None:
        raise ValueError("音频样本需要 processor（含 feature_extractor），但未提供")
    fe = getattr(processor, "feature_extractor", processor)
    enc = fe(
        arrays,
        sampling_rate=(next(iter(srs)) if len(srs) == 1 else 16000),
        return_tensors="pt",
    )
    if "input_features" in enc:
        batch["input_features"] = torch.as_tensor(enc["input_features"])
    if "attention_mask" in enc:
        batch["feature_attention_mask"] = torch.as_tensor(enc["attention_mask"])


def _add_video_features(batch: dict, features: list[dict], processor) -> None:
    """videos payload -> pixel_values_videos/video_grid_thw（或退化帧图）。"""
    import torch

    videos: list = []
    for f in features:
        for v in f.get("videos") or []:
            videos.append(v["frames"])
    if not videos:
        return
    if processor is None:
        raise ValueError("视频样本需要 processor，但未提供")
    try:
        enc = processor(videos=videos, return_tensors="pt")
        merged = {k: v for k, v in enc.items() if hasattr(v, "shape")}
        if not merged:
            raise ValueError("processor(videos=...) 未返回张量")
        for k, v in merged.items():
            batch[k] = torch.as_tensor(v)
        return
    except Exception:
        pass  # 退化：帧当图片走 image_processor
    frames = [fr for vid in videos for fr in vid]
    ip = getattr(processor, "image_processor", processor)
    enc = ip(images=frames, return_tensors="pt")
    if "pixel_values" in enc:
        pv = torch.as_tensor(enc["pixel_values"])
        batch["pixel_values"] = (
            torch.cat([batch["pixel_values"], pv], dim=0) if "pixel_values" in batch else pv
        )


@register_stage("sft")
def run(cfg: StageConfig) -> None:
    from datasets import Dataset
    from transformers import DataCollatorForLanguageModeling

    data_cfg = section(cfg, "data")
    model_cfg = section(cfg, "model")
    train_cfg = section(cfg, "train")

    samples = load_samples(cfg)
    if not samples:
        raise ValueError("无有效 SFT 样本")

    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    max_length = data_cfg.get("max_length", 4096)
    is_mm = any(_sample_media_kind(s) for s in samples)
    processor = None
    if is_mm:
        processor = load_processor(cfg.model_name_or_path, model_cfg)
        examples = _tokenize_mm_samples(samples, tokenizer, processor, max_length)
        print(f"[mfschat][sft] 多模态模式：{len(samples)} 样本 -> {len(examples)} 编码")
    else:
        examples = _tokenize_samples(samples, tokenizer, max_length)
    if not examples:
        raise ValueError("tokenize 后无有效样本（可能全被截断/为空）")
    # packing（定长块 + 分组隔离）：样本整体装入 max_length 定长块
    # （填满显存、步长可预测）；position_ids 按样本重置，FA2/FA3 按
    # position_ids 生成 cu_seqlens 走 varlen——注意力 block-diagonal
    # 不跨样本；样本内多轮 labels 的锯齿（非 assistant 段 -100）保留，
    # 样本首 token label 置 -100 切断跨界 loss。旧做法（拼长序列 +
    # attention 全开）会让后样本 attend 前样本，与推理上下文不一致。
    # 非 FA 时仅 position 隔离、注意力仍跨样本（打印告警）。
    packing = bool(data_cfg.get("packing")) and not is_mm
    if packing:
        attn_impl = resolve_attn_implementation(model_cfg.get("attn_implementation", "auto"))
        if attn_impl not in (
            "flash_attention_2",
            "flash_attention_3",
            "flash_attention_4",
        ):
            print(
                "[mfschat][sft] 警告：packing 建议配合 attn_implementation="
                f"flash_attention_2（当前 {attn_impl}），否则注意力仍会跨样本"
            )
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        examples = pack_to_blocks(examples, max_length, pad_id)
        print(f"[mfschat][sft] packing：{len(examples)} 个定长块（块长 {max_length}）")
    print(f"[mfschat][sft] 样本数: {len(samples)} -> tokenized: {len(examples)}")

    if is_mm:
        model = load_vlm(cfg.model_name_or_path, model_cfg, cfg=cfg, train_cfg=train_cfg)
    else:
        model = load_causal_lm(
            cfg.model_name_or_path,
            model_cfg,
            section(cfg, "parallel"),
            cfg=cfg,
            train_cfg=train_cfg,
        )
    model = maybe_apply_lora(model, cfg)

    args = build_training_args(cfg, train_cfg)
    if is_mm:
        collator = _mm_collator(tokenizer, processor)
    elif packing:
        from transformers import default_data_collator

        collator = default_data_collator  # 块已定长，堆叠并透传 position_ids
    else:
        collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    trainer = make_stable_ce_trainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(examples),
        data_collator=collator,
        processing_class=tokenizer,
        **maybe_muon_optimizers(model, train_cfg),
    )
    train_with_resume(trainer, cfg, train_cfg)
    trainer.save_model(cfg.output_dir)
    print(f"[mfschat][sft] 完成，模型已保存到 {cfg.output_dir}")
