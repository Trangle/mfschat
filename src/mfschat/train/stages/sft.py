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

from ._common import (
    build_training_args,
    load_causal_lm,
    load_processor,
    load_tokenizer,
    load_vlm,
    maybe_apply_lora,
    maybe_muon_optimizers,
    msgs_to_dicts,
    pack_tokenized,
    read_records,
    sample_has_images,
    samples_from_records,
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


def _tokenize_mm_samples(samples, tokenizer, processor, max_length: int) -> list[dict]:
    """多模态 SFT 编码：VisionPipeline（image 占位 + labels mask + 视觉特征）."""
    from mfschat.data.pipelines.vision import VisionPipeline

    pipe = VisionPipeline(tokenizer)
    out = []
    for s in samples:
        try:
            ex = pipe.process(s, tokenizer=tokenizer, processor=processor, max_length=max_length)
        except Exception as e:  # noqa: BLE001 - 单样本失败跳过，不中断整批
            print(f"[mfschat][sft] 多模态样本编码失败已跳过: {str(e)[:120]}")
            continue
        if ex and ex.get("input_ids"):
            out.append(ex)
    return out


def _mm_collator(tokenizer):
    """多模态 collator：pad 文本三件套 + 堆叠视觉特征."""
    import torch

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def collate(features: list[dict]) -> dict:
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
                k for k in f if k not in ("input_ids", "labels", "attention_mask", "images")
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
        return batch

    return collate


@register_stage("sft")
def run(cfg: StageConfig) -> None:
    from datasets import Dataset
    from transformers import DataCollatorForLanguageModeling, Trainer

    data_cfg = section(cfg, "data")
    model_cfg = section(cfg, "model")
    train_cfg = section(cfg, "train")

    records = read_records(cfg.data_files)
    samples = samples_from_records(records, data_cfg.get("format", "auto"))
    if not samples:
        raise ValueError("无有效 SFT 样本")

    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    max_length = data_cfg.get("max_length", 4096)
    is_mm = any(sample_has_images(s) for s in samples)
    processor = None
    if is_mm:
        processor = load_processor(cfg.model_name_or_path, model_cfg)
        examples = _tokenize_mm_samples(samples, tokenizer, processor, max_length)
        print(f"[mfschat][sft] 多模态模式：{len(samples)} 样本 -> {len(examples)} 编码")
    else:
        examples = _tokenize_samples(samples, tokenizer, max_length)
    if not examples:
        raise ValueError("tokenize 后无有效样本（可能全被截断/为空）")
    if data_cfg.get("packing") and not is_mm:
        examples = pack_tokenized(examples, max_length)
    print(f"[mfschat][sft] 样本数: {len(samples)} -> tokenized: {len(examples)}")

    if is_mm:
        model = load_vlm(cfg.model_name_or_path, model_cfg)
    else:
        model = load_causal_lm(cfg.model_name_or_path, model_cfg, section(cfg, "parallel"))
    model = maybe_apply_lora(model, cfg)

    args = build_training_args(cfg, train_cfg)
    if is_mm:
        collator = _mm_collator(tokenizer)
    else:
        collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    trainer = Trainer(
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
