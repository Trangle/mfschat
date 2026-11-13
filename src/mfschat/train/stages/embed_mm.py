"""Embed-MM 训练：多模态双塔对比学习（CLIP 式对称 InfoNCE）。

数据格式 mm_pair：任意两模态成对，如
  {"image": "a.jpg", "text": "一只猫"} / {"audio": "a.wav", "text": "..."}
配置段 embed_mm:
  pair: image_text（默认，按记录 meta.pair 亦可逐行不同——同一 batch 须同构）
  model_text / model_image / model_audio: 各塔模型路径（缺省用主 model）
  shared_dim / temperature
"""

from __future__ import annotations

from ._common import (
    ListDataset,
    build_training_args,
    load_samples,
    maybe_muon_optimizers,
    resolve_load_torch_dtype,
    section,
    train_with_resume,
)
from .base import StageConfig, register_stage


def _load_audio(path: str):
    """读 wav -> float32 单声道 numpy。优先 soundfile，回退标准库 wave。"""
    import numpy as np

    try:
        import soundfile as sf

        data, _sr = sf.read(path, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        return np.asarray(data, dtype=np.float32)
    except ImportError:
        import wave

        with wave.open(path, "rb") as w:
            n = w.getnframes()
            raw = w.readframes(n)
            ch, sw = w.getnchannels(), w.getsampwidth()
        if sw != 2:
            raise ValueError(f"仅支持 16bit wav（无 soundfile 时），got sampwidth={sw}")
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        return arr


def _get_processor(model_path: str, modality: str, trust_remote_code: bool):
    """按模态取处理器：text->tokenizer，image->image processor，audio->feature extractor。"""
    if modality == "text":
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    if modality == "image":
        try:
            from transformers import AutoImageProcessor

            return AutoImageProcessor.from_pretrained(
                model_path, trust_remote_code=trust_remote_code
            )
        except Exception:
            from transformers import AutoProcessor

            return AutoProcessor.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    from transformers import AutoFeatureExtractor

    try:
        return AutoFeatureExtractor.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    except Exception:
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained(model_path, trust_remote_code=trust_remote_code)


class _EmbedMmCollator:
    """embed_mm collator 的可 pickle 实现（理由同 _common.CausalLmCollator）。"""

    def __init__(self, mod_a, mod_b):
        self.mod_a = mod_a
        self.mod_b = mod_b

    def collate_side(self, items: list[dict], modality: str) -> dict:
        import numpy as np
        import torch

        if modality == "text":
            maxlen = max(len(it["input_ids"]) for it in items)
            pad_id = 0
            input_ids, attn = [], []
            for it in items:
                ids = list(it["input_ids"])
                input_ids.append(ids + [pad_id] * (maxlen - len(ids)))
                attn.append([1] * len(ids) + [0] * (maxlen - len(ids)))
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn, dtype=torch.long),
            }
        if modality == "image":
            px = []
            for it in items:
                arr = np.asarray(it["pixel_values"])
                if arr.ndim == 4 and arr.shape[0] == 1:  # 处理器自带 batch 维
                    arr = arr[0]
                px.append(arr)
            return {"pixel_values": torch.tensor(np.stack(px), dtype=torch.float32)}
        vals = [np.asarray(it["input_values"]).squeeze() for it in items]
        maxlen = max(len(v) for v in vals)
        padded = np.zeros((len(vals), maxlen), dtype=np.float32)
        for i, v in enumerate(vals):
            padded[i, : len(v)] = v
        return {"input_values": torch.tensor(padded, dtype=torch.float32)}

    def __call__(self, batch: list[dict]) -> dict:
        return {
            "a": self.collate_side([b["a"] for b in batch], self.mod_a),
            "b": self.collate_side([b["b"] for b in batch], self.mod_b),
        }


@register_stage("embed_mm")
def run(cfg: StageConfig) -> None:
    from transformers import Trainer

    from mfschat.train.mm_embed_model import build_dual_tower, clip_loss

    data_cfg = section(cfg, "data")
    train_cfg = section(cfg, "train")
    mm_cfg = section(cfg, "embed_mm")
    model_cfg = section(cfg, "model")
    trust = model_cfg.get("trust_remote_code", True)
    temperature = float(mm_cfg.get("temperature", 0.05))
    max_length = int(data_cfg.get("max_length", 512))
    pair_cfg = mm_cfg.get("pair", "image_text")
    mod_a, mod_b = pair_cfg.split("_")

    samples = load_samples(cfg)
    rows = []
    for s in samples:
        refs = s.meta.get("refs") or {}
        if mod_a in refs and mod_b in refs:
            rows.append({"a": refs[mod_a], "b": refs[mod_b]})
    if not rows:
        raise ValueError(f"无有效 mm_pair 样本（pair={pair_cfg}）")
    print(f"[mfschat][embed_mm] 样本数: {len(rows)}，pair={pair_cfg}")

    def tower_model(modality: str) -> str:
        return mm_cfg.get(f"model_{modality}") or cfg.model_name_or_path

    proc_a = _get_processor(tower_model(mod_a), mod_a, trust)
    proc_b = _get_processor(tower_model(mod_b), mod_b, trust)
    for proc in (proc_a, proc_b):
        if hasattr(proc, "pad_token") and proc.pad_token is None and hasattr(proc, "eos_token"):
            proc.pad_token = proc.eos_token

    from PIL import Image

    def encode_one(proc, modality: str, ref):
        if modality == "text":
            return proc(str(ref), truncation=True, max_length=max_length)
        if modality == "image":
            img = ref if hasattr(ref, "size") else Image.open(str(ref)).convert("RGB")
            return proc(images=img, return_tensors=None)
        # audio
        wave_arr = _load_audio(str(ref))
        return proc(wave_arr, sampling_rate=16000, return_tensors=None)

    feats = [
        {"a": encode_one(proc_a, mod_a, r["a"]), "b": encode_one(proc_b, mod_b, r["b"])}
        for r in rows
    ]

    collator = _EmbedMmCollator(mod_a, mod_b)
    model = build_dual_tower(
        tower_model(mod_a),
        mod_a,
        tower_model(mod_b),
        mod_b,
        shared_dim=mm_cfg.get("shared_dim"),
        trust_remote_code=trust,
        # 双塔 dtype 与 AMP 标志同出 train_precision 配方：此前塔按
        # checkpoint 原生 dtype（bf16）加载，与 fp32 的 pixel_values /
        # AMP fp16 混算直接报 dtype mismatch（2026-10-30 Colab v9）
        dtype=resolve_load_torch_dtype(cfg, train_cfg),
    )

    args = build_training_args(cfg, train_cfg)
    args.remove_unused_columns = False

    class MMTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):  # noqa: ANN001
            m = model.module if hasattr(model, "module") else model
            va, vb = m.encode_a(inputs["a"]), m.encode_b(inputs["b"])
            loss = clip_loss(va, vb, temperature)
            return (loss, None) if return_outputs else loss

    trainer = MMTrainer(
        model=model,
        args=args,
        train_dataset=ListDataset(feats),
        data_collator=collator,
        **maybe_muon_optimizers(model, train_cfg),
    )
    train_with_resume(trainer, cfg, train_cfg)
    model.save_pretrained(cfg.output_dir)
    print(f"[mfschat][embed_mm] 完成，双塔已保存到 {cfg.output_dir}")


__all__ = ["run"]
