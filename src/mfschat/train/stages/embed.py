"""Embed 训练：双塔对比学习（InfoNCE + Matryoshka + 难负例）。

数据格式 embedding_triplet：{"query", "positive", "negatives": [...]}。
配置段 embed: {pooling, temperature, matryoshka_dims, projection_dim}。
"""

from __future__ import annotations

from ._common import (
    ListDataset,
    build_training_args,
    load_samples,
    load_tokenizer,
    maybe_muon_optimizers,
    resolve_load_torch_dtype,
    section,
    train_with_resume,
)
from .base import StageConfig, register_stage


def embed_rows(samples) -> list[dict]:
    rows = []
    for s in samples:
        q = (s.prompt or "").strip()
        p = (s.completion or "").strip()
        if not q or not p:
            continue
        negs = [n for n in (s.meta.get("negatives") or []) if isinstance(n, str) and n.strip()]
        rows.append({"query": q, "positive": p, "negatives": negs})
    return rows


class _EmbedCollator:
    """embed collator 的可 pickle 实现（理由同 _common.CausalLmCollator）。"""

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def pad_batch(self, items: list[dict]) -> dict:
        import torch

        maxlen = max(len(it["input_ids"]) for it in items)
        pad_id = self.pad_token_id
        input_ids, attn = [], []
        for it in items:
            ids = list(it["input_ids"])
            mask = [1] * len(ids)
            ids += [pad_id] * (maxlen - len(ids))
            mask += [0] * (maxlen - len(mask))
            input_ids.append(ids)
            attn.append(mask)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }

    def __call__(self, batch: list[dict]) -> dict:
        import torch

        out = {}
        qb = self.pad_batch([b["q"] for b in batch])
        out["q_input_ids"], out["q_attention_mask"] = qb["input_ids"], qb["attention_mask"]
        pb = self.pad_batch([b["p"] for b in batch])
        out["p_input_ids"], out["p_attention_mask"] = pb["input_ids"], pb["attention_mask"]
        # 难负例：K = 本 batch 最大条数；不足的行重复补齐但 mask 掉（不参与 loss）
        k = max((len(b["n"]) for b in batch), default=0)
        if k > 0:
            neg_items = []
            mask_rows = []
            for b in batch:
                ns = b["n"]
                if ns:
                    neg_items.extend([ns[i % len(ns)] for i in range(k)])
                    mask_rows.append(
                        [1] * len(ns) + [0] * (k - len(ns)) if len(ns) < k else [1] * k
                    )
                else:
                    neg_items.extend([b["p"]] * k)  # 占位内容无所谓，会被 mask
                    mask_rows.append([0] * k)
            nb = self.pad_batch(neg_items)
            out["n_input_ids"], out["n_attention_mask"] = nb["input_ids"], nb["attention_mask"]
            out["n_k"] = k
            out["n_mask"] = torch.tensor(mask_rows, dtype=torch.long)
        return out


@register_stage("embed")
def run(cfg: StageConfig) -> None:
    import torch
    from transformers import Trainer

    from mfschat.train.embed_model import build_biencoder, info_nce_loss, matryoshka_info_nce

    data_cfg = section(cfg, "data")
    train_cfg = section(cfg, "train")
    embed_cfg = section(cfg, "embed")
    max_length = int(data_cfg.get("max_length", 512))
    temperature = float(embed_cfg.get("temperature", 0.05))
    mrl_dims = embed_cfg.get("matryoshka_dims")  # list[int] | None

    samples = load_samples(cfg)
    rows = embed_rows(samples)
    if not rows:
        raise ValueError("无有效 embedding 样本（需要 query/positive）")
    print(f"[mfschat][embed] 样本数: {len(rows)}，temperature={temperature}")

    tokenizer = load_tokenizer(cfg.model_name_or_path, section(cfg, "model"))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def enc(text: str) -> dict:
        return tokenizer(text, truncation=True, max_length=max_length, add_special_tokens=True)

    feats = []
    for r in rows:
        feats.append(
            {
                "q": enc(r["query"]),
                "p": enc(r["positive"]),
                "n": [enc(t) for t in r["negatives"]],
            }
        )

    collator = _EmbedCollator(tokenizer.pad_token_id)
    model = build_biencoder(
        cfg.model_name_or_path,
        pooling=embed_cfg.get("pooling", "mean"),
        projection_dim=embed_cfg.get("projection_dim"),
        trust_remote_code=section(cfg, "model").get("trust_remote_code", True),
        # 加载 dtype 与 AMP 标志同出 train_precision 配方（全参 fp16 时
        # fp32 主权重 + AMP fp16），不再用 checkpoint 的原生 dtype 裸奔
        dtype=resolve_load_torch_dtype(cfg, train_cfg),
    )

    args = build_training_args(cfg, train_cfg)
    args.remove_unused_columns = False

    class EmbedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):  # noqa: ANN001
            m = model.module if hasattr(model, "module") else model
            q = m.encode(inputs["q_input_ids"], inputs["q_attention_mask"])
            p = m.encode(inputs["p_input_ids"], inputs["p_attention_mask"])
            n = None
            n_mask = inputs.get("n_mask")
            if "n_input_ids" in inputs:
                bsz = q.size(0)
                k = (
                    int(inputs["n_k"])
                    if not torch.is_tensor(inputs["n_k"])
                    else int(inputs["n_k"].item())
                )
                flat = m.encode(inputs["n_input_ids"], inputs["n_attention_mask"])
                n = flat.view(bsz, k, -1)
            if mrl_dims:
                loss = matryoshka_info_nce(q, p, n, temperature, dims=mrl_dims, n_mask=n_mask)
            else:
                loss = info_nce_loss(q, p, n, temperature, n_mask=n_mask)
            return (loss, None) if return_outputs else loss

    trainer = EmbedTrainer(
        model=model,
        args=args,
        train_dataset=ListDataset(feats),
        data_collator=collator,
        **maybe_muon_optimizers(model, train_cfg),
    )
    train_with_resume(trainer, cfg, train_cfg)
    model.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"[mfschat][embed] 完成，向量模型已保存到 {cfg.output_dir}")


__all__ = ["embed_rows", "run"]
