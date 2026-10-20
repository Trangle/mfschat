"""检索评估：给定 query/文档向量与相关性标注，算 Recall@K / NDCG@K / MRR。

纯函数（numpy），与训练解耦：embed 模型导出向量后离线评估。
"""

from __future__ import annotations

import numpy as np


def rank_metrics(
    q_emb: np.ndarray,
    d_emb: np.ndarray,
    relevant: list[set[int]],
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict:
    """q_emb: (Q, D)，d_emb: (N, D)，relevant[i] = query i 的相关文档下标集合。

    向量需已 L2 归一（内积 = cosine）。返回 {recall@k, ndcg@k, mrr}。
    """
    if q_emb.shape[0] != len(relevant):
        raise ValueError("queries 数与 relevant 长度不一致")
    sims = q_emb @ d_emb.T  # (Q, N)
    order = np.argsort(-sims, axis=1)
    max_k = max(ks)
    out: dict[str, float] = {}
    recalls = {k: [] for k in ks}
    ndcgs = {k: [] for k in ks}
    rr = []
    for i, rel in enumerate(relevant):
        if not rel:
            continue
        ranked = order[i, :max_k]
        hits = np.array([1.0 if int(d) in rel else 0.0 for d in ranked])
        for k in ks:
            recalls[k].append(hits[:k].sum() / len(rel))
            dcg = sum(h / np.log2(j + 2) for j, h in enumerate(hits[:k]))
            ideal = sorted([1.0] * min(len(rel), k), reverse=True)
            idcg = sum(h / np.log2(j + 2) for j, h in enumerate(ideal))
            ndcgs[k].append(dcg / idcg if idcg > 0 else 0.0)
        pos = np.nonzero(hits)[0]
        rr.append(1.0 / (pos[0] + 1) if len(pos) else 0.0)
    for k in ks:
        out[f"recall@{k}"] = float(np.mean(recalls[k])) if recalls[k] else 0.0
        out[f"ndcg@{k}"] = float(np.mean(ndcgs[k])) if ndcgs[k] else 0.0
    out["mrr"] = float(np.mean(rr)) if rr else 0.0
    return out


def encode_texts(
    model_path: str,
    texts: list[str],
    pooling: str = "mean",
    batch_size: int = 32,
    max_length: int = 512,
) -> np.ndarray:
    """用 BiEncoder 编码文本列表 -> (N, D) float32 归一化向量。"""
    import torch
    from transformers import AutoTokenizer

    from mfschat.train.embed_model import build_biencoder

    model = build_biencoder(model_path, pooling=pooling)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            v = model.encode(enc["input_ids"], enc["attention_mask"])
            vecs.append(v.cpu().numpy())
    return np.concatenate(vecs, axis=0).astype(np.float32)
