"""文本向量模型（BiEncoder）与对比学习 loss。

范式对齐 EmbeddingGemma / sentence-transformers：
- backbone = HF AutoModel（encoder-only 最佳；decoder-only 亦可，
  配合 last_token pooling）
- pooling: mean（默认）/ cls / last_token
- 可选 projection 到目标维度，末端 L2 归一（cosine = 内积）
- InfoNCE：in-batch 负样本 + 每行显式难负例
- Matryoshka：多截断维度上分别算 InfoNCE 再平均，一次训练多粒度向量

torch 懒导入（模块顶层只有标准库）。
"""

from __future__ import annotations

from typing import Any


def pool(hidden, attention_mask, pooling: str):
    """hidden: (B,T,D)，attention_mask: (B,T) -> (B,D)。纯 torch 函数。"""
    import torch
    import torch.nn.functional as F  # noqa: F401  (保持签名直观)

    if pooling == "cls":
        return hidden[:, 0]
    if pooling == "last_token":
        # 每行最后一个非 pad token
        lens = attention_mask.sum(dim=1) - 1  # (B,)
        idx = torch.arange(hidden.size(0), device=hidden.device)
        return hidden[idx, lens]
    # mean pooling（mask 加权）
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def info_nce_loss(q, p, n=None, temperature: float = 0.05, n_mask=None):
    """InfoNCE loss。

    q, p: (B, D) 已归一化向量；n: (B, K, D) 已归一化难负例或 None；
    n_mask: (B, K) 1=真负例 0=占位（logit 置 -inf，不参与）。
    logits = [q·p^T / τ | q·n / τ]，目标恒为对角位置 arange(B)。
    """
    import torch
    import torch.nn.functional as F

    if temperature <= 0:
        raise ValueError("temperature 必须为正")
    logits = (q @ p.T) / temperature  # (B, B)
    if n is not None and n.numel() > 0:
        hard = torch.einsum("bd,bkd->bk", q, n) / temperature  # (B, K)
        if n_mask is not None:
            hard = hard.masked_fill(n_mask.to(hard.device) <= 0, float("-inf"))
        logits = torch.cat([logits, hard], dim=1)
    targets = torch.arange(q.size(0), device=q.device)
    return F.cross_entropy(logits, targets)


def matryoshka_info_nce(q, p, n=None, temperature: float = 0.05, dims=(64, 128, 256), n_mask=None):
    """Matryoshka 版 InfoNCE：对每个截断维度重归一化后算 loss 再平均。"""
    import torch.nn.functional as F

    dims = sorted({int(d) for d in dims if 0 < int(d) <= q.size(1)})
    if not dims:
        dims = [q.size(1)]
    losses = []
    for d in dims:
        qd = F.normalize(q[:, :d], p=2, dim=-1)
        pd = F.normalize(p[:, :d], p=2, dim=-1)
        nd = F.normalize(n[:, :, :d], p=2, dim=-1) if n is not None else None
        losses.append(info_nce_loss(qd, pd, nd, temperature, n_mask=n_mask))
    import torch

    return torch.stack(losses).mean()


class BiEncoder:
    """双塔向量模型（包装 HF backbone）。不是 nn.Module 子类声明点——

    实际类在 build_biencoder 里动态组装，避免顶层 import torch。
    这里仅作类型与文档锚点。
    """


def build_biencoder(
    model_name_or_path: str,
    pooling: str = "mean",
    projection_dim: int | None = None,
    trust_remote_code: bool = True,
    dtype: Any = None,
):
    """构造 BiEncoder（nn.Module）：encode(text batch) -> (B, D) 归一化向量。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel

    backbone = AutoModel.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
    )
    hidden = backbone.config.hidden_size
    projection = nn.Linear(hidden, projection_dim) if projection_dim else nn.Identity()

    class _BiEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.projection = projection
            self.pooling = pooling
            self.config = backbone.config

        def encode(self, input_ids, attention_mask):
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            v = pool(h, attention_mask, self.pooling)
            v = self.projection(v)
            return F.normalize(v, p=2, dim=-1)

        def forward(self, input_ids, attention_mask):
            return self.encode(input_ids, attention_mask)

        def save_pretrained(self, out_dir: str):
            # 保存 backbone（标准 HF 格式，可被 AutoModel 直接加载）
            self.backbone.save_pretrained(out_dir)
            if isinstance(self.projection, nn.Linear):
                torch.save(
                    self.projection.state_dict(),
                    f"{out_dir}/projection.pt",
                )

    return _BiEncoder()
