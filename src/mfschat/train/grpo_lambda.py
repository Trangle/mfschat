"""GRPO-λ 的资格迹逐 token 权重（arXiv:2510.00194）。

GRPO-λ（Parthasarathi et al., Huawei/Mila）用 λ-return 改善 GRPO
的信用分配：无 critic 时用组归一化优势近似 TD 误差（δ_t = A^NAE），
策略梯度经资格迹重组后等价于对每个 token 的 score 按迹权重加权。
本模块只算权重（纯函数），grpo stage 的 Trainer 子类把权重乘到
(B,) 优势上展开成 (B, T)——TRL 的 _compute_loss 原生支持逐 token 优势。

权重定义（completion 长度 L，位置 j 从 0 计，迹参数 γλ）：
- recent（经典迹）：w_j = Σ_{l=0}^{L-1-j} (γλ)^l
  ——token j 从其后所有位置的 TD 误差处按 (γλ)^lag 累积资格。
- epsilon（论文的 ε-trace 变体）：w_j = Σ_{t=j}^{L-1} max((γλ)^{t-j}, (γλ)^j)
  ——tr(t,l)=max((γλ)^l, (γλ)^{t-l})，给早期 token 保底权重。
normalize=True 时逐行除以有效位置均值，保持优势整体尺度不变。
"""

from __future__ import annotations


def eligibility_weights(
    lengths: list[int],
    lam: float = 0.9,
    gamma: float = 1.0,
    style: str = "recent",
    normalize: bool = True,
) -> list[list[float]]:
    """返回每行的逐 token 权重（长度与 lengths 对齐，行内长 = L）。"""
    if style not in ("recent", "epsilon"):
        raise ValueError(f"未知迹样式: {style!r}（recent/epsilon）")
    gl = gamma * lam
    out: list[list[float]] = []
    for L in lengths:
        row = []
        for j in range(L):
            if style == "recent":
                w = sum(gl**l for l in range(L - j))  # noqa: E741
            else:
                w = sum(max(gl ** (t - j), gl**j) for t in range(j, L))
            row.append(w)
        if normalize and row:
            mean = sum(row) / len(row)
            if mean > 0:
                row = [w / mean for w in row]
        out.append(row)
    return out


__all__ = ["eligibility_weights"]
