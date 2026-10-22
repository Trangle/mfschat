"""Score Centering：抵消训练-推理不一致（TIM）的 drift。

来源：Marek & Ryabinin, "Score Centering Stabilizes Off-policy
Reinforcement Learning" (arXiv:2609.20807) 及其官方仓库
martin-marek/score-centering（MIT）。本模块为 PyTorch 移植。

原理（论文 §3-4）：策略梯度在采样器 q 与训练器 p 不一致（精度/
量化/陈旧/MoE 路由差异）时可分解为 drift + signal：
    E_q[R·s] = E_q[R]·s̄ + Cov_q(R, s)，其中 s̄ = E_q[s] ≠ 0。
drift 项不携带任何"哪条 rollout 更好"的信息，只是把训练器往采样器
方向蒸馏；采样器又是训练器的有偏副本（同步回写），误差在反馈环里
累积放大——这是 TIM 下 RL 崩溃的主因。组中心化（GRPO 的组内减均值）
只能缩小 drift，不能消除（drift 发生在每个前缀上）。

score centering 把每个 token 的 score 换成中心化版本 s − s̄：
    L = -A · (log p_y − Σ_v sg[q_v − ρ·p_v] · log p_v)
其中求和只取采样器的 top-k 头部（k=128 足够，论文 A.4），尾部质量
用训练器分布按比例 ρ = q_tail/p_tail 建模。q == p 时修正项恒为 0
（严格 no-op）。修正是加性的、给定前缀确定性的，可与重要性采样
（TIS/MIS）复合：weight_fn 对 IS 比率做截断/掩码后同时作用于
token 项与中心化项的有效采样质量。

输入约定（与官方实现一致）：float32 logprobs、top-k 头不重归一化、
采样 token 即使不在头部也保留其 logprob。
"""

from __future__ import annotations

from collections.abc import Callable


def tis_weight(r):
    """Truncated IS：比率截断到 2.0（论文 Table 1）。"""
    return r.clamp_max(2.0)


def mis_weight(r):
    """Masked IS：比率落在 [0.5, 5.0] 外时权重为 0。"""
    import torch

    return torch.where((r >= 0.5) & (r <= 5.0), r, torch.zeros_like(r))


def score_centering_loss(
    train_logp,
    samp_logp,
    topk_ids,
    sampled_token,
    samp_token_logp,
    advantage,
    weight_fn: Callable | None = None,
    eps: float = 1e-6,
):
    """逐 token 的 score-centering 损失（返回与 sampled_token 同形状）。

    train_logp: [..., V] 训练器全词表 log_softmax 输出（float32）
    samp_logp: [..., k] 采样器 top-k 的 logprob
    topk_ids: [..., k] 采样器 top-k 的 token id
    sampled_token: [...] 实际采样到的 token id
    samp_token_logp: [...] 采样器对 sampled_token 的 logprob
    advantage: [...]（或可广播）优势，内部 detach
    weight_fn: IS 比率权重函数（tis_weight/mis_weight/None=纯 SC）
    """
    import torch

    if weight_fn is None:
        weight_fn = torch.ones_like
    head_logp = train_logp.gather(-1, topk_ids)
    token_logp = train_logp.gather(-1, sampled_token[..., None])[..., 0]

    p_head, q_head = head_logp.exp(), samp_logp.exp()
    p_tail = (1 - p_head.sum(-1)).clamp_min(eps)
    q_tail = (1 - q_head.sum(-1)).clamp_min(eps)
    rho = q_tail / p_tail

    alpha = rho * weight_fn(1 / rho)
    head_weight = weight_fn((head_logp - samp_logp).exp())
    residual = q_head * head_weight - alpha[..., None] * p_head
    correction = (residual.detach() * head_logp).sum(-1)

    token_weight = weight_fn((token_logp - samp_token_logp).exp())
    return -advantage.detach() * (token_weight.detach() * token_logp - correction)


__all__ = ["mis_weight", "score_centering_loss", "tis_weight"]
