"""数值稳定的 softmax / 交叉熵（Barron et al. 2026, arXiv:2610.31642）。

标准实现（torch / jax 截至 2026-10 实测，torch 2.14 仍未修）有两个 bug：

1. Softmax Collapse（硬目标）：log_softmax 把最大值项的 e^0=1 放进分母
   求和，当目标 logit 领先 margin 超过 dtype 阈值（fp32 约 17.3）时，
   loss 与目标梯度被舍入为恰好 0，且梯度不再和为零。
   例：z=[9,-9,-9]、t=0，F.cross_entropy 给出 loss=0、目标梯度=0、
   梯度和=3.05e-8；正确值应为 loss=3.046e-8、梯度 [-3.046e-8, 1.523e-8, 1.523e-8]。
2. Softmax Cancellation（软目标/蒸馏）：梯度 q-p 由两个分别舍入的概率
   相减得到，学生接近教师时有效数字被抵消殆尽；即使 z_S == z_T，
   两条不同的运算路径也使梯度不为零（实测 ~6e-8 量级），蒸馏时学生
   会无故漂移。

本模块按论文公式实现：
- stable_log_softmax：最大值项不进 LSE 求和（公式 5），用 softplus 合并；
- stable_cross_entropy：以目标为基准的 margin 形式（公式 6），目标梯度
  天然等于非目标梯度之和的相反数，梯度和恒为零；
- stable_soft_target_cross_entropy：前向为标准软目标 CE，梯度按公式 9
  在 log 空间用 expm1/log1p 计算 q-p 并强制零和，z_S == z_T 时梯度恰为 0
  （教师视为常量，不回传梯度）。
"""

from __future__ import annotations


def stable_log_softmax(logits, dim: int = -1):
    """公式 5 的 log_softmax：排除 argmax 项求 margin，再 softplus 合并。"""
    import torch
    import torch.nn.functional as F

    z = logits
    idx = z.argmax(dim=dim, keepdim=True)
    z_max = z.gather(dim, idx)
    is_max = torch.zeros_like(z, dtype=torch.bool).scatter_(dim, idx, True)
    shifted = torch.where(is_max, torch.zeros_like(z), z - z_max)
    others = torch.where(is_max, torch.full_like(z, float("-inf")), shifted)
    m = -torch.logsumexp(others, dim=dim, keepdim=True)
    return shifted - F.softplus(-m)


def stable_softmax(logits, dim: int = -1):
    return stable_log_softmax(logits, dim=dim).exp()


def stable_cross_entropy(
    logits,
    targets,
    ignore_index: int = -100,
    reduction: str = "mean",
    num_items=None,
):
    """公式 6 的硬目标交叉熵（logits [..., V]，targets [...]）。

    目标 logit 只通过与其它 logit 的差进入 loss，其梯度自动等于
    -sum(非目标梯度)，不被舍入吞掉。num_items 给定时按它归一
    （对齐 HF Trainer 梯度累积的 token 计数语义）。
    """
    import torch
    import torch.nn.functional as F

    valid = targets != ignore_index
    t = torch.where(valid, targets, torch.zeros_like(targets))
    z_t = logits.gather(-1, t.unsqueeze(-1)).squeeze(-1)
    diffs = logits - z_t.unsqueeze(-1)
    is_t = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, t.unsqueeze(-1), True)
    diffs = torch.where(is_t, torch.full_like(diffs, float("-inf")), diffs)
    m = -torch.logsumexp(diffs, dim=-1)
    per = F.softplus(-m)
    per = torch.where(valid, per, torch.zeros_like(per))
    if reduction == "sum":
        return per.sum()
    denom = num_items if num_items is not None else valid.sum()
    return per.sum() / denom.clamp(min=1)


class _SoftTargetCEFn:
    """公式 9 的软目标 CE 梯度（autograd.Function 工厂，延迟建类）。"""

    _cls = None

    @classmethod
    def apply(cls, z_s, z_t):
        import torch

        if cls._cls is None:

            class Fn(torch.autograd.Function):
                @staticmethod
                def forward(ctx, z_s, z_t):
                    with torch.no_grad():
                        log_q = stable_log_softmax(z_s)
                        p = stable_softmax(z_t)
                        loss = -(p * log_q).sum(-1)
                    ctx.save_for_backward(z_s.detach(), z_t.detach())
                    return loss

                @staticmethod
                def backward(ctx, grad_out):
                    z_s, z_t = ctx.saved_tensors
                    p = stable_softmax(z_t)
                    q = stable_softmax(z_s)
                    delta = z_s - z_t
                    d = delta - (p * delta).sum(-1, keepdim=True)
                    # expm1 参数截断防溢出；触发截断的行 |s| 必 >= 1，走 q-p 兜底
                    term = torch.where(
                        p > 0, p * torch.expm1(d.clamp(-80.0, 80.0)), torch.zeros_like(p)
                    )
                    s = d - torch.log1p(term.sum(-1, keepdim=True))
                    u = torch.where(s.abs() < 1, p * torch.expm1(s), q - p)
                    g = u - q * u.sum(-1, keepdim=True)  # 强制梯度和为零
                    return g * grad_out.unsqueeze(-1), None

            cls._cls = Fn
        return cls._cls.apply(z_s, z_t)


def stable_soft_target_cross_entropy(z_student, z_teacher, reduction: str = "mean"):
    """软目标交叉熵：前向标准值，梯度为公式 9 的零和修正梯度。

    z_student 与 z_teacher 同形 [..., V]；教师视为常量。
    z_S == z_T 时学生梯度恰好为 0（标准实现因抵消误差不为零）。
    """
    per = _SoftTargetCEFn.apply(z_student, z_teacher)
    if reduction == "sum":
        return per.sum()
    return per.mean()
