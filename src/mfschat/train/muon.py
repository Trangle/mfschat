"""Muon 优化器（MomentUm Orthogonalized by Newton-schulz）.

Keller Jordan 的参考实现思路：对 2D 权重矩阵，动量 -> Newton-Schulz
迭代正交化（谱归一化）-> 更新；其余参数（embedding / norm / bias 等）
走 AdamW。注意 Muon 对矩阵参数通常用比 AdamW 更大的 lr（如 0.02）。

torch 只在函数内懒导入，裸环境 import 本模块不报错。
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def zeropower_via_newton_schulz(G, steps: int = 5):
    """Newton-Schulz 迭代求矩阵符号函数（正交化），G: 2D。"""

    assert G.ndim == 2, f"需要 2D 矩阵，got shape {tuple(G.shape)}"
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    n = X.norm()
    if n > 0:
        X = X / n
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.to(G.dtype)


class Muon:
    """混合优化器：2D 大矩阵用 Muon 更新，其余参数用 AdamW。

    用法：optim = Muon(model.parameters(), lr=0.02, adam_lr=3e-4)
    与 HF Trainer 配合：trainer(..., optimizers=(optim, None))，
    此时 Trainer 会按自己的 scheduler 逻辑创建 lr scheduler。
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 0.02,
        adam_lr: float | None = None,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adam_betas=(0.9, 0.95),
        adam_eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        muon_params, adam_params = [], []
        for p in params:
            if not getattr(p, "requires_grad", False):
                continue
            # 2D 且足够大的矩阵走 Muon（含 LoRA 的 A/B 矩阵）
            if p.ndim == 2 and p.numel() >= 128:
                muon_params.append(p)
            else:
                adam_params.append(p)
        self.muon_params = muon_params
        self.param_groups = [
            {"params": muon_params, "lr": lr, "momentum": momentum},
        ]
        if adam_params:
            self.param_groups.append(
                {
                    "params": adam_params,
                    "lr": adam_lr if adam_lr is not None else lr,
                    "betas": adam_betas,
                    "eps": adam_eps,
                }
            )
        self.state: dict[Any, Any] = {}
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.weight_decay = weight_decay
        self.defaults = {"lr": lr}

    def zero_grad(self, set_to_none: bool = True):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.zero_()

    def step(self, closure=None):
        import torch

        loss = closure() if closure is not None else None
        with torch.no_grad():
            # --- Muon 组 ---
            g0 = self.param_groups[0]
            for p in g0["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state.setdefault(p, {})
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buf = state["momentum_buffer"]
                buf.mul_(g0["momentum"]).add_(grad)
                update = buf.clone()
                if self.nesterov:
                    update.mul_(g0["momentum"]).add_(grad)
                update = zeropower_via_newton_schulz(update, self.ns_steps)
                # Muon 习惯按 fan_in 缩放；这里用 sqrt(max(1, n/m)) 的温和版本
                scale = max(1.0, p.shape[1] / p.shape[0]) ** 0.5
                if self.weight_decay:
                    p.mul_(1 - g0["lr"] * self.weight_decay)
                p.add_(update * scale, alpha=-g0["lr"])
            # --- AdamW 组 ---
            if len(self.param_groups) > 1:
                g1 = self.param_groups[1]
                for p in g1["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    state = self.state.setdefault(p, {})
                    if "exp_avg" not in state:
                        state["exp_avg"] = torch.zeros_like(grad)
                        state["exp_avg_sq"] = torch.zeros_like(grad)
                        state["step"] = 0
                    state["step"] += 1
                    b1, b2 = g1["betas"]
                    state["exp_avg"].mul_(b1).add_(grad, alpha=1 - b1)
                    state["exp_avg_sq"].mul_(b2).addcmul_(grad, grad, value=1 - b2)
                    bias1 = 1 - b1 ** state["step"]
                    bias2 = 1 - b2 ** state["step"]
                    denom = (state["exp_avg_sq"].sqrt() / (bias2**0.5)).add_(g1["eps"])
                    step_size = g1["lr"] / bias1
                    if self.weight_decay:
                        p.mul_(1 - g1["lr"] * self.weight_decay)
                    p.addcdiv_(state["exp_avg"], denom, value=-step_size)
        return loss

    def state_dict(self):
        return {
            "state": self.state,
            "param_groups": [
                {k: v for k, v in g.items() if k != "params"} for g in self.param_groups
            ],
        }

    def load_state_dict(self, sd):
        self.state.update(sd.get("state", {}))
