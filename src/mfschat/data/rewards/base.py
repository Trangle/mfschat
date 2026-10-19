"""Reward 计算层协议：与 trainer 完全解耦.

约定（借鉴 EasyR1/verl reward function 协议 + slime rm_hub）:
- 每个 reward 函数签名: fn(prompts, completions, **kwargs) -> dict[str, list[float]]
  返回多维分数字典，键如 "overall" / "format" / "accuracy"，trainer 取加权和。
- REWARD_REGISTRY 按名注册，GRPO/PPO 按配置名取用，trainer 不感知实现。
- 规则 reward / RM / verifier / 远端服务都是同一协议的不同实现。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol


class RewardFn(Protocol):
    def __call__(
        self,
        prompts: list[str],
        completions: list[str],
        **kwargs,
    ) -> dict[str, list[float]]: ...


REWARD_REGISTRY: dict[str, Callable] = {}


def register_reward(name: str):
    """@register_reward("math_accuracy") 注册 reward 函数."""

    def deco(fn: Callable) -> Callable:
        REWARD_REGISTRY[name] = fn
        return fn

    return deco


def get_reward(name: str) -> Callable:
    try:
        return REWARD_REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown reward '{name}', available: {sorted(REWARD_REGISTRY)}") from None


def combine_scores(
    scores: dict[str, list[float]],
    weights: dict[str, float] | None = None,
) -> list[float]:
    """多维分数按权重合成 overall."""
    keys = list(scores)
    n = len(scores[keys[0]])
    weights = weights or {k: 1.0 for k in keys}
    total_w = sum(weights.get(k, 0.0) for k in keys) or 1.0
    out = [0.0] * n
    for k in keys:
        w = weights.get(k, 0.0) / total_w
        for i, v in enumerate(scores[k]):
            out[i] += w * v
    return out
