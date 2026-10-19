"""采样策略：sequential / random / curriculum.

- sequential: 保持原序
- random:     全局 shuffle（seed 可复现）
- curriculum: 按 meta["difficulty"] 升序（缺失按 0；reverse=True 降序）
"""

from __future__ import annotations

import random

from mfschat.data.schema import Sample

STRATEGIES = ("sequential", "random", "curriculum")


class Sampler:
    """样本排序器：order(samples) -> 排好序的 list[Sample]."""

    def __init__(self, strategy: str = "random", seed: int = 42, reverse: bool = False) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}, choose from {STRATEGIES}")
        self.strategy = strategy
        self.seed = seed
        self.reverse = reverse

    def order(self, samples: list[Sample]) -> list[Sample]:
        if self.strategy == "sequential":
            out = list(samples)
        elif self.strategy == "random":
            rng = random.Random(self.seed)
            out = rng.sample(list(samples), len(samples))
        else:  # curriculum
            out = sorted(samples, key=lambda s: float(s.meta.get("difficulty", 0) or 0))
        if self.reverse:
            out = out[::-1]
        return out

    def batches(self, samples: list[Sample], batch_size: int):
        """按策略排序后切 batch."""
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        ordered = self.order(samples)
        for i in range(0, len(ordered), batch_size):
            yield ordered[i : i + batch_size]


def make_sampler(strategy: str = "random", seed: int = 42, **kwargs) -> Sampler:
    return Sampler(strategy=strategy, seed=seed, **kwargs)
