"""多源混合：按权重把多个 SampleStore 混成一个训练流.

- weights 自动归一化；mode="proportional" 按比例分配条数，
  mode="round_robin" 用平滑加权轮询（smooth WRR）逐条取。
- 空源（0 样本）的权重被忽略并重新归一化。
"""

from __future__ import annotations

import random
from collections.abc import Iterable

from mfschat.data.samples.store import SampleStore
from mfschat.data.schema import Sample


class Mixer:
    """多数据源按权重混合."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._sources: list[tuple[str, SampleStore, float]] = []

    def add_source(self, name: str, store: SampleStore, weight: float) -> None:
        if weight < 0:
            raise ValueError(f"weight must be >= 0, got {weight}")
        self._sources.append((name, store, weight))

    @property
    def sources(self) -> list[tuple[str, SampleStore, float]]:
        return list(self._sources)

    def normalized_weights(self) -> list[tuple[str, float]]:
        """归一化权重（跳过空源）；总权重为 0 时抛错."""
        items = [(n, s, w) for n, s, w in self._sources if len(s) > 0 and w > 0]
        total = sum(w for _, _, w in items)
        if total <= 0:
            raise ValueError("no non-empty source with positive weight")
        return [(n, w / total) for n, _, w in items]

    # -- 对外 ---------------------------------------------------------------
    def mix(self, n: int, mode: str = "proportional") -> list[Sample]:
        """混合出 n 条样本."""
        if n <= 0:
            return []
        if mode == "proportional":
            return self._mix_proportional(n)
        if mode == "round_robin":
            return self._mix_round_robin(n)
        raise ValueError(f"unknown mix mode: {mode!r} (proportional/round_robin)")

    def iter_infinite(self, mode: str = "round_robin") -> Iterable[Sample]:
        """无限混合迭代器（trainer 流式消费用）."""
        if mode != "round_robin":
            raise ValueError("iter_infinite only supports round_robin")
        gen = self._smooth_wrr()
        while True:
            yield next(gen)

    # -- 按比例 --------------------------------------------------------------
    def _mix_proportional(self, n: int) -> list[Sample]:
        weights = self.normalized_weights()
        counts = self._apportion(n, [w for _, w in weights])
        rng = random.Random(self.seed)
        out: list[Sample] = []
        for (name, _), c in zip(weights, counts):
            store = self._store_by_name(name)
            idx = rng.sample(range(len(store)), min(c, len(store)))
            out.extend(store[i] for i in idx)
        rng.shuffle(out)
        return out

    @staticmethod
    def _apportion(n: int, weights: list[float]) -> list[int]:
        """最大余数法把 n 按权重分配为整数（和恰好为 n）."""
        raw = [n * w for w in weights]
        counts = [int(x) for x in raw]
        rest = n - sum(counts)
        order = sorted(range(len(weights)), key=lambda i: raw[i] - counts[i], reverse=True)
        for i in order[:rest]:
            counts[i] += 1
        return counts

    def _store_by_name(self, name: str) -> SampleStore:
        for n, s, _ in self._sources:
            if n == name:
                return s
        raise KeyError(name)

    # -- 平滑加权轮询 ----------------------------------------------------------
    def _mix_round_robin(self, n: int) -> list[Sample]:
        gen = self._smooth_wrr()
        return [next(gen) for _ in range(n)]

    def _smooth_wrr(self) -> Iterable[Sample]:
        """平滑加权轮询生成器：权重大的源更均匀地穿插，而非扎堆."""
        weights = self.normalized_weights()
        stores = [(name, self._store_by_name(name), w) for name, w in weights]
        curs = {name: 0.0 for name, _, _ in stores}
        ptrs = {name: 0 for name, _, _ in stores}
        total_w = sum(w for _, _, w in stores)
        rng = random.Random(self.seed)
        # 每个源内部先 shuffle，保证轮询不总是取同一批
        orders = {name: rng.sample(range(len(s)), len(s)) for name, s, _ in stores}
        while True:
            best = None
            for name, _, w in stores:
                curs[name] += w
                if best is None or curs[name] > curs[best]:
                    best = name
            curs[best] -= total_w
            s = self._store_by_name(best)
            i = orders[best][ptrs[best] % len(s)]
            ptrs[best] += 1
            yield s[i]
