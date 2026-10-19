"""样本存储：ingest / 去重 / 过滤 / 统计.

SampleStore 是样本管理层的中心容器：格式层产出的 Sample 先 ingest 进来，
在这里做去重、过滤，再交给 mixer / sampler / trainer。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any

from mfschat.data.schema import Modality, Sample


class SampleStore:
    """样本容器."""

    def __init__(self, name: str = "store") -> None:
        self.name = name
        self._samples: list[Sample] = []
        self.n_ingested = 0  # ingest 累计条数（含重复）
        self.n_dedup_removed = 0  # dedup 累计移除条数

    # -- 基本协议 -----------------------------------------------------------
    def __len__(self) -> int:
        return len(self._samples)

    def __iter__(self) -> Iterator[Sample]:
        return iter(self._samples)

    def __getitem__(self, idx: int) -> Sample:
        return self._samples[idx]

    # -- 写入 ---------------------------------------------------------------
    def ingest(self, samples: Iterable[Sample], source: str | None = None) -> int:
        """批量写入；source 写入每条样本的 meta（不覆盖已有值）."""
        n = 0
        for s in samples:
            if source is not None:
                s.meta.setdefault("source", source)
            self._samples.append(s)
            n += 1
        self.n_ingested += n
        return n

    def add(self, sample: Sample) -> None:
        self._samples.append(sample)
        self.n_ingested += 1

    # -- 去重 ---------------------------------------------------------------
    def dedup(self) -> int:
        """按 Sample.fingerprint 去重，保留首次出现；返回移除条数."""
        seen: set[str] = set()
        kept: list[Sample] = []
        removed = 0
        for s in self._samples:
            fp = s.fingerprint()
            if fp in seen:
                removed += 1
                continue
            seen.add(fp)
            kept.append(s)
        self._samples = kept
        self.n_dedup_removed += removed
        return removed

    # -- 过滤 ---------------------------------------------------------------
    def filter(self, pred: Callable[[Sample], bool], name: str | None = None) -> SampleStore:
        """按谓词过滤，返回新 SampleStore（原 store 不变）."""
        out = SampleStore(name=name or f"{self.name}.filtered")
        out.ingest([s for s in self._samples if pred(s)], source=None)
        return out

    # -- 统计 ---------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        """样本数、去重前后数、模态分布、偏好对/补全样本数."""
        modality_counts: dict[str, int] = {}
        n_pref = n_completion = n_chat = 0
        for s in self._samples:
            for m in s.modalities:
                modality_counts[m.value] = modality_counts.get(m.value, 0) + 1
            if s.chosen or s.rejected:
                n_pref += 1
            if s.completion:
                n_completion += 1
            if s.messages:
                n_chat += 1
        return {
            "name": self.name,
            "n_samples": len(self._samples),
            "n_ingested": self.n_ingested,
            "n_dedup_removed": self.n_dedup_removed,
            "modality_counts": modality_counts,
            "n_chat": n_chat,
            "n_preference": n_pref,
            "n_completion": n_completion,
            "has_modality": {m.value: (m in self._all_modalities()) for m in Modality},
        }

    def _all_modalities(self) -> set[Modality]:
        mods: set[Modality] = set()
        for s in self._samples:
            mods |= s.modalities
        return mods

    def to_list(self) -> list[Sample]:
        return list(self._samples)
