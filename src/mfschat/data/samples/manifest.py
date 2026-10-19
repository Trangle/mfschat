"""数据集清单：记录一次数据准备的可复现元信息.

DatasetManifest 记录：来源文件（路径/格式/条数）、总样本数、模态分布、
去重前后数量、创建时间；to_yaml()/save() 落盘，load() 读回。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mfschat.data.samples.store import SampleStore


@dataclass
class SourceInfo:
    path: str
    format: str
    n_samples: int


@dataclass
class DatasetManifest:
    name: str
    sources: list[SourceInfo] = field(default_factory=list)
    n_samples: int = 0
    n_before_dedup: int = 0
    n_dedup_removed: int = 0
    modality_counts: dict[str, int] = field(default_factory=dict)
    created_at: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        name: str,
        store: SampleStore,
        sources: list[SourceInfo] | None = None,
        n_before_dedup: int = 0,
        meta: dict[str, Any] | None = None,
    ) -> DatasetManifest:
        stats = store.stats()
        return cls(
            name=name,
            sources=sources or [],
            n_samples=stats["n_samples"],
            n_before_dedup=n_before_dedup or stats["n_ingested"],
            n_dedup_removed=stats["n_dedup_removed"],
            modality_counts=stats["modality_counts"],
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            meta=meta or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self) -> str:
        from yaml import safe_dump

        return safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_yaml(), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> DatasetManifest:
        from yaml import safe_load

        d = safe_load(Path(path).read_text(encoding="utf-8"))
        d["sources"] = [SourceInfo(**s) for s in d.get("sources", [])]
        return cls(**d)
