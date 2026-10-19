"""Pipeline 基类：Sample -> 模型输入 dict.

- 按模态注册：PIPELINE_REGISTRY["text"|"vision"|"audio"|"video"] = Pipeline 子类
- process 签名: process(sample, tokenizer=None, processor=None, max_length=...) -> dict
  返回纯 Python 类型（list[int] 等），不依赖 torch；trainer 侧再转 tensor。
- 顶层 import 禁止 torch/transformers（懒导入，保证无 GPU 环境可 import）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from mfschat.data.schema import Sample

PIPELINE_REGISTRY: dict[str, type[Pipeline]] = {}


def register_pipeline(modality: str):
    """@register_pipeline("vision") 按模态注册 pipeline."""

    def deco(cls: type[Pipeline]) -> type[Pipeline]:
        PIPELINE_REGISTRY[modality] = cls
        return cls

    return deco


def get_pipeline_cls(modality: str) -> type[Pipeline]:
    try:
        return PIPELINE_REGISTRY[modality]
    except KeyError:
        raise KeyError(
            f"unknown pipeline modality '{modality}', available: {sorted(PIPELINE_REGISTRY)}"
        ) from None


class Pipeline(ABC):
    """数据管道基类."""

    #: 该 pipeline 负责的模态名
    modality: str = "text"

    @abstractmethod
    def process(
        self,
        sample: Sample,
        tokenizer: Any = None,
        processor: Any = None,
        max_length: int = 2048,
    ) -> dict[str, Any]:
        """Sample -> 模型输入 dict（纯 Python 类型）."""

    def supports(self, sample: Sample) -> bool:
        """是否能处理该样本（默认 True，子类可按模态细化）."""
        return True

    # -- 小工具 -----------------------------------------------------------
    @staticmethod
    def _truncate(ids: list[int], max_length: int) -> list[int]:
        return ids[:max_length] if len(ids) > max_length else ids

    @staticmethod
    def _attention_mask(n: int) -> list[int]:
        return [1] * n
