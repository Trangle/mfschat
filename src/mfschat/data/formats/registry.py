"""数据格式注册表：按名注册格式、启发式识别、按名取用.

约定（配合 converters.py）:
- 每个格式 = 一个转换函数: fn(obj, *, row_no=None) -> list[Sample]
- @register_format("sharegpt") 注册；get_format(name) 取用；detect_format(obj) 启发式识别。
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from mfschat.data.schema import Sample

ConverterFn = Callable[..., list[Sample]]


def call_converter(
    fn: ConverterFn,
    obj: Any,
    *,
    row_no: int | None = None,
    base_dir: Any = None,
) -> list[Sample]:
    """调用转换器：row_no 恒传；base_dir 仅当转换器签名接受时才传。

    base_dir 是记录文件所在目录，供需要解析相对外部引用的转换器
    使用（如 usp_intent 的 schema_path）；不接受该参数的转换器
    调用方式与从前完全一致。
    """
    kwargs: dict[str, Any] = {"row_no": row_no}
    if base_dir is not None and "base_dir" in inspect.signature(fn).parameters:
        kwargs["base_dir"] = base_dir
    return fn(obj, **kwargs)


class FormatRegistry:
    """格式名 -> 转换函数的注册表."""

    def __init__(self) -> None:
        self._converters: dict[str, ConverterFn] = {}

    def register(self, name: str, fn: ConverterFn) -> ConverterFn:
        if name in self._converters:
            raise ValueError(f"format '{name}' already registered")
        self._converters[name] = fn
        return fn

    def get(self, name: str) -> ConverterFn:
        try:
            return self._converters[name]
        except KeyError:
            raise KeyError(
                f"unknown format '{name}', available: {sorted(self._converters)}"
            ) from None

    def names(self) -> list[str]:
        return sorted(self._converters)


FORMAT_REGISTRY = FormatRegistry()


def register_format(name: str):
    """@register_format("sharegpt") 注册格式转换函数."""

    def deco(fn: ConverterFn) -> ConverterFn:
        FORMAT_REGISTRY.register(name, fn)
        return fn

    return deco


def get_format(name: str) -> ConverterFn:
    """按名取格式转换函数."""
    return FORMAT_REGISTRY.get(name)


def detect_format(obj: Any) -> str:
    """启发式识别单条 JSON 对象的格式名.

    规则（按特异性从高到低）:
    - "conversations" 键           -> sharegpt
    - "chosen"+"rejected" 键        -> dpo_pairwise
    - "messages" 键（无 conversations） -> openai_messages
    - "instruction" 键             -> alpaca
    - 字符串 / {"text": ...}       -> pretrain_text
    """
    if isinstance(obj, str):
        return "pretrain_text"
    if not isinstance(obj, dict):
        raise ValueError(f"cannot detect format of {type(obj).__name__}")
    keys = set(obj.keys())
    if "conversations" in keys:
        return "sharegpt"
    if "chosen" in keys and "rejected" in keys:
        return "dpo_pairwise"
    if "query" in keys and "positive" in keys:
        return "embedding_triplet"
    if ("image" in keys or "audio" in keys) and "text" in keys:
        return "mm_pair"
    if ("schema" in keys or "schema_path" in keys) and (
        "category" in keys or "results" in keys or ("output" in keys and "dialogs" in keys)
    ):
        return "usp_intent"
    if "messages" in keys:
        return "openai_messages"
    if "instruction" in keys:
        return "alpaca"
    if keys == {"text"}:
        return "pretrain_text"
    raise ValueError(f"cannot detect format, keys={sorted(keys)}")
