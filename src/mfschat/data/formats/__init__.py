"""数据格式层：注册表 + 各格式转换 + 文件加载入口."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mfschat.data.formats import converters  # noqa: F401  (触发 @register_format)
from mfschat.data.formats.registry import (
    FORMAT_REGISTRY,
    call_converter,
    detect_format,
    get_format,
    register_format,
)
from mfschat.data.schema import Sample

__all__ = [
    "FORMAT_REGISTRY",
    "call_converter",
    "detect_format",
    "get_format",
    "load_file",
    "register_format",
]


def _iter_json_objects(path: Path):
    """按扩展名逐行/整体读取 JSON 对象，yield (row_no, obj)."""
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".jsonl":
        for i, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield i, json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path} [row {i}] bad json: {e}") from None
    elif suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path} bad json: {e}") from None
        if isinstance(data, list):
            for i, obj in enumerate(data, start=1):
                yield i, obj
        else:
            yield 1, data
    else:
        raise ValueError(f"{path}: unsupported suffix '{suffix}' (use .json/.jsonl)")


def load_file(
    path: str | Path,
    format: str | None = None,
    workflow: str | Path | Any = None,
) -> list[Sample]:
    """加载数据文件 -> list[Sample].

    - format=None 时按首条非空对象启发式识别（detect_format），全文统一用该格式；
      pretrain 纯文本行文件建议显式传 format="pretrain_text"。
    - workflow 给定时（编译好的 ReTrace 工作流对象或其 JSON 路径），
      format=None 的识别先走编译规则路由（mfschat.retrace.data_router），
      未命中再回退 detect_format；规则只能选已注册格式，不传时行为不变。
    - 记录内的相对外部引用（如 usp_intent 的 schema_path）以记录文件
      所在目录为基准解析（base_dir 透传给接受该参数的转换器）。
    - 转换失败抛带行号的 ValueError。
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"data file not found: {path}")
    wf = None
    if workflow is not None:
        from mfschat.retrace import Workflow
        from mfschat.retrace.data_router import route_format

        wf = workflow if isinstance(workflow, Workflow) else Workflow.load(workflow)
    samples: list[Sample] = []
    converter = None
    fmt_name = format
    for row_no, obj in _iter_json_objects(p):
        if converter is None:
            if fmt_name is None and wf is not None:
                fmt_name = route_format(p, wf)
            fmt_name = fmt_name or detect_format(obj)
            converter = get_format(fmt_name)
        try:
            out = call_converter(converter, obj, row_no=row_no, base_dir=p.parent)
        except ValueError as e:
            # converter 已带行号；这里补文件名
            raise ValueError(f"{p}: {e}") from None
        for s in out:
            s.meta.setdefault("source_file", str(p))
            if row_no is not None:
                s.meta.setdefault("row_no", row_no)
            samples.append(s)
    if converter is None:
        raise ValueError(f"{p}: empty file")
    return samples
