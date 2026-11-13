"""data 路由消费者：编译工作流在前、启发式嗅探回退.

分工（不合并数据四层，只在 formats 层之上加一层可审计的路由）:

- `observe_file()` 把数据文件压成扁平观察：扩展名、首条记录是否为
  字符串、键数、以及 KNOWN_KEYS 逐个的 has_<key> 布尔旗。编译规则
  的谓词就定义在这组特征上。
- `route_format()` 用 WorkflowExecutor 查编译工作流：命中且动作名
  是 formats 注册表里真实存在的格式 -> 返回该格式名；未命中、或
  规则指向未注册格式（防脏工件）-> 返回 None，调用方回退
  registry.detect_format 的原有启发式。工作流只能在已注册格式
  之间做选择，不能发明格式，更不碰转换与 reward 计算。
- load_file(path, workflow=...) 是接入口：format=None 时先路由、
  后嗅探；不传 workflow 时行为与从前完全一致。

已知局限（v1）：同一格式若有互不相交的记录形状（如 mm_pair 的
image+text 与 audio+text），跨轨迹合并会把谓词取并集成合取，编
不出可用规则，这类形状留给 detect_format 回退处理；起始轨迹
（examples/retrace/traces.jsonl）因此只收 image+text 一支。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mfschat.retrace import Workflow, WorkflowExecutor

KNOWN_KEYS = (
    "conversations", "messages", "chosen", "rejected", "instruction",
    "input", "output", "query", "positive", "negative", "image",
    "audio", "video", "text", "schema", "schema_path", "category",
    "results", "dialogs", "prompt", "response", "question", "answer",
    "system",
)


def _first_object(path: str | Path) -> Any:
    """读首条非空记录（与 formats.load_file 的读取口径一致的轻量版）."""
    path = Path(path)
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".jsonl":
        for line in text.splitlines():
            if line.strip():
                return json.loads(line)
        raise ValueError(f"{path}: empty file")
    if suffix == ".json":
        data = json.loads(text)
        if isinstance(data, list):
            if not data:
                raise ValueError(f"{path}: empty file")
            return data[0]
        return data
    raise ValueError(f"{path}: unsupported suffix '{suffix}' (use .json/.jsonl)")


def observe_file(path: str | Path) -> dict[str, Any]:
    """数据文件 -> 扁平观察 dict（谓词可匹配的标量特征）."""
    p = Path(path)
    obj = _first_object(p)
    obs: dict[str, Any] = {"suffix": p.suffix.lower(), "first_is_str": isinstance(obj, str)}
    if isinstance(obj, dict):
        keys = set(obj.keys())
        obs["n_keys"] = len(keys)
        for k in KNOWN_KEYS:
            obs[f"has_{k}"] = k in keys
        for k in sorted(keys - set(KNOWN_KEYS)):
            obs[f"has_{k}"] = True
    else:
        obs["n_keys"] = 0
        for k in KNOWN_KEYS:
            obs[f"has_{k}"] = False
    return obs


def route_format(path: str | Path, workflow: Workflow) -> str | None:
    """编译工作流给出的格式名；未命中/指向未注册格式 -> None（回退嗅探）."""
    from mfschat.data.formats.registry import FORMAT_REGISTRY

    decision = WorkflowExecutor(workflow).decide(observe_file(path))
    if decision is None:
        return None
    name = decision["tool"]
    return name if name in FORMAT_REGISTRY.names() else None


def load_workflow(path: str | Path) -> Workflow:
    return Workflow.load(path)
