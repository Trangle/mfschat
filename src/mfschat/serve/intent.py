"""USP 意图解析服务（Xing4.0-29B-Intent 式）。

统一模式驱动语义解析：给定 Schema（候选类别 + 说明 + 参数字段），
把用户输入解析为 [{category, args}] 结构化结果——意图识别、槽位
填充、NER、关系/事件抽取共用一套输入输出。提示渲染与训练侧
usp_intent 格式共用 data.formats.render_usp_prompt，训推一致。

与 serve.decide（System One 选择题）互补：decide 在给定候选里打分
选择（零生成），本模块用生成式模型做“选择 + 填空”（参数抽取）。
"""

from __future__ import annotations

import json
from typing import Any


def extract_json(text: str) -> Any:
    """从模型输出中提取第一个完整 JSON（对象或数组），失败返回 None。"""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue
    return None


def validate_results(parsed: Any, schema: list[dict]) -> list[dict]:
    """按 Schema 校验/规范化解析结果。

    - category 不在 Schema 内 -> 丢弃该条；
    - args 只保留 Schema 定义字段，缺失字段补 None（下游稳定解析）；
    - 单对象统一包装成数组。
    """
    if parsed is None:
        return []
    items = parsed if isinstance(parsed, list) else [parsed]
    fields_of = {c["name"]: list(c.get("args", [])) for c in schema}
    out: list[dict] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        cat = it.get("category")
        if cat not in fields_of:
            continue
        raw_args = it.get("args") or {}
        args = {f: raw_args.get(f) for f in fields_of[cat]}
        out.append({"category": cat, "args": args})
    return out


class IntentParser:
    """基于生成引擎的 USP 解析器。engine 需有 generate(prompt, ...) 方法。"""

    def __init__(self, engine: Any):
        self.engine = engine

    def parse(
        self,
        text: str,
        schema: list[dict],
        *,
        max_new_tokens: int = 512,
    ) -> dict[str, Any]:
        from mfschat.data.formats.converters import render_usp_prompt

        prompt = render_usp_prompt(text, schema)
        raw = self.engine.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.0)
        results = validate_results(extract_json(str(raw)), schema)
        return {"results": results, "raw": str(raw)}


__all__ = ["IntentParser", "extract_json", "validate_results"]
