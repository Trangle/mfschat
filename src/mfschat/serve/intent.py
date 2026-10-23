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
    """按 Schema 校验/规范化解析结果（官方输出形，见 formats 层）。

    委托 data.formats.normalize_usp_results：输出恒为数组
    [{category, args: [实例, ...]}]；category 不在 Schema 内丢弃；
    实例只保留 Schema 定义字段且只带实际抽到的字段（缺失不补 None，
    与官方 Xing4.0-29B-Intent 输出口径一致）；无参数时 args 为 []。
    schema 接受官方键名（category/category_description）与本地旧键名。
    """
    from mfschat.data.formats.converters import normalize_usp_results

    return normalize_usp_results(parsed, schema)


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
