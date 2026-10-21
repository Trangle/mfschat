"""RLCD（ICLR'24，Contrastive Distillation）偏好对生成。

方法：对同一 prompt 构造正向提示 p+（鼓励目标属性，如无害/有帮助）与
负向提示 p-（鼓励相反属性），用同一个待对齐模型各生成一条回复，
构造上直接标注 o+ 为 chosen、o- 为 rejected——无需人工或外部打分。
产出标准 dpo_pairwise 记录，可直接喂 dpo stage。

generate_fn 签名：(prompt_text) -> completion_text（由 CLI 注入引擎）。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def build_contrastive_prompts(
    prompt: str, positive: str, negative: str, template: str = "{directive}\n\n{prompt}"
) -> tuple[str, str]:
    """把方向性指令与原始 prompt 组合成 p+ / p-。"""
    return (
        template.format(directive=positive, prompt=prompt),
        template.format(directive=negative, prompt=prompt),
    )


def generate_rlcd_pairs(
    records: list[dict[str, Any]],
    generate_fn: Callable[[str], str],
    positive: str,
    negative: str,
    *,
    prompt_key: str = "prompt",
    template: str = "{directive}\n\n{prompt}",
) -> list[dict[str, Any]]:
    """逐条生成对比偏好对；空生成或正负相同的样本跳过。"""
    pairs: list[dict[str, Any]] = []
    for r in records:
        prompt = r.get(prompt_key) or r.get("text") or ""
        if not str(prompt).strip():
            continue
        p_pos, p_neg = build_contrastive_prompts(str(prompt), positive, negative, template)
        o_pos = str(generate_fn(p_pos)).strip()
        o_neg = str(generate_fn(p_neg)).strip()
        if not o_pos or not o_neg or o_pos == o_neg:
            continue
        pairs.append({"prompt": str(prompt), "chosen": o_pos, "rejected": o_neg})
    return pairs


__all__ = ["build_contrastive_prompts", "generate_rlcd_pairs"]
