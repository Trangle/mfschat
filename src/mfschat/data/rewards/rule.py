"""规则 reward：纯 Python，无模型依赖，可直接用于 GRPO 冷启动.

注册名：
- format_reward   检查 <think>/<answer> 标签结构
- length_reward   生成长度区间奖惩
- keyword_reward  关键词命中率

所有函数签名遵循 RewardFn 协议：
    fn(prompts, completions, **kwargs) -> dict[str, list[float]]
超参通过 kwargs 传入（GRPO 配置 reward_kwargs 透传）。
"""

from __future__ import annotations

import re

from .base import register_reward


def _check_tags(text: str, think_tag: str, answer_tag: str) -> float:
    """标签结构打分：1.0 完整合法 / 0.5 有标签但结构坏 / 0.0 缺标签."""
    t_open, t_close = f"<{think_tag}>", f"</{think_tag}>"
    a_open, a_close = f"<{answer_tag}>", f"</{answer_tag}>"
    has_t = t_open in text and t_close in text
    has_a = a_open in text and a_close in text
    if not (has_t and has_a):
        return 0.0
    # 顺序与配对：think 段在前、answer 段在后、标签正确闭合
    try:
        ti0, ti1 = text.index(t_open), text.index(t_close)
        ai0, ai1 = text.index(a_open), text.index(a_close)
    except ValueError:
        return 0.5
    if not (ti0 < ti1 < ai0 < ai1):
        return 0.5
    if text.count(t_open) != 1 or text.count(a_open) != 1:
        return 0.5
    return 1.0


@register_reward("format_reward")
def format_reward(
    prompts: list[str],
    completions: list[str],
    think_tag: str = "think",
    answer_tag: str = "answer",
    **kwargs,
) -> dict[str, list[float]]:
    """格式分：要求 <think>...</think><answer>...</answer> 结构.

    kwargs:
        think_tag: 思考标签名（默认 "think"）
        answer_tag: 答案标签名（默认 "answer"）
    """
    scores = [_check_tags(c, think_tag, answer_tag) for c in completions]
    return {"format": scores}


@register_reward("length_reward")
def length_reward(
    prompts: list[str],
    completions: list[str],
    min_length: int = 16,
    max_length: int = 1024,
    **kwargs,
) -> dict[str, list[float]]:
    """长度分：区间内 1.0，区间外线性衰减到 0.

    kwargs:
        min_length: 最短字符数（默认 16）
        max_length: 最长字符数（默认 1024）
    """
    scores: list[float] = []
    for c in completions:
        n = len(c)
        if min_length <= n <= max_length:
            scores.append(1.0)
        elif n < min_length:
            scores.append(max(0.0, n / min_length))
        else:
            scores.append(max(0.0, 1.0 - (n - max_length) / max_length))
    return {"length": scores}


@register_reward("keyword_reward")
def keyword_reward(
    prompts: list[str],
    completions: list[str],
    keywords: list[str] | None = None,
    case_sensitive: bool = False,
    **kwargs,
) -> dict[str, list[float]]:
    """关键词分：命中关键词占比.

    kwargs:
        keywords: 关键词列表（默认 []，为空时全 0）
        case_sensitive: 是否区分大小写（默认 False）
    """
    keywords = keywords or []
    scores: list[float] = []
    for c in completions:
        if not keywords:
            scores.append(0.0)
            continue
        hay = c if case_sensitive else c.lower()
        hit = sum(1 for k in keywords if (k if case_sensitive else k.lower()) in hay)
        scores.append(hit / len(keywords))
    return {"keyword": scores}


@register_reward("repetition_penalty")
def repetition_penalty(
    prompts: list[str],
    completions: list[str],
    ngram: int = 8,
    **kwargs,
) -> dict[str, list[float]]:
    """重复惩罚分：n-gram 重复率越高分越低（1 - 重复率）.

    kwargs:
        ngram: n-gram 阶数（默认 8）
    """
    scores: list[float] = []
    for c in completions:
        toks = re.findall(r"\S+", c)
        if len(toks) < ngram + 1:
            scores.append(1.0)
            continue
        grams = [" ".join(toks[i : i + ngram]) for i in range(len(toks) - ngram + 1)]
        dup_ratio = 1.0 - len(set(grams)) / len(grams)
        scores.append(max(0.0, 1.0 - dup_ratio))
    return {"repetition": scores}
