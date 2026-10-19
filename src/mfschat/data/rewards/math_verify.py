"""数学答案 verifier：\\boxed{} 提取 + 归一化比对.

注册名：
- math_accuracy  prompts/completions 与 kwargs 中的标准答案比对

标准答案来源：GRPO 数据集中的 `answer`（或 `answers`）列，TRL 会把
数据集多余列以 kwargs 透传给 reward 函数；也可直接调用时传入。
支持多答案：answer 为 str 或 list[str]，命中任一即得 1.0。
"""

from __future__ import annotations

import re

from .base import register_reward

_BOXED_RE = re.compile(r"\\boxed\{")
_FRAC_RE = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")


def _extract_boxed(text: str) -> str | None:
    """取最后一个 \\boxed{...} 的内容（处理嵌套花括号）."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[idx + len("\\boxed{") : i - 1]


def _to_number(s: str) -> float | None:
    """尽力把答案转成浮点数：支持 \\frac、分数、百分数、小数."""
    s = s.strip().replace(",", "").replace(" ", "")
    s = _FRAC_RE.sub(lambda m: f"({m.group(1)})/({m.group(2)})", s)
    if s.endswith("%"):
        try:
            return float(s[:-1]) / 100.0
        except ValueError:
            return None
    # 简单分数 a/b（分子分母为纯数字表达式）
    if "/" in s and s.count("/") == 1:
        num, den = s.split("/")
        try:
            return float(eval(num, {"__builtins__": {}}, {})) / float(
                eval(den, {"__builtins__": {}}, {})
            )
        except Exception:
            return None
    try:
        return float(s)
    except ValueError:
        return None


def _normalize(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\\(text|mathrm|mathbf)\{([^{}]*)\}", r"\2", s)
    s = s.replace("$", "").replace("\\,", "").replace("\\!", "")
    s = re.sub(r"\s+", "", s)
    return s


def answers_equal(pred: str, gold: str, tol: float = 1e-6) -> bool:
    """答案等价判定：数值比较优先，失败则归一化字符串比较."""
    p_num, g_num = _to_number(pred), _to_number(gold)
    if p_num is not None and g_num is not None:
        return abs(p_num - g_num) <= tol * max(1.0, abs(g_num))
    return _normalize(pred) == _normalize(gold)


@register_reward("math_accuracy")
def math_accuracy(
    prompts: list[str],
    completions: list[str],
    answer: str | list[str] | None = None,
    answers: list[str] | None = None,
    tol: float = 1e-6,
    **kwargs,
) -> dict[str, list[float]]:
    """数学准确率：提取 \\boxed 答案与标准答案比对.

    kwargs:
        answer: 标准答案（str 或 list[str]，来自数据集 answer 列）
        answers: 标准答案列表（与 answer 二选一）
        tol: 数值比较容差（默认 1e-6）
    无 \\boxed 或无标准答案时该样本得 0.0。
    """
    golds: list[str] | None = None
    if answers is not None:
        golds = list(answers)
    elif isinstance(answer, list):
        golds = answer
    elif isinstance(answer, str):
        golds = [answer]

    scores: list[float] = []
    for c in completions:
        pred = _extract_boxed(c)
        if pred is None or not golds:
            scores.append(0.0)
            continue
        scores.append(1.0 if any(answers_equal(pred, g, tol) for g in golds) else 0.0)
    return {"accuracy": scores}
