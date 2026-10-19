"""Jinja prompt 模板渲染（GRPO/RL 的 prompt 构造、评测 prompt 等）.

- render(template_str, **kwargs): 沙箱环境渲染，缺失变量抛 UndefinedError。
- PromptTemplate: 可复用的命名模板（name + template + render）。
- jinja2 函数内懒导入。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def render(template_str: str, **kwargs: Any) -> str:
    """渲染 Jinja 模板字符串."""
    from jinja2 import StrictUndefined
    from jinja2.sandbox import SandboxedEnvironment

    env = SandboxedEnvironment(undefined=StrictUndefined)
    return env.from_string(template_str).render(**kwargs)


@dataclass
class PromptTemplate:
    """命名 prompt 模板."""

    name: str
    template: str
    defaults: dict[str, Any] = field(default_factory=dict)

    def render(self, **kwargs: Any) -> str:
        params = {**self.defaults, **kwargs}
        return render(self.template, **params)


# 内置常用模板（RL/评测可直接引用）
BUILTIN_TEMPLATES: dict[str, PromptTemplate] = {
    "qa_cot": PromptTemplate(
        name="qa_cot",
        template=(
            "Answer the following question step by step.\n"
            "Question: {{ question }}\n"
            "Let's think step by step."
        ),
    ),
    "math_boxed": PromptTemplate(
        name="math_boxed",
        template=(
            "Solve the problem. Put your final answer in \\boxed{}.\n"
            "Problem: {{ problem }}\n"
            "Solution:"
        ),
    ),
}


def get_builtin_template(name: str) -> PromptTemplate:
    try:
        return BUILTIN_TEMPLATES[name]
    except KeyError:
        raise KeyError(
            f"unknown builtin template '{name}', available: {sorted(BUILTIN_TEMPLATES)}"
        ) from None
