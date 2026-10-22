"""轨迹前缀扩展：MOPD² 的 prefix-conditioned OPD 数据准备。

来源：MiMo-V2.6 技术报告（arXiv:2610.11959）§5.6 MOPD²
（Multi-Prefix Multi-Teacher On-Policy Distillation）。

做法：一条含 k 个 assistant 轮的轨迹给出 k 个完整历史前缀，第 i 个
前缀是第 i 个 assistant 轮之前的全部消息。学生从每个前缀出发只
生成一轮，指定领域老师在同一历史 + 学生已生成 token 上做 token 级
监督。前缀有两个来源（meta.prefix_source 标注）：
- "teacher"：老师 rollout 轨迹（Teacher-Prefix OPD）
- "sft"：SFT 示范数据（SFT-Prefix OPD）——示范只提供上下文，学生
  生成自己的续写而非模仿固定回复；从固定前缀出发也限制了长程
  任务中学生偏离的累积。

本函数只做数据展开：输出 Sample 的 messages 即前缀历史，prompt
留空——由 stage 用 chat 模板渲染（generation prompt 结尾）。原样本
的 meta（含 domain 路由）继承，并写入 prefix_turn / prefix_source。
"""

from __future__ import annotations

from ..schema import Sample


def expand_turn_prefixes(samples: list[Sample], source: str = "sft") -> list[Sample]:
    """多轮轨迹 -> 逐轮前缀样本。无 assistant 轮的样本跳过。"""
    if source not in ("teacher", "sft"):
        raise ValueError(f"prefix_source 只支持 teacher/sft，收到 {source!r}")
    out: list[Sample] = []
    for s in samples:
        turn = 0
        for idx, m in enumerate(s.messages):
            if m.role.value == "assistant":
                meta = dict(s.meta or {})
                meta["prefix_turn"] = turn
                meta["prefix_source"] = source
                out.append(Sample(messages=list(s.messages[:idx]), meta=meta))
                turn += 1
    return out


__all__ = ["expand_turn_prefixes"]
