"""RLCD2 奖励与优势计算（StartLux-Decision 配方，本项目内部命名）。

命名与出处（2026-10-22 核实）：RLCD2 是本项目内部命名，不是已发表
论文名。配方要素：冻结参考模型的 p0/p1 双读出、Δ 严格真值评分奖励、
组相对 trace 级 RL、Read-or-Think 门控（门控配方见 System Switch,
arXiv:2610.09683）。评分 S 用 mfschat.train.scoring_rules 的严格真值
规则（score = -loss，越大越好）。

核心量：
- p0：冻结参考模型对题目的直接（不思考）答案分布（Instant 读出）；
- p1：冻结参考模型在给定 reasoning trace τ 之后的答案分布（Think 读出）；
- 奖励 r(x,τ) = S(p1,t) - S(p0,t) - λ·max(0, |τ| - B)：
  思考带来的评分增益减去超预算长度惩罚；B=3072、λ=1e-4/超预算 token。
- 训练门限：只训练 max p0 < gate 的题（直接读出已足够自信的题不练
  思考）；gate 默认 0.9，与 serve.decide 的 Read-or-Think 门控阈值
  是同一配置（RLCD2_GATE_THRESHOLD 单点定义，训推共用）。
- trace 过短（<= 8 token）视为没思考，奖励置零。
- 优势：组内中心化（减组均值，不做 std 归一化），截断 ±5。
- KL：k3 估计（Schulman），对 log r = logπ_ref - logπ_θ，
  k3 = exp(log r) - log r - 1 >= 0，无偏且非负。
"""

from __future__ import annotations

import math

RLCD2_BUDGET_TOKENS = 3072
RLCD2_LENGTH_PENALTY = 1e-4
RLCD2_GATE_THRESHOLD = 0.9
RLCD2_MIN_TRACE_TOKENS = 8
RLCD2_ADV_CLIP = 5.0


# brier 的 score 约定与 rlcd stage 的 J 对齐（J = 1 - BrierLoss，
# 取值 [-1, 1]）；其余规则 score = -loss。常数偏移不影响 ΔS。
_SCORE_OFFSET = {"brier": 1.0}


def proper_score(probs, target: int, rule: str = "brier") -> float:
    """严格真值评分 S(p, t)（越大越好）。

    probs 是已归一的分布；以 log(probs) 喂 scoring_rule_loss，
    softmax(log p) = p，口径与 decision/rlcd 训练目标严格一致。
    """
    import torch

    from mfschat.train.scoring_rules import scoring_rule_loss

    p = torch.tensor([max(float(v), 1e-12) for v in probs], dtype=torch.float64)
    p = p / p.sum()
    lp = torch.log(p)
    offset = _SCORE_OFFSET.get(rule, 0.0) if isinstance(rule, str) else 0.0
    return offset - float(scoring_rule_loss(lp, int(target), rule))


def trace_token_count(trace: str, tokenizer=None) -> int:
    """trace 的 token 数：给 tokenizer 按其口径数，否则按空白分词近似。"""
    if tokenizer is not None:
        return len(tokenizer(trace, add_special_tokens=False)["input_ids"])
    return len(str(trace).split())


def rlcd2_reward(
    p0,
    p1,
    target: int,
    trace_tokens: int,
    *,
    rule: str = "brier",
    budget: int = RLCD2_BUDGET_TOKENS,
    lam: float = RLCD2_LENGTH_PENALTY,
    min_trace_tokens: int = RLCD2_MIN_TRACE_TOKENS,
) -> float:
    """单条 trace 的奖励：ΔS - 长度惩罚；过短 trace 置零。"""
    if trace_tokens <= min_trace_tokens:
        return 0.0
    gain = proper_score(p1, target, rule) - proper_score(p0, target, rule)
    over = max(0, int(trace_tokens) - int(budget))
    return gain - float(lam) * over


def passes_gate(p0, gate: float = RLCD2_GATE_THRESHOLD) -> bool:
    """训练门限：直接读出最高概率 < gate 才进 RL 训练。"""
    return max(float(v) for v in p0) < float(gate)


def group_advantages(rewards, clip: float = RLCD2_ADV_CLIP) -> list[float]:
    """组相对优势：减组均值（不除 std），逐条截断到 ±clip。"""
    vals = [float(r) for r in rewards]
    if not vals:
        return []
    mean = sum(vals) / len(vals)
    c = float(clip)
    return [max(-c, min(c, v - mean)) for v in vals]


def kl_k3(logp_current: float, logp_ref: float) -> float:
    """k3 KL 估计（单点）：log r = logπ_ref - logπ_θ，exp(log r) - log r - 1。"""
    log_r = float(logp_ref) - float(logp_current)
    # 数值护栏：log r 过大时 exp 溢出，此时 KL 本身已极大，截到 1e4
    if log_r > 30.0:
        return 1e4
    return math.exp(log_r) - log_r - 1.0


__all__ = [
    "RLCD2_ADV_CLIP",
    "RLCD2_BUDGET_TOKENS",
    "RLCD2_GATE_THRESHOLD",
    "RLCD2_LENGTH_PENALTY",
    "RLCD2_MIN_TRACE_TOKENS",
    "group_advantages",
    "kl_k3",
    "passes_gate",
    "proper_score",
    "rlcd2_reward",
    "trace_token_count",
]
