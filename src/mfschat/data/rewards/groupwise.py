"""组级奖励变换：GRS / GAR / 组相对长度惩罚（MiMo-V2.6 §4.3）。

出处：MiMo-V2.6 技术报告（arXiv:2610.11959）§4.3 Groupwise
Agentic Grading 与 §4.3.3。普通 reward 是逐条打分；这三个变换在
同一 prompt 的一组 rollout（GRPO 的 group）内做合成/再分配：

- GRS（Groupwise Reward Synthesis）：R_i = R_i^test · S_i^sol · S_i^beh
  乘性合成——失败恒为 0，全过时仍能用解法/行为 rubric 分出质量差。
- GAR（Groupwise Advantage Redistribution）：在组优势上按质量
  因子 f_i ∈ (0,1] 把正优势从低质量通过者再分配给高质量通过者，
  质量守恒（P 内总正优势不变）、失败者不动、最后整体再中心化到
  零均值。f_i = 0 约定为"确认作弊"，该条奖励先置零（论文的
  hack correction）。
- 组相对长度惩罚（Group-Relative Length Penalty）：只罚成功且
  相对组内参考长度（成功者长度的 B 分位）过长的 rollout，公式
  R̃_i = R_i - 1[i∈P] · X · clip((ℓ_i/ℓ* - 1 - δ)/(s - δ), 0, 1)^γ，
  且仅当组通过率 > A 时启用（难题组保留探索空间）。
"""

from __future__ import annotations


def grs_combine(test_rewards, sol_scores, beh_scores) -> list[float]:
    """GRS 乘性合成：R = R^test · S^sol · S^beh（逐条）。"""
    return [
        float(t) * float(s) * float(b)
        for t, s, b in zip(test_rewards, sol_scores, beh_scores, strict=True)
    ]


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("quantile of empty sequence")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def group_length_penalty(
    rewards: list[float],
    lengths: list[int],
    pass_mask: list[bool] | None = None,
    *,
    min_pass_rate: float = 0.0,
    percentile: float = 50.0,
    max_deduction: float = 0.2,
    delta: float = 0.1,
    saturation: float = 1.0,
    gamma: float = 1.0,
) -> list[float]:
    """组相对长度惩罚（单组）：返回调整后的奖励列表。

    pass_mask 缺省 = rewards > 0。通过率不大于 min_pass_rate 时
    原样返回。参考长度取成功者长度的 percentile 分位。
    """
    n = len(rewards)
    if pass_mask is None:
        pass_mask = [r > 0 for r in rewards]
    n_pass = sum(pass_mask)
    if n == 0 or n_pass == 0 or n_pass / n <= min_pass_rate:
        return list(rewards)
    ref = _quantile(sorted(float(lengths[i]) for i in range(n) if pass_mask[i]), percentile / 100.0)
    if ref <= 0 or saturation <= delta:
        return list(rewards)
    out = []
    for i in range(n):
        r = rewards[i]
        if pass_mask[i]:
            excess = (lengths[i] / ref - 1.0 - delta) / (saturation - delta)
            excess = min(1.0, max(0.0, excess))
            r = r - max_deduction * (excess**gamma)
        out.append(r)
    return out


def gar_redistribute(
    rewards: list[float],
    quality: list[float],
    *,
    lambda_cap: float = 3.0,
) -> list[float]:
    """GAR（单组）：返回再分配并重新中心化的最终优势 A^new（零均值）。

    rewards 是 hack 置零后的有效奖励（通过 = >0，二值语义下 =1）；
    quality 是质量因子 f_i ∈ (0,1]，f_i = 0 表示确认作弊——先把该条
    奖励置零再算。λ  capped 于 lambda_cap 防正优势过度放大。
    """
    eff = [0.0 if q <= 0 else float(r) for r, q in zip(rewards, quality, strict=True)]
    n = len(eff)
    if n == 0:
        return []
    mean = sum(eff) / n
    adv = [r - mean for r in eff]
    passing = [i for i in range(n) if eff[i] > 0]
    pos_sum = sum(adv[i] for i in passing)
    if passing and pos_sum > 0:
        weighted = sum(float(quality[i]) * adv[i] for i in passing)
        if weighted > 0:
            lam = min(pos_sum / weighted, lambda_cap)
            for i in passing:
                adv[i] = lam * float(quality[i]) * adv[i]
    # 整体再中心化（论文：passing 与 failed 都减组均值）-> 零均值
    m2 = sum(adv) / n
    return [a - m2 for a in adv]


__all__ = ["gar_redistribute", "group_length_penalty", "grs_combine"]
