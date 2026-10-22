"""评分规则训练目标（项目内称 RLCD2；严格真值 scoring rules）。

命名与出处（2026-10-22 核实）：RLCD2 是本项目的内部命名，不是
已发表论文名，勿当论文引用。已发表的 RLCD 有两篇：对比蒸馏
（Reinforcement Learning from Contrastive Distillation,
arXiv:2307.12950，数据生成侧，见 cli 的 data rlcd）与
calibrated-decisions 线的 OpenJev-RLCD（Gao & Wang,
arXiv:2609.38850）——本模块的评分规则目标承后者：其 decision
stage 是该文 §3.1 的空 rationale 特例（直接读出器），完整两
阶段 Algorithm 1（采样 rationale + 读出打分 + calibrate-then-
reinforce）见 train/stages/rlcd.py。
另注意：MiMo-V2.6（arXiv:2610.11959）里带上标 ² 的方法是
MOPD²（§5.6），与本模块无关。

内容：不再只用对数规则（CE），而是支持一组严格真值评分规则及
其复合——优化严格真值规则时期望得分当且仅当报告分布等于真实
分布时最大，天然激励概率校准（而非只追准确率）。

规则（输入为各选项的分数/对数概率 lp，先 softmax 得 p）：
- log：-log p_y（对数规则，与 CE 等价）
- brier：sum_k (p_k - y_k)^2（Brier 分数，对误校准更温和、有界）
- spherical：-p_y / ||p||_2（球面规则）
- rps：sum_{k<K} (CDF_p(k) - CDF_y(k))^2（Ranked Probability Score，
  面向有序选项——score 型等级题天然有序，名次距离也计罚）

复合：rules={"log": 0.5, "brier": 0.5} 加权求和（权重自动归一）。
"""

from __future__ import annotations

from typing import Any

RULE_NAMES = ("log", "brier", "spherical", "rps")


def _rule_loss(torch, lp, target: int, rule: str):
    """单个样本在一条规则下的 loss（lp: (K,) 选项分数）。"""
    import torch.nn.functional as F

    p = F.softmax(lp.float(), dim=-1)
    k = lp.shape[-1]
    if rule == "log":
        return -lp[target] + torch.logsumexp(lp.float(), dim=-1)
    if rule == "brier":
        onehot = F.one_hot(torch.tensor(target, device=lp.device), num_classes=k).float()
        return ((p - onehot) ** 2).sum()
    if rule == "spherical":
        return -p[target] / p.norm(p=2).clamp_min(1e-9)
    if rule == "rps":
        cdf_p = torch.cumsum(p, dim=-1)[:-1]
        cdf_y = (torch.arange(k - 1, device=lp.device) >= target).float()
        return ((cdf_p - cdf_y) ** 2).sum()
    raise ValueError(f"未知 scoring rule: {rule!r}，可选 {RULE_NAMES}")


def scoring_rule_loss(lp, target: int, rule_spec: Any):
    """按 rule_spec 计算 loss：字符串=单规则；dict=复合（权重自动归一）。"""
    import torch

    if isinstance(rule_spec, dict):
        if not rule_spec:
            raise ValueError("rules 复合配置为空")
        total_w = sum(float(w) for w in rule_spec.values())
        if total_w <= 0:
            raise ValueError("rules 权重和必须 > 0")
        return sum(
            float(w) / total_w * _rule_loss(torch, lp, target, str(name))
            for name, w in rule_spec.items()
        )
    return _rule_loss(torch, lp, target, str(rule_spec or "log"))


def expected_calibration_error(
    probs_list: list[list[float]], targets: list[int], bins: int = 10
) -> float:
    """ECE：按置信度分箱，比较平均置信度与实际准确率的加权差。"""
    if not probs_list:
        return 0.0
    n = len(probs_list)
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [
            i
            for i, p in enumerate(probs_list)
            if (conf := max(p)) > lo and (conf <= hi or (b == bins - 1 and conf <= 1.0))
        ]
        if not idx:
            continue
        conf_mean = sum(max(probs_list[i]) for i in idx) / len(idx)
        acc = sum(1 for i in idx if probs_list[i].index(max(probs_list[i])) == targets[i]) / len(
            idx
        )
        ece += len(idx) / n * abs(conf_mean - acc)
    return ece


def fit_temperature(logprobs_list: list[list[float]], targets: list[int], steps: int = 60):
    """温度缩放拟合：在给定选项 logprob 上学标量 T>0（最小化 NLL）。

    返回 (temperature, ece_before, ece_after)。
    """
    import torch
    import torch.nn.functional as F

    if not logprobs_list:
        return 1.0, 0.0, 0.0
    # 选项数可不齐（choice/noul 混杂），逐题算 NLL，不拼矩阵
    items = [
        (torch.tensor(lp, dtype=torch.float64), int(t))
        for lp, t in zip(logprobs_list, targets, strict=False)
    ]
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=steps)

    def closure():
        opt.zero_grad()
        t = log_t.exp()
        loss = sum(F.cross_entropy((lp / t).unsqueeze(0), torch.tensor([tgt])) for lp, tgt in items)
        loss = loss / len(items)
        loss.backward()
        return loss

    opt.step(closure)
    # 下限 0.05：完美拟合时 T 会冲向 0，Decider 用 T 作除数必须防零
    temp = max(float(log_t.exp().item()), 0.05)

    def probs_of(scale: float):
        return [F.softmax(lp / scale, dim=-1).tolist() for lp, _ in items]

    ece0 = expected_calibration_error(probs_of(1.0), targets)
    ece1 = expected_calibration_error(probs_of(temp), targets)
    return temp, ece0, ece1


__all__ = [
    "RULE_NAMES",
    "expected_calibration_error",
    "fit_temperature",
    "scoring_rule_loss",
]
