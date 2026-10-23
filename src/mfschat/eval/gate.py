"""Read-or-Think 门控评估（System Switch, arXiv:2610.09683 配方）。

门控要回答两个离线问题（在标注集上标定，不在线拍脑袋）：
1. 用哪个信号预测"直读会错"？——按 AUROC 挑（对错误标签的区分度），
   不按 accuracy：候选信号见 serve.decide.gate_signals
   （max_prob / margin / neg_entropy，均取不确定性方向 -signal）。
2. 阈值定在哪？——按目标升级率标定：让置信度最低的约 rate 比例
   （论文离线值 ~30%）升级 Think，阈值 = 置信度分布的 rate 分位点。

附带模拟：给定标注集的直读分布与 Think 分布，模拟门控后的
组合准确率与升级率，与全直读 / 全 Think 对照（论文报告 +0.13 量级
的收益来自被升级的那部分题目由 Think 纠正）。

数据：decision 格式 jsonl（state + questions 带 answer）。
CLI：mfschat gate-auroc -m <模型> -d <jsonl> [--think] [--rate 0.3]
"""

from __future__ import annotations

from typing import Any


def auroc(scores: list[float], labels: list[int]) -> float:
    """AUROC（Mann-Whitney 秩统计，含并列名次平均）。labels: 1=正例。

    正负例任一为空时无定义，返回 0.5（无区分度）。
    """
    pairs = sorted(zip(scores, labels, strict=True), key=lambda x: x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks: dict[int, float] = {}
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based 平均名次
        for t in range(i, j + 1):
            ranks[t] = avg_rank
        i = j + 1
    rank_pos = sum(ranks[t] for t, (_, lab) in enumerate(pairs) if lab == 1)
    return (rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def threshold_for_rate(confidences: list[float], rate: float = 0.30) -> float:
    """让最低 rate 比例样本升级的阈值：conf < thr 即升级（严格小于）。

    thr 取排序后第 int(rate*n) 个值（0-based），恰有约 rate 比例
    严格小于它（并列值会使实际比例略低，属保守侧）。
    """
    if not confidences:
        return 0.0
    s = sorted(confidences)
    idx = min(len(s) - 1, max(0, int(rate * len(s))))
    return float(s[idx])


def signal_aurocs(records: list[dict]) -> dict[str, float]:
    """records: [{signals: {name: conf}, correct: bool}] -> 各信号 AUROC。

    标签 = 直读是否出错（1=错）；分数 = 不确定性 = -置信度。
    """
    if not records:
        return {}
    names = list(records[0]["signals"])
    labels = [0 if r["correct"] else 1 for r in records]
    return {
        name: auroc([-float(r["signals"][name]) for r in records], labels) for name in names
    }


def select_gate_signal(records: list[dict]) -> tuple[str, dict[str, float]]:
    """按 AUROC 选最佳门控信号，返回 (信号名, 全部 AUROC)。"""
    scores = signal_aurocs(records)
    if not scores:
        raise ValueError("无记录可评估")
    best = max(scores, key=lambda k: scores[k])
    return best, scores


def simulate_gate(
    records: list[dict],
    threshold: float,
    signal: str = "max_prob",
) -> dict[str, float]:
    """模拟门控效果：records 需含 signals / read_correct / think_correct。

    返回 {read_acc, think_acc, gated_acc, escalation_rate}。
    """
    n = len(records)
    if n == 0:
        return {"read_acc": 0.0, "think_acc": 0.0, "gated_acc": 0.0, "escalation_rate": 0.0}
    read_acc = sum(r["read_correct"] for r in records) / n
    think_acc = sum(r["think_correct"] for r in records) / n
    gated, esc = 0, 0
    for r in records:
        if float(r["signals"][signal]) < threshold:
            esc += 1
            gated += int(r["think_correct"])
        else:
            gated += int(r["read_correct"])
    return {
        "read_acc": read_acc,
        "think_acc": think_acc,
        "gated_acc": gated / n,
        "escalation_rate": esc / n,
    }


def collect_records(decider, samples, think: bool = False) -> list[dict]:
    """用 Decider 在 decision 样本上采集门控评估记录（直读 + 可选 Think）。"""
    from mfschat.serve.decide import gate_signals, softmax
    from mfschat.train.stages.decision import decision_items

    records: list[dict] = []
    for it in decision_items(samples):
        context, options, target = it["context"], it["options"], it["target"]
        probs = softmax(decider.option_logprobs(context, options))
        rec: dict[str, Any] = {
            "signals": gate_signals(probs),
            "correct": max(range(len(options)), key=lambda i: probs[i]) == target,
            "read_correct": max(range(len(options)), key=lambda i: probs[i]) == target,
        }
        if think:
            tprobs, _ = decider.think_probs(context, options)
            rec["think_correct"] = max(range(len(options)), key=lambda i: tprobs[i]) == target
        records.append(rec)
    return records


def evaluate_gate(
    model_path: str,
    data_files: list[str],
    *,
    think: bool = False,
    rate: float = 0.30,
    signal: str | None = None,
) -> dict[str, Any]:
    """完整评估：载模型与数据 -> AUROC 选信号 -> 分位阈值 -> （可选）模拟。"""
    from mfschat.serve.decide import Decider
    from mfschat.train.stages._common import read_records, samples_from_records

    samples = samples_from_records(read_records(data_files), "decision")
    decider = Decider(model_path)
    records = collect_records(decider, samples, think=think)
    best, scores = select_gate_signal(records)
    use_signal = signal or best
    confs = [float(r["signals"][use_signal]) for r in records]
    thr = threshold_for_rate(confs, rate)
    out: dict[str, Any] = {
        "n": len(records),
        "auroc": scores,
        "selected_signal": use_signal,
        "threshold_at_rate": thr,
        "target_escalation_rate": rate,
        "actual_escalation_rate": (sum(c < thr for c in confs) / len(confs)) if confs else 0.0,
        "read_acc": (sum(r["read_correct"] for r in records) / len(records)) if records else 0.0,
    }
    if think:
        out["simulation"] = simulate_gate(records, thr, use_signal)
    return out


__all__ = [
    "auroc",
    "collect_records",
    "evaluate_gate",
    "select_gate_signal",
    "signal_aurocs",
    "simulate_gate",
    "threshold_for_rate",
]
