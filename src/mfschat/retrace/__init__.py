"""ReTrace 式轨迹编译：运行日志 -> 无规划器确定性工作流.

自 harness D5 原型移植（纯标准库、零依赖）。按 ReTrace
（arXiv:2611.14492）的口径：分支逻辑不在工具调用本身，而在每步的
`when` 条件与 `because` 理由里，所以轨迹步骤必须两者齐备，裸工具
调用拒绝编译。compile_traces() 跨轨迹按动作签名合并规则：同键谓词
取最弱覆盖形式（gt/ge 取最小界、lt/le 取最大界、eq 异值转 in），
每条规则保留证据链（trace_id + 理由原文）；支持度 < min_support
（默认 2）的规则只记 unproven、永不执行。WorkflowExecutor 是无
规划器运行时：命中规则走代码、参数自观察解析（解析不出不触发），
未命中返回 None —— 调用方据此回退原有路径。

本模块是通用编译/执行层，不属于数据四层；消费者见
mfschat.retrace.data_router（data 格式路由）。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

OPS = ("eq", "ne", "gt", "ge", "lt", "le", "in", "exists")
_ORDER_OPS = ("gt", "ge", "lt", "le")


class TraceError(ValueError):
    """A trace step that cannot be compiled (missing rationale/condition)."""


# ---------------------------------------------------------------- traces


def validate_step(raw: Any, where: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise TraceError(f"{where}: step must be an object")
    for key in ("trace_id", "observation", "when", "because", "action", "outcome"):
        if key not in raw:
            raise TraceError(f"{where}: step missing {key!r}")
    if not isinstance(raw["observation"], dict):
        raise TraceError(f"{where}: 'observation' must be an object")
    if not isinstance(raw["because"], str) or not raw["because"].strip():
        raise TraceError(
            f"{where}: 'because' rationale is required -- a bare tool call "
            "carries no branching logic to compile")
    when = raw["when"]
    if not isinstance(when, list) or not when:
        raise TraceError(f"{where}: 'when' must be a non-empty predicate list")
    for pred in when:
        if not isinstance(pred, dict) or pred.get("op") not in OPS or "key" not in pred:
            raise TraceError(f"{where}: bad predicate {pred!r}")
        if pred["op"] != "exists" and "value" not in pred:
            raise TraceError(f"{where}: predicate {pred!r} missing 'value'")
    action = raw["action"]
    if not isinstance(action, dict) or not isinstance(action.get("tool"), str):
        raise TraceError(f"{where}: 'action.tool' must be a string")
    if raw["outcome"] not in ("success", "failure"):
        raise TraceError(f"{where}: 'outcome' must be success|failure")
    return raw


def load_traces(path: str | Path) -> list[dict[str, Any]]:
    steps = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if line.strip():
            steps.append(validate_step(json.loads(line), f"{path}:{i + 1}"))
    return steps


# -------------------------------------------------------------- compiler


def _generalise(key: str, preds: list[dict[str, Any]],
                conflicts: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Merge every predicate seen on one key into the weakest single
    predicate covering all of them; record and drop irreconcilable ops."""
    by_op: dict[str, list[Any]] = defaultdict(list)
    for p in preds:
        by_op[p["op"]].append(p.get("value"))
    if len(by_op) == 1:
        op, values = next(iter(by_op.items()))
        if op == "exists":
            return {"key": key, "op": "exists"}
        if op in ("gt", "ge"):
            return {"key": key, "op": op, "value": min(values)}
        if op in ("lt", "le"):
            return {"key": key, "op": op, "value": max(values)}
        if op == "eq":
            uniq = sorted({json.dumps(v, sort_keys=True) for v in values})
            if len(uniq) == 1:
                return {"key": key, "op": "eq", "value": values[0]}
            return {"key": key, "op": "in",
                    "value": [json.loads(u) for u in uniq]}
        if op == "in":
            merged = sorted({json.dumps(v, sort_keys=True)
                             for vs in values for v in vs})
            return {"key": key, "op": "in", "value": [json.loads(u) for u in merged]}
        return {"key": key, "op": op, "value": values[0]}  # ne: keep first
    # mixed ops on one key: order bounds (gt/ge vs lt/le) cannot merge;
    # keep the majority op's generalisation and record the conflict.
    counts = Counter(p["op"] for p in preds)
    winner = counts.most_common(1)[0][0]
    conflicts.append({"key": key, "ops": dict(counts), "kept": winner})
    return _generalise(key, [p for p in preds if p["op"] == winner], conflicts)


@dataclass
class Rule:
    rule_id: str
    tool: str
    args_from: dict[str, str]
    when: list[dict[str, Any]]
    support: int                      # distinct traces backing this rule
    evidence: list[dict[str, Any]]    # [{trace_id, step}]
    because: list[str]                # rationale strings, deduped, in order

    def to_dict(self) -> dict[str, Any]:
        return {"rule_id": self.rule_id, "tool": self.tool, "args_from": self.args_from,
                "when": self.when, "support": self.support,
                "evidence": self.evidence, "because": self.because}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Rule:
        return cls(rule_id=d["rule_id"], tool=d["tool"], args_from=d["args_from"],
                   when=d["when"], support=d["support"], evidence=d["evidence"],
                   because=d["because"])


@dataclass
class Workflow:
    name: str
    version: str
    rules: list[Rule] = field(default_factory=list)
    unproven: list[dict[str, Any]] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    failed_steps: int = 0
    source_traces: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "version": self.version,
                "rules": [r.to_dict() for r in self.rules],
                "unproven": self.unproven, "conflicts": self.conflicts,
                "failed_steps": self.failed_steps,
                "source_traces": self.source_traces}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Workflow:
        return cls(name=d["name"], version=d["version"],
                   rules=[Rule.from_dict(r) for r in d.get("rules", [])],
                   unproven=d.get("unproven", []), conflicts=d.get("conflicts", []),
                   failed_steps=d.get("failed_steps", 0),
                   source_traces=d.get("source_traces", []))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True),
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Workflow:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def compile_traces(steps: Iterable[dict[str, Any]], *, name: str = "retrace-workflow",
                   version: str = "1.0.0", min_support: int = 2) -> Workflow:
    """Compile validated trace steps into a Workflow.

    Only successful steps compile; failures are counted (they are the
    repair loop's input, not workflow material)."""
    groups: dict[tuple, dict[str, Any]] = {}
    failed = 0
    traces_seen: set[str] = set()
    for raw in steps:
        step = validate_step(raw, "compile_traces")
        traces_seen.add(step["trace_id"])
        if step["outcome"] != "success":
            failed += 1
            continue
        action = step["action"]
        args_from = dict(action.get("args_from") or {})
        signature = (action["tool"], tuple(sorted(args_from.items())))
        g = groups.setdefault(signature, {
            "tool": action["tool"], "args_from": args_from,
            "preds": defaultdict(list), "traces": set(),
            "evidence": [], "because": []})
        for pred in step["when"]:
            g["preds"][pred["key"]].append(pred)
        g["traces"].add(step["trace_id"])
        g["evidence"].append({"trace_id": step["trace_id"],
                              "step": step.get("step")})
        if step["because"] not in g["because"]:
            g["because"].append(step["because"])

    wf = Workflow(name=name, version=version, failed_steps=failed,
                  source_traces=sorted(traces_seen))
    rules: list[Rule] = []
    for i, g in enumerate(sorted(groups.values(),
                                 key=lambda g: (-len(g["traces"]), g["tool"]))):
        conflicts: list[dict[str, Any]] = []
        when = []
        for key in sorted(g["preds"]):
            merged = _generalise(key, g["preds"][key], conflicts)
            if merged is not None:
                when.append(merged)
        wf.conflicts.extend({"tool": g["tool"], **c} for c in conflicts)
        entry = {"tool": g["tool"], "args_from": g["args_from"], "when": when,
                 "support": len(g["traces"]), "evidence": g["evidence"],
                 "because": g["because"]}
        if len(g["traces"]) >= min_support:
            rules.append(Rule(rule_id=f"r{i + 1}", **entry))
        else:
            wf.unproven.append(entry)
    wf.rules = rules
    return wf


# -------------------------------------------------------------- executor


def _match(pred: dict[str, Any], observation: dict[str, Any]) -> bool:
    key, op = pred["key"], pred["op"]
    if op == "exists":
        return key in observation
    if key not in observation:
        return False
    got, want = observation[key], pred.get("value")
    try:
        if op == "eq":
            return got == want
        if op == "ne":
            return got != want
        if op == "gt":
            return got > want
        if op == "ge":
            return got >= want
        if op == "lt":
            return got < want
        if op == "le":
            return got <= want
        if op == "in":
            return got in want
    except TypeError:
        return False
    return False


@dataclass
class WorkflowExecutor:
    """Planner-free runtime. decide() returns the action to take, or
    None when no proven rule covers the observation -- the caller's
    signal to fall back to the planner/LLM."""

    workflow: Workflow

    def decide(self, observation: dict[str, Any]) -> dict[str, Any] | None:
        for rule in self.workflow.rules:
            if not all(_match(p, observation) for p in rule.when):
                continue
            args: dict[str, Any] = {}
            resolved = True
            for arg, source in rule.args_from.items():
                if source.startswith("observation."):
                    k = source[len("observation."):]
                    if k not in observation:
                        resolved = False
                        break
                    args[arg] = observation[k]
                elif source.startswith("literal:"):
                    args[arg] = json.loads(source[len("literal:"):])
                else:  # unknown source scheme: cannot resolve safely
                    resolved = False
                    break
            if not resolved:
                continue
            return {"tool": rule.tool, "args": args, "rule_id": rule.rule_id,
                    "evidence": rule.evidence}
        return None
