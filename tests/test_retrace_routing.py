"""ReTrace 编译层 + data 路由消费者测试.

覆盖：编译合并/支持度/证据（移植口径）、冻结路由用例、observe_file
特征、route_format 命中与回退、未注册格式防护、load_file 接入。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mfschat.data.formats import load_file
from mfschat.retrace import (
    Rule,
    Workflow,
    WorkflowExecutor,
    compile_traces,
    load_traces,
)
from mfschat.retrace.data_router import observe_file, route_format

ROOT = Path(__file__).resolve().parent.parent
TRACES = ROOT / "examples" / "retrace" / "traces.jsonl"
CASES = ROOT / "examples" / "retrace" / "cases.json"


@pytest.fixture(scope="module")
def starter_workflow() -> Workflow:
    return compile_traces(load_traces(TRACES), name="data-routing", version="1.0.0")


# ------------------------------------------------------------ 编译层（移植口径）


def test_compile_starter_traces(starter_workflow):
    wf = starter_workflow
    assert wf.source_traces == ["imp-a", "imp-b", "imp-c", "imp-d"]
    assert wf.failed_steps == 0
    assert wf.unproven == []
    tools = {r.tool for r in wf.rules}
    assert tools == {
        "sharegpt", "dpo_pairwise", "alpaca", "openai_messages",
        "embedding_triplet", "mm_pair", "pretrain_text",
    }
    sharegpt = next(r for r in wf.rules if r.tool == "sharegpt")
    assert sharegpt.support == 2
    assert {e["trace_id"] for e in sharegpt.evidence} == {"imp-a", "imp-b"}
    assert len(sharegpt.because) == 2


def test_frozen_routing_cases(starter_workflow):
    """冻结用例：覆盖形状必须路由正确，null 用例必须回退（不许乱覆盖）."""
    case_set = json.loads(CASES.read_text(encoding="utf-8"))
    ex = WorkflowExecutor(starter_workflow)
    for case in case_set["cases"]:
        decision = ex.decide(case["observation"])
        got = decision["tool"] if decision else None
        assert got == case["expected_tool"], case


# ------------------------------------------------------------ 观察与路由


def _write(tmp_path: Path, name: str, rows: list) -> Path:
    p = tmp_path / name
    if name.endswith(".jsonl"):
        p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    else:
        p.write_text(json.dumps(rows), encoding="utf-8")
    return p


def test_observe_file_flags(tmp_path):
    p = _write(tmp_path, "a.jsonl", [{"conversations": [{"from": "human", "value": "hi"}]}])
    obs = observe_file(p)
    assert obs["suffix"] == ".jsonl" and obs["first_is_str"] is False
    assert obs["has_conversations"] is True and obs["has_messages"] is False
    assert obs["n_keys"] == 1


def test_route_format_hits_and_fallbacks(tmp_path, starter_workflow):
    sg = _write(tmp_path, "sg.jsonl", [{"conversations": []}])
    assert route_format(sg, starter_workflow) == "sharegpt"
    om = _write(tmp_path, "om.jsonl", [{"messages": [{"role": "user", "content": "x"}]}])
    assert route_format(om, starter_workflow) == "openai_messages"
    # audio+text mm_pair 在 v1 编不出规则 -> None（回退 detect_format 处理）
    mm_audio = _write(tmp_path, "mm.jsonl", [{"audio": "a.wav", "text": "t"}])
    assert route_format(mm_audio, starter_workflow) is None
    # usp_intent 未进起始轨迹 -> None
    usp = _write(tmp_path, "u.jsonl", [{"schema": {}, "category": "x", "output": {}}])
    assert route_format(usp, starter_workflow) is None


def test_route_rejects_unregistered_format(tmp_path):
    """脏工件防护：规则指向注册表里不存在的格式时按未命中处理."""
    wf = Workflow(name="dirty", version="0", rules=[
        Rule(rule_id="r1", tool="no_such_format", args_from={},
             when=[{"key": "has_conversations", "op": "eq", "value": True}],
             support=5, evidence=[], because=["forged"]),
    ])
    p = _write(tmp_path, "sg.jsonl", [{"conversations": []}])
    assert route_format(p, wf) is None


# ------------------------------------------------------------ load_file 接入


def test_load_file_with_workflow_routes_and_loads(tmp_path, starter_workflow):
    rows = [{"messages": [{"role": "user", "content": "hello"},
                          {"role": "assistant", "content": "hi"}]}]
    p = _write(tmp_path, "chat.jsonl", rows)
    samples = load_file(p, workflow=starter_workflow)
    assert len(samples) == 1 and samples[0].messages  # openai_messages 转换成功
    # 传路径形式同样可用
    wf_path = tmp_path / "wf.json"
    starter_workflow.save(wf_path)
    assert len(load_file(p, workflow=wf_path)) == 1


def test_load_file_fallback_unchanged_without_workflow_hit(tmp_path, starter_workflow):
    # usp 文件：工作流未命中 -> detect_format 回退（转换可能需要 schema，
    # 这里只验证识别路径不因 workflow 存在而改变：用 audio mm_pair 文件）
    p = _write(tmp_path, "mm.jsonl", [{"audio": "a.wav", "text": "caption"}])
    with_workflow = load_file(p, workflow=starter_workflow)
    without = load_file(p)
    assert len(with_workflow) == len(without) == 1
