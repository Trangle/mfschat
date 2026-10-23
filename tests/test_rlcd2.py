"""RLCD2 整批测试：奖励/优势/KL 纯函数、门控信号与 AUROC、USP 官方
格式对齐、rsft 消息合成，以及 tiny 模型 CPU 端到端（rsft / rlcd2 /
decide 门控）。无 torch 时相关用例 skip。
"""

from __future__ import annotations

import json

import pytest

# ------------------------------------------------------------ 奖励层纯函数


def test_proper_score_brier():
    pytest.importorskip("torch")
    from mfschat.data.rewards.rlcd2 import proper_score

    assert proper_score([1.0, 0.0], 0, "brier") == pytest.approx(1.0)
    assert proper_score([0.5, 0.5], 0, "brier") == pytest.approx(0.5)
    # log 规则：S = log p_target
    assert proper_score([0.25, 0.75], 1, "log") == pytest.approx(-0.2876820724517809)


def test_rlcd2_reward_rules():
    pytest.importorskip("torch")
    from mfschat.data.rewards.rlcd2 import rlcd2_reward

    p0, p1 = [0.5, 0.5], [0.9, 0.1]
    # 过短 trace（<=8 token）奖励置零，哪怕 p1 更好
    assert rlcd2_reward(p0, p1, 0, 8, rule="log") == 0.0
    gain = rlcd2_reward(p0, p1, 0, 9, rule="log")
    import math

    assert gain == pytest.approx(math.log(0.9) - math.log(0.5))
    # 超预算长度惩罚：B=100 时 200 token -> 罚 100 * 1e-4
    penalized = rlcd2_reward(p0, p1, 0, 200, rule="log", budget=100)
    assert penalized == pytest.approx(gain - 0.01)
    # p1 变差 -> 负奖励
    assert rlcd2_reward(p1, p0, 0, 50, rule="log") < 0


def test_group_advantages_center_clip_no_std():
    from mfschat.data.rewards.rlcd2 import group_advantages

    assert group_advantages([0.0, 1.0, 2.0]) == [-1.0, 0.0, 1.0]  # 只中心化
    assert group_advantages([0.0, 100.0]) == [-5.0, 5.0]  # 截断 ±5
    assert group_advantages([3.0, 3.0]) == [0.0, 0.0]
    assert group_advantages([]) == []


def test_kl_k3():
    from mfschat.data.rewards.rlcd2 import kl_k3

    assert kl_k3(-1.5, -1.5) == pytest.approx(0.0)  # 同分布为 0
    import math

    assert kl_k3(-2.0, -1.0) == pytest.approx(math.e - 2.0)  # log r = 1
    assert kl_k3(-1.0, -2.0) > 0  # k3 非负


def test_passes_gate():
    from mfschat.data.rewards.rlcd2 import passes_gate

    assert passes_gate([0.8, 0.2], 0.9)
    assert not passes_gate([0.95, 0.05], 0.9)
    assert not passes_gate([0.9, 0.1], 0.9)  # 严格小于


# ------------------------------------------------------------ 门控与 AUROC


def test_gate_signals():
    from mfschat.serve.decide import gate_signals

    s = gate_signals([0.7, 0.3])
    assert s["max_prob"] == pytest.approx(0.7)
    assert s["margin"] == pytest.approx(0.4)
    assert 0.0 < s["neg_entropy"] < 1.0
    assert gate_signals([1.0])["neg_entropy"] == 1.0


def test_auroc():
    from mfschat.eval.gate import auroc

    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == pytest.approx(1.0)
    assert auroc([0.1, 0.2,  0.8, 0.9], [1, 1, 0, 0]) == pytest.approx(0.0)
    assert auroc([0.5, 0.5], [1, 0]) == pytest.approx(0.5)  # 并列
    assert auroc([0.5, 0.6], [1, 1]) == 0.5  # 无负例


def test_threshold_for_rate():
    from mfschat.eval.gate import threshold_for_rate

    confs = [float(i) for i in range(10)]
    thr = threshold_for_rate(confs, 0.30)
    assert sum(c < thr for c in confs) == 3  # 最低 30% 升级
    assert threshold_for_rate([], 0.3) == 0.0


def test_select_gate_signal_and_simulate():
    from mfschat.eval.gate import select_gate_signal, simulate_gate

    recs = []
    for conf_ne, correct in [(0.9, True), (0.8, True), (0.2, False), (0.1, False)]:
        recs.append(
            {
                "signals": {"max_prob": 0.6, "margin": 0.1, "neg_entropy": conf_ne},
                "correct": correct,
                "read_correct": correct,
                "think_correct": True,
            }
        )
    best, scores = select_gate_signal(recs)
    assert best == "neg_entropy" and scores["neg_entropy"] == pytest.approx(1.0)
    sim = simulate_gate(recs, 0.5, "neg_entropy")
    assert sim["read_acc"] == 0.5 and sim["think_acc"] == 1.0
    assert sim["gated_acc"] == 1.0 and sim["escalation_rate"] == 0.5


# ------------------------------------------------------------ rsft 消息合成


def test_reasoning_messages():
    from mfschat.data.schema import Message, Role, Sample
    from mfschat.train.stages.rsft import reasoning_messages

    traced = Sample(
        prompt="the sky is",
        meta={
            "questions": [
                {
                    "name": "color",
                    "type": "choice",
                    "options": [" red", " blue"],
                    "answer": " blue",
                    "trace": "the sky looks blue",
                },
                {
                    "name": "plain",
                    "type": "choice",
                    "options": [" red", " blue"],
                    "answer": " red",
                },
            ]
        },
    )
    chat = Sample(
        messages=[
            Message.text(Role.USER, "hello world"),
            Message.text(Role.ASSISTANT, "think first hello answer"),
        ]
    )
    convs, stats = reasoning_messages([traced, chat])
    assert stats == {"passthrough": 1, "synthesized": 1, "skipped_no_trace": 1}
    synth = convs[0]
    assert synth[0]["role"] == "user" and "Options:" in synth[0]["content"]
    assert synth[1]["content"] == "the sky looks blue\nAnswer: B"
    assert convs[1][1]["content"] == "think first hello answer"


# ------------------------------------------------------------ USP 官方对齐


_OFFICIAL_SCHEMA = [
    {
        "category": "查询天气",
        "category_description": "了解某地点某时间的天气情况。",
        "args": [
            {"name": "时间", "description": "用户明确提到的时间线索词。"},
            {"name": "地点", "description": "用户查询天气的目标地理位置。"},
        ],
    }
]


def test_normalize_usp_schema_official():
    from mfschat.data.formats.converters import normalize_usp_schema

    out = normalize_usp_schema(_OFFICIAL_SCHEMA)
    assert out[0]["name"] == "查询天气"
    assert out[0]["description"] == "了解某地点某时间的天气情况。"
    assert out[0]["args"][1] == {"name": "地点", "description": "用户查询天气的目标地理位置。"}
    # 本地旧式（args 为字符串列表）同样规范化
    legacy = normalize_usp_schema([{"name": "订酒店", "description": "订酒店", "args": ["城市"]}])
    assert legacy[0]["args"] == [{"name": "城市", "description": ""}]


def test_usp_official_record_and_target_shape():
    from mfschat.data.formats.converters import usp_intent_to_samples, usp_target_json
    from mfschat.train.stages._common import samples_from_records

    rec = {
        "id": "x-0",
        "task": "Intent Recognition",
        "source": "XingChen",
        "schema": _OFFICIAL_SCHEMA,
        "dialogs": [{"role": "user", "content": "明天的天气"}],
        "output": '[{"category": "查询天气", "args": [{"时间": "明天"}]}]',
    }
    samples = usp_intent_to_samples(rec)
    assert len(samples) == 1
    target = samples[0].messages[1].text_only()
    assert json.loads(target) == [{"category": "查询天气", "args": [{"时间": "明天"}]}]
    assert "查询天气" in samples[0].messages[0].text_only()
    # 自动探测：官方记录形（schema+dialogs+output）也识别为 usp_intent
    auto = samples_from_records([rec], "auto")
    assert auto and auto[0].meta.get("format") == "usp_intent"
    # 本地单意图旧形 -> 官方数组形
    tj = usp_target_json({"category": "查询天气", "args": {"时间": "明天", "地点": None}})
    assert json.loads(tj) == [{"category": "查询天气", "args": [{"时间": "明天"}]}]
    # 无参数 -> args 为 []（官方口径，非 null/{}）
    tj2 = usp_target_json({"category": "查询天气", "args": {}})
    assert json.loads(tj2) == [{"category": "查询天气", "args": []}]


def test_validate_results_official_shape():
    from mfschat.serve.intent import validate_results

    parsed = [
        {"category": "查询天气", "args": [{"时间": "明天", "多余": 1}, {"时间": "后天"}]},
        {"category": "不存在", "args": [{"x": 1}]},
    ]
    out = validate_results(parsed, _OFFICIAL_SCHEMA)
    assert out == [
        {"category": "查询天气", "args": [{"时间": "明天"}, {"时间": "后天"}]}
    ]


# ------------------------------------------------------------ tiny 模型端到端


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    d = tmp_path_factory.mktemp("tiny2")
    model_dir = d / "model"
    model_dir.mkdir()

    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<pad>": 0, "<unk>": 1, "<s>": 2, "</s>": 3}
    words = (
        "the cat sat on mat dog runs fast slow red blue sky ground hello world "
        "answer question looks"
    ).split()
    for w in words:
        vocab.setdefault(w, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(model_dir / "tokenizer.json"))

    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    cfg = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        bos_token_id=2,
        eos_token_id=3,
        pad_token_id=0,
    )
    LlamaForCausalLM(cfg).save_pretrained(str(model_dir))
    PreTrainedTokenizerFast(
        tokenizer_file=str(model_dir / "tokenizer.json"),
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    ).save_pretrained(str(model_dir))
    return d, str(model_dir)


def _write(path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    return str(path)


def _decision_rows(with_trace: bool) -> list[dict]:
    rows = []
    for state, ans in [("the sky is", " blue"), ("the ground is", " red")]:
        q = {
            "name": "color",
            "type": "choice",
            "options": [" red", " blue"],
            "answer": ans,
        }
        if with_trace:
            q["trace"] = "the sky looks blue"
        rows.append({"state": state, "questions": [q]})
    return rows


def test_rsft_e2e(tiny_model):
    d, model_dir = tiny_model
    data = d / "rsft.jsonl"
    data.write_text(
        "\n".join(json.dumps(r) for r in _decision_rows(with_trace=True)), encoding="utf-8"
    )
    out = d / "out_rsft"
    cfg = _write(
        d / "rsft.yaml",
        f"""
stage: rsft
model:
  model_name_or_path: {model_dir}
  dtype: float32
data:
  data_files: ["{data}"]
  format: decision
  max_length: 128
train:
  lr: 1.0e-3
  epochs: 1
  batch_size: 2
  grad_accum: 1
  output_dir: {out}
parallel:
  backend: none
""",
    )
    from mfschat.train.runner import run_train

    run_train(cfg)
    assert (out / "adapter_model.safetensors").exists() or (out / "model.safetensors").exists()


def test_rlcd2_e2e(tiny_model):
    d, model_dir = tiny_model
    data = d / "rlcd2.jsonl"
    data.write_text(
        "\n".join(json.dumps(r) for r in _decision_rows(with_trace=False)), encoding="utf-8"
    )
    out = d / "out_rlcd2"
    cfg = _write(
        d / "rlcd2.yaml",
        f"""
stage: rlcd2
model:
  model_name_or_path: {model_dir}
  dtype: float32
data:
  data_files: ["{data}"]
  format: decision
rlcd2:
  num_traces: 2
  max_trace_length: 8
  min_trace_tokens: 0
  gate: 1.1
train:
  lr: 1.0e-3
  epochs: 1
  output_dir: {out}
parallel:
  backend: none
""",
    )
    from mfschat.train.runner import run_train

    run_train(cfg)
    assert (out / "adapter_model.safetensors").exists() or (out / "model.safetensors").exists()
    cal = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
    assert cal["gate_threshold"] == 1.1 and "temperature" in cal


def test_decide_auto_think_e2e(tiny_model):
    _, model_dir = tiny_model
    from mfschat.serve.decide import Decider

    decider = Decider(model_dir)
    assert decider.gate_threshold == pytest.approx(0.9)  # 默认与训练门限同值
    qs = [{"name": "color", "type": "choice", "options": [" red", " blue"]}]
    read = decider.decide("the sky is", qs, auto_think=True, gate_threshold=0.0)
    assert read["color"]["path"] == "read" and "rationale" not in read["color"]
    think = decider.decide(
        "the sky is", qs, auto_think=True, gate_threshold=1.1, think_max_tokens=8
    )
    assert think["color"]["path"] == "think" and "rationale" in think["color"]
    assert think["color"]["gate_confidence"] < 1.1
