"""自有循环 stage 设备放置回归测试。

ppo/rlcd/rlcd2/treeopsd 是手写循环、不走 HF Trainer，此前从未对
模型做设备放置：device 恒从已加载模型参数推导，而 load_* 从不
.to()，于是模型全程驻留 CPU、GPU 空转（2026-11-01 Colab v9d
实测 rlcd2 在 T4 上纯 CPU 跑 2074s）。本文件锁定三件事：

1. _common.resolve_train_device 的选型口径（CUDA 可用 -> cuda 并按
   LOCAL_RANK 选卡；不可用 -> cpu；GPU backend 配置在无卡时只警告
   回退、不报错，CPU 机器行为与此前一致）。
2. 四个 stage 的接线（AST）：run() 都经 resolve_train_device 定
   设备，且每份模型拷贝都被放到该设备（显式 .to(device)，或在
   放置之后 deepcopy 继承——ppo 的 ref、treeopsd 的 behavior）。
3. CPU tiny 真跑四个 stage 各一遍（本机无 GPU，设备解析为 cpu），
   断言产物落盘，证放置改动在 CPU 机器上零回归。
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

STAGES_DIR = Path(__file__).resolve().parent.parent / "src" / "mfschat" / "train" / "stages"


# ------------------------------------------------------------ helper 选型


def _cfg(backend: str | None = None):
    extra = {} if backend is None else {"parallel": {"backend": backend}}
    return SimpleNamespace(extra=extra)


def test_resolve_train_device_cpu_when_no_cuda():
    import torch

    from mfschat.train.stages._common import resolve_train_device

    assert resolve_train_device(None, _cuda_available=False) == torch.device("cpu")
    assert resolve_train_device(_cfg("none"), _cuda_available=False) == torch.device("cpu")


def test_resolve_train_device_gpu_backend_without_cuda_falls_back_cpu(capsys):
    import torch

    from mfschat.train.stages._common import resolve_train_device

    for backend in ("deepspeed", "fsdp2", "megatron"):
        dev = resolve_train_device(_cfg(backend), _cuda_available=False)
        assert dev == torch.device("cpu")  # 只警告回退，不报错
    assert "CUDA 不可用" in capsys.readouterr().out


def test_resolve_train_device_cuda_and_local_rank(monkeypatch):
    from mfschat.train.stages._common import resolve_train_device

    monkeypatch.delenv("LOCAL_RANK", raising=False)
    dev = resolve_train_device(_cfg("none"), _cuda_available=True)
    assert dev.type == "cuda" and dev.index == 0
    monkeypatch.setenv("LOCAL_RANK", "2")
    dev = resolve_train_device(None, _cuda_available=True)
    assert dev.type == "cuda" and dev.index == 2


def test_resolve_train_device_reads_torch_cuda_availability(monkeypatch):
    import torch

    from mfschat.train.stages._common import resolve_train_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_train_device(None) == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    assert resolve_train_device(None).type == "cuda"


# ------------------------------------------------------------ stage 接线（AST）


def _run_assignments(stage: str):
    """stage 文件中 run() 内的赋值语句 [(target_name, value_node, lineno)]。"""
    tree = ast.parse((STAGES_DIR / f"{stage}.py").read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name):
                out.append((t.id, node.value, node.lineno))
    return out


def _is_to_device_call(value, source_name: str) -> bool:
    """形如 <source_name>.to(device) 的调用。"""
    return (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "to"
        and isinstance(value.func.value, ast.Name)
        and value.func.value.id == source_name
        and len(value.args) == 1
        and isinstance(value.args[0], ast.Name)
        and value.args[0].id == "device"
    )


def _is_deepcopy_call(value) -> bool:
    """赋值右值是否为 deepcopy 调用（允许 .eval() 等链式收尾）。"""
    node = value
    while isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "deepcopy":
            return True
        node = node.func.value
    return False


# 每份模型拷贝的期望放置方式：placed=显式 .to(device)；inherited=在
# 被放置的模型之后 deepcopy（设备随拷贝继承）
_EXPECTED = {
    "ppo": {"policy": "placed", "ref": "inherited", "critic_base": "placed"},
    "rlcd": {"model": "placed", "anchor": "placed"},
    "rlcd2": {"model": "placed", "ref": "placed"},
    "treeopsd": {"model": "placed", "behavior": "inherited"},
}


@pytest.mark.parametrize("stage", sorted(_EXPECTED))
def test_stage_device_wiring(stage):
    assigns = _run_assignments(stage)

    # device 必须经统一 helper 定，不再从模型参数反推
    dev_lines = [
        ln
        for name, value, ln in assigns
        if name == "device"
        and isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "resolve_train_device"
    ]
    assert dev_lines, f"{stage}: 未见 device = resolve_train_device(cfg)"
    dev_line = min(dev_lines)

    placed_at = {}
    for name, value, ln in assigns:
        if _is_to_device_call(value, name):
            placed_at[name] = ln
    deepcopy_at = {name: ln for name, value, ln in assigns if _is_deepcopy_call(value)}

    for copy_name, how in _EXPECTED[stage].items():
        if how == "placed":
            assert copy_name in placed_at, f"{stage}: {copy_name} 未 .to(device)"
            assert placed_at[copy_name] > dev_line
        else:
            assert copy_name in deepcopy_at, f"{stage}: {copy_name} 未见 deepcopy"
            # deepcopy 必须发生在源模型放置之后，设备才能随拷贝继承
            assert deepcopy_at[copy_name] > min(placed_at.values())


# ------------------------------------------------------------ CPU tiny 真跑


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    d = tmp_path_factory.mktemp("tiny_device")
    model_dir = d / "model"
    model_dir.mkdir()

    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<pad>": 0, "<unk>": 1, "<s>": 2, "</s>": 3}
    words = (
        "the cat sat on mat dog runs fast slow red blue sky ground hello world "
        "answer question looks what is and 2 3 4 6 7"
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


def _decision_rows() -> list[dict]:
    rows = []
    for state, ans in [("the sky is", " blue"), ("the ground is", " red")]:
        q = {"name": "color", "type": "choice", "options": [" red", " blue"], "answer": ans}
        rows.append({"state": state, "questions": [q]})
    return rows


def _run_and_assert(cfg_path, out):
    import torch

    if torch.cuda.is_available():
        pytest.skip("本用例只验 CPU 机器路径（设备应解析为 cpu）")
    from mfschat.train.runner import run_train

    run_train(cfg_path)
    assert (out / "model.safetensors").exists() or (out / "adapter_model.safetensors").exists()


def test_rlcd_cpu_e2e(tiny_model):
    d, model_dir = tiny_model
    data = d / "rlcd.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in _decision_rows()), encoding="utf-8")
    out = d / "out_rlcd"
    cfg = _write(
        d / "rlcd.yaml",
        f"""
stage: rlcd
model:
  model_name_or_path: {model_dir}
  dtype: float32
data:
  data_files: ["{data}"]
  format: decision
rlcd:
  stage: 1
  num_rationales: 2
  max_rationale_length: 8
train:
  lr: 1.0e-3
  epochs: 1
  output_dir: {out}
parallel:
  backend: none
""",
    )
    _run_and_assert(cfg, out)
    assert (out / "calibration.json").exists()


def test_rlcd2_cpu_e2e(tiny_model):
    d, model_dir = tiny_model
    data = d / "rlcd2.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in _decision_rows()), encoding="utf-8")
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
    _run_and_assert(cfg, out)


def test_ppo_cpu_e2e(tiny_model):
    d, model_dir = tiny_model
    data = d / "prompts.jsonl"
    rows = [
        {"prompt": "What is 2 + 2? Give the final answer in \\boxed{}.", "answer": "4"},
        {"prompt": "What is 3 + 3? Give the final answer in \\boxed{}.", "answer": "6"},
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = d / "out_ppo"
    cfg = _write(
        d / "ppo.yaml",
        f"""
stage: ppo
model:
  model_name_or_path: {model_dir}
  dtype: float32
data:
  data_files: ["{data}"]
  format: grpo_prompts
rl:
  reward_names: [math_accuracy]
  temperature: 1.0
ppo:
  beta: 0.04
  ppo_epochs: 1
  max_completion_length: 8
train:
  lr: 1.0e-3
  epochs: 1
  batch_size: 2
  output_dir: {out}
parallel:
  backend: none
""",
    )
    _run_and_assert(cfg, out)
    assert (out / "critic" / "value_head.pt").exists()


def test_treeopsd_cpu_e2e(tiny_model):
    d, model_dir = tiny_model
    data = d / "traj.jsonl"

    def traj(a1, a2, reward):
        return {
            "messages": [
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": "And 3 + 3?"},
                {"role": "assistant", "content": a2},
            ],
            "reward": reward,
        }

    rows = [
        traj("2 + 2 is 4.", "3 + 3 is 6.", 1),
        traj("2 + 2 is 4.", "3 + 3 is 7.", 0),
        traj("2 + 2 is 3.", "3 + 3 is 6.", 0),
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = d / "out_treeopsd"
    cfg = _write(
        d / "treeopsd.yaml",
        f"""
stage: treeopsd
model:
  model_name_or_path: {model_dir}
  dtype: float32
data:
  data_files: ["{data}"]
  format: openai_messages
treeopsd:
  tau: 1.0
train:
  lr: 1.0e-3
  epochs: 1
  output_dir: {out}
parallel:
  backend: none
""",
    )
    _run_and_assert(cfg, out)
