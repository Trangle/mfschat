"""CPO / critic stage 测试：注册与配置解析、loss 数值性质、tiny 端到端。

无 torch/transformers 的环境下，数值与 e2e 测试整体 skip（保持 import 安全）。
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

try:
    import torch
except ImportError:  # 无 torch 的轻量环境：数值/e2e 测试 skip，注册/解析照常跑
    torch = None

requires_torch = pytest.mark.skipif(torch is None, reason="需要 torch")
requires_heavy = pytest.mark.skipif(
    torch is None
    or any(importlib.util.find_spec(m) is None for m in ("transformers", "datasets")),
    reason="需要 transformers/datasets",
)


def test_stages_registered():
    from mfschat.train.stages import STAGE_REGISTRY

    assert "cpo" in STAGE_REGISTRY
    assert "critic" in STAGE_REGISTRY


def test_examples_parse():
    from mfschat.train.runner import build_stage_config, load_yaml_config
    from mfschat.train.stages._common import section

    cfg = build_stage_config(load_yaml_config(str(EXAMPLES / "cpo.yaml")))
    assert cfg.stage == "cpo"
    cpo = section(cfg, "cpo")
    assert float(cpo["beta"]) == 0.1
    assert float(cpo["nll_coef"]) == 1.0

    cfg = build_stage_config(load_yaml_config(str(EXAMPLES / "critic.yaml")))
    assert cfg.stage == "critic"
    critic = section(cfg, "critic")
    assert critic["loss_type"] == "mse"
    assert float(critic["huber_delta"]) == 1.0


from mfschat.train.stages.cpo import cpo_loss  # noqa: E402
from mfschat.train.stages.critic import critic_loss  # noqa: E402


@requires_torch
def test_cpo_loss_prefers_higher_chosen_logp():
    lp_r = torch.tensor([-5.0])
    len_c = torch.tensor([4.0])
    loss_high, _, _ = cpo_loss(torch.tensor([-2.0]), lp_r, len_c)
    loss_low, _, _ = cpo_loss(torch.tensor([-8.0]), lp_r, len_c)
    assert torch.isfinite(loss_high)
    assert loss_high < loss_low  # chosen logp 越高，总损失越低


@requires_torch
def test_cpo_loss_with_ref():
    len_c = torch.tensor([4.0])
    # policy 与 ref 完全相同时偏好项退化为 -logσ(0) = ln2
    _, pref, _ = cpo_loss(
        torch.tensor([-2.0]),
        torch.tensor([-5.0]),
        len_c,
        sum_ref_logp_c=torch.tensor([-2.0]),
        sum_ref_logp_r=torch.tensor([-5.0]),
    )
    assert math.isclose(pref.item(), math.log(2), rel_tol=1e-6)
    # nll_coef=0 时总值 == 偏好项
    total, pref2, _ = cpo_loss(
        torch.tensor([-2.0]),
        torch.tensor([-5.0]),
        len_c,
        nll_coef=0.0,
        sum_ref_logp_c=torch.tensor([-3.0]),
        sum_ref_logp_r=torch.tensor([-4.0]),
    )
    assert math.isclose(total.item(), pref2.item(), rel_tol=1e-6)


@requires_torch
def test_critic_loss_finite():
    pred = torch.tensor([0.5, -1.0, 2.0])
    target = torch.tensor([1.0, -0.5, 2.0])
    for loss_type in ("mse", "huber"):
        loss = critic_loss(pred, target, loss_type)
        assert torch.isfinite(loss)
    assert critic_loss(target, target, "mse").item() == 0.0
    with pytest.raises(ValueError):
        critic_loss(pred, target, "mae")


# ------------------------------------------------------------ tiny e2e


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_cpo_critic")
    model_dir = d / "model"
    model_dir.mkdir()

    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<pad>": 0, "<unk>": 1, "<s>": 2, "</s>": 3}
    words = (
        "the cat sat on mat dog runs fast slow red blue sky ground hello world answer question"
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
        max_position_embeddings=128,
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


def _write_yaml(path, body: str) -> str:
    path.write_text(body, encoding="utf-8")
    return str(path)


def _pref_data(d):
    data = d / "pref.jsonl"
    rows = [
        {"prompt": "hello world", "chosen": "hello world answer", "rejected": "dog runs"},
        {"prompt": "the cat", "chosen": "the cat sat", "rejected": "red sky"},
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return data


def _cpo_yaml(d, model_dir, data, out, extra_cpo: str = "") -> str:
    return _write_yaml(
        d / f"cpo_{out.name}.yaml",
        f"""
stage: cpo
model:
  model_name_or_path: {model_dir}
  dtype: float32
data:
  data_files: ["{data}"]
  format: dpo_pairwise
  max_length: 64
cpo:
  beta: 0.1
  nll_coef: 1.0
{extra_cpo}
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


@requires_heavy
def test_cpo_e2e_no_ref(tiny_model):
    d, model_dir = tiny_model
    out = d / "out_cpo"
    cfg = _cpo_yaml(d, model_dir, _pref_data(d), out)
    from mfschat.train.runner import run_train

    run_train(cfg)
    assert os.path.isdir(out) and os.listdir(out)


@requires_heavy
def test_cpo_e2e_with_ref(tiny_model):
    d, model_dir = tiny_model
    out = d / "out_cpo_ref"
    cfg = _cpo_yaml(
        d, model_dir, _pref_data(d), out, extra_cpo=f"  ref_model: {model_dir}\n"
    )
    from mfschat.train.runner import run_train

    run_train(cfg)
    assert os.path.isdir(out) and os.listdir(out)


@requires_heavy
def test_critic_e2e(tiny_model):
    d, model_dir = tiny_model
    data = d / "critic.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "content": "hello world"},
                {"role": "assistant", "content": "hello world answer"},
            ],
            "return": 1.0,
        },
        {
            "messages": [
                {"role": "user", "content": "the cat"},
                {"role": "assistant", "content": "the cat sat"},
            ],
            "return": -0.5,
        },
        {  # 无 return 的样本应被跳过而非报错
            "messages": [
                {"role": "user", "content": "red sky"},
                {"role": "assistant", "content": "blue sky"},
            ]
        },
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = d / "out_critic"
    cfg = _write_yaml(
        d / "critic.yaml",
        f"""
stage: critic
model:
  model_name_or_path: {model_dir}
  dtype: float32
data:
  data_files: ["{data}"]
  format: openai_messages
  max_length: 64
critic:
  loss_type: huber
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
    assert os.path.isdir(out) and os.listdir(out)
    saved_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert "SequenceClassification" in saved_cfg["architectures"][0]
    from transformers import AutoModelForSequenceClassification

    assert AutoModelForSequenceClassification.from_pretrained(out).num_labels == 1
