"""rm stage 回归测试：causal LM 的 config num_labels=2 与 RewardTrainer 的兼容。

背景（Colab v9 预验定性的真 bug）：rm stage 曾把 causal LM 直接交给
TRL RewardTrainer，而 RewardTrainer 对实例化模型硬性校验
config.num_labels == 1；Qwen2.5-0.5B 的 config num_labels=2，
trainer 初始化即 ValueError。修法：rm stage 内改走
AutoModelForSequenceClassification(num_labels=1) 加载（与 critic
stage 同口径），本测试以 num_labels=2 的 tiny causal LM 复刻该前提，
断言 rm 端到端跑通且产物为可回读的 num_labels=1 序列分类模型。

无 torch/transformers/trl 的环境下 e2e 整体 skip（保持 import 安全）。
"""

from __future__ import annotations

import importlib.util
import json
import os

import pytest

try:
    import torch
except ImportError:  # 无 torch 的轻量环境：e2e skip，注册检查照常跑
    torch = None

requires_heavy = pytest.mark.skipif(
    torch is None
    or any(
        importlib.util.find_spec(m) is None for m in ("transformers", "datasets", "trl")
    ),
    reason="需要 transformers/datasets/trl",
)


def test_rm_stage_registered():
    from mfschat.train.stages import STAGE_REGISTRY

    assert "rm" in STAGE_REGISTRY


# ------------------------------------------------------------ tiny e2e


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_rm")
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
        # 复刻 Qwen2.5-0.5B 的 config 口径：causal LM 的 num_labels=2，
        # 正是旧 rm 路径喂给 RewardTrainer 时触发 ValueError 的前提
        num_labels=2,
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


@requires_heavy
def test_tiny_fixture_has_num_labels_2(tiny_model):
    _, model_dir = tiny_model
    from transformers import AutoConfig

    # 前提成立：底座 config 的 num_labels=2（旧路径会在此触发校验失败）
    assert AutoConfig.from_pretrained(model_dir).num_labels == 2


@requires_heavy
def test_rm_e2e_saves_sequence_classification(tiny_model):
    d, model_dir = tiny_model
    data = d / "rm_pairs.jsonl"
    rows = [
        {"prompt": "hello world", "chosen": "hello world answer", "rejected": "dog runs"},
        {"prompt": "the cat", "chosen": "the cat sat", "rejected": "red sky"},
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = d / "out_rm"
    cfg_path = d / "rm.yaml"
    cfg_path.write_text(
        f"""
stage: rm
model:
  model_name_or_path: {model_dir}
  dtype: float32
data:
  data_files: ["{data}"]
  format: dpo_pairwise
  max_length: 64
train:
  lr: 1.0e-3
  epochs: 1
  batch_size: 2
  grad_accum: 1
  output_dir: {out}
parallel:
  backend: none
""",
        encoding="utf-8",
    )
    from mfschat.train.runner import run_train

    run_train(str(cfg_path))
    assert os.path.isdir(out) and os.listdir(out)

    saved_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert "SequenceClassification" in saved_cfg["architectures"][0]
    # transformers 5.x 的 config.json 以 id2label/label2id 承载 num_labels
    # （单标签即 num_labels=1），不单独写 num_labels 键
    assert len(saved_cfg["id2label"]) == 1

    from transformers import AutoModelForSequenceClassification

    reloaded = AutoModelForSequenceClassification.from_pretrained(out)
    assert reloaded.config.num_labels == 1
    # 池化定位最后非 pad token 依赖 pad_token_id，保存/回读须一致
    assert reloaded.config.pad_token_id == saved_cfg["pad_token_id"] == 0
