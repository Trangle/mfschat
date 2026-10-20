"""CPU 端到端冒烟：本地造 tiny 模型，真跑 SFT / ORPO 各一步。

无 transformers/torch 时整体 skip（CI 轻量环境）。
历史上靠这个测试抓到 4 个真 bug：
- section() 对 dataclass 段 dict() 崩溃（全部 stage 不可运行）
- maybe_apply_lora 未解包 init_adapter 的 (model, cfg) 元组
- ORPO/SimPO 重建 TrainingArguments 时访问已删除的 warmup_ratio
- SyncRefModelCallback 鸭子类型在 transformers 5.x 下 AttributeError
"""

from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("datasets")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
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


def test_sft_e2e(tiny_model):
    d, model_dir = tiny_model
    data = d / "sft.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "content": "hello world"},
                {"role": "assistant", "content": "hello world answer"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "the cat"},
                {"role": "assistant", "content": "the cat sat"},
            ]
        },
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = d / "out_sft"
    cfg = _write_yaml(
        d / "sft.yaml",
        f"""
stage: sft
model:
  model_name_or_path: {model_dir}
  dtype: float32
data:
  data_files: ["{data}"]
  format: openai_messages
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
    )
    from mfschat.train.runner import run_train

    run_train(cfg)
    assert (out / "adapter_model.safetensors").exists() or (out / "model.safetensors").exists()


def test_orpo_e2e(tiny_model):
    pytest.importorskip("peft")
    d, model_dir = tiny_model
    data = d / "pref.jsonl"
    rows = [
        {"prompt": "hello world", "chosen": "hello world answer", "rejected": "dog runs"},
        {"prompt": "the cat", "chosen": "the cat sat", "rejected": "red sky"},
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = d / "out_orpo"
    cfg = _write_yaml(
        d / "orpo.yaml",
        f"""
stage: orpo
model:
  model_name_or_path: {model_dir}
  dtype: float32
data:
  data_files: ["{data}"]
  format: dpo_pairwise
  max_length: 64
orpo:
  lambda: 0.1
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
