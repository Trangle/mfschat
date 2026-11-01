"""PT / RSFT 变长 labels 回归测试。

transformers 5.x 的 DataCollatorForLanguageModeling 对带预置 labels
的数据集先走 tokenizer.pad 全键张量化，变长 labels 会触发
"excessive nesting"；且 mlm=False 会用 input_ids 覆写 labels。
这里锁定 mfschat 内部 causal_lm_collator 的两点语义：能 pad 变长
labels，且逐字保留 PT 的全量 labels 与 RSFT 的 -100 mask labels。
另以本地 tiny 模型真跑两个 stage 各一个小训练，断言产物落盘。
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("datasets")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_pt_rsft")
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


def _write_yaml(path, body: str) -> str:
    path.write_text(body, encoding="utf-8")
    return str(path)


def test_causal_lm_collator_pads_and_preserves_variable_labels():
    from mfschat.train.stages._common import causal_lm_collator

    collate = causal_lm_collator(SimpleNamespace(pad_token_id=0, eos_token_id=3))
    batch = collate(
        [
            {
                "input_ids": [2, 10, 11, 12],
                "attention_mask": [1, 1, 1, 1],
                "labels": [-100, -100, 11, 12],
                "position_ids": [0, 1, 2, 3],
            },
            {
                "input_ids": [2, 20],
                "attention_mask": [1, 1],
                "labels": [2, 20],
                "position_ids": [0, 1],
            },
        ]
    )

    assert batch["input_ids"].tolist() == [[2, 10, 11, 12], [2, 20, 0, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1], [1, 1, 0, 0]]
    # 第一条的 -100 mask、第二条与 input_ids 相同的 PT labels 均原样保留；
    # 只有新补出的尾部用 -100。
    assert batch["labels"].tolist() == [[-100, -100, 11, 12], [2, 20, -100, -100]]
    assert batch["position_ids"].tolist() == [[0, 1, 2, 3], [0, 1, 0, 1]]


def test_pt_e2e_variable_length_batches(tiny_model):
    d, model_dir = tiny_model
    data = d / "pt.jsonl"
    rows = [
        {"text": t}
        for t in [
            "The number is three. The sky is blue and the ground is red.",
            "The number is five. The cat sat on the mat and the dog runs fast.",
            "The number is seven. The sky is red and the ground is blue.",
            "The number is nine. The dog sat on the ground and the cat runs slow.",
        ]
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = d / "out_pt"
    cfg = _write_yaml(
        d / "pt.yaml",
        f"""
stage: pt
model:
  model_name_or_path: {model_dir}
  dtype: float32
data:
  data_files: ["{data}"]
  format: pretrain_text
  max_length: 256
  packing: false
train:
  lr: 1.0e-5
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
    assert (out / "model.safetensors").exists()


def test_rsft_e2e_variable_length_masked_labels(tiny_model):
    d, model_dir = tiny_model
    data = d / "decisions_trace.jsonl"
    rows = [
        {
            "state": "The sky is clear today.",
            "questions": [
                {
                    "name": "color",
                    "type": "choice",
                    "options": [" red", " blue"],
                    "answer": " blue",
                    "trace": "The sky looks blue, so the color is blue.",
                }
            ],
        },
        {
            "state": "The ground is covered with grass.",
            "questions": [
                {
                    "name": "color",
                    "type": "choice",
                    "options": [" red", " green"],
                    "answer": " green",
                    "trace": "Grass is green, so the ground looks green.",
                }
            ],
        },
        {
            "state": "The fire truck is passing by.",
            "questions": [
                {
                    "name": "color",
                    "type": "choice",
                    "options": [" red", " blue"],
                    "answer": " red",
                    "trace": "Fire trucks are red, so the color is red.",
                }
            ],
        },
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = d / "out_rsft"
    cfg = _write_yaml(
        d / "rsft.yaml",
        f"""
stage: rsft
model:
  model_name_or_path: {model_dir}
  dtype: float32
data:
  data_files: ["{data}"]
  format: decision
  max_length: 256
train:
  lr: 1.0e-4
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
    assert (out / "model.safetensors").exists()
