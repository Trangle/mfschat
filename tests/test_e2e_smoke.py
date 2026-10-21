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


def test_embed_e2e(tiny_model, tmp_path):
    """embed stage：tiny BERT 双塔训练 + 向量导出 + 检索指标。"""
    d, _ = tiny_model
    # tiny BERT（与 tiny_model 同词表）
    import json as _json
    import shutil

    bert_dir = tmp_path / "bert"
    bert_dir.mkdir()
    src_tok = d / "model" / "tokenizer.json"
    shutil.copy(src_tok, bert_dir / "tokenizer.json")
    vocab = _json.loads(src_tok.read_text())["model"]["vocab"]
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    cfg = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=128,
    )
    BertModel(cfg).save_pretrained(str(bert_dir))
    PreTrainedTokenizerFast(
        tokenizer_file=str(bert_dir / "tokenizer.json"),
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    ).save_pretrained(str(bert_dir))

    data = tmp_path / "embed.jsonl"
    rows = [
        {"query": "hello world", "positive": "hello world answer", "negatives": ["dog runs"]},
        {"query": "the cat", "positive": "the cat sat", "negatives": ["red sky"]},
    ]
    data.write_text("\n".join(_json.dumps(r) for r in rows), encoding="utf-8")
    out = tmp_path / "out_embed"
    cfg_path = _write_yaml(
        tmp_path / "embed.yaml",
        f"""
stage: embed
model:
  model_name_or_path: {bert_dir}
  dtype: float32
data:
  data_files: ["{data}"]
  format: embedding_triplet
  max_length: 32
embed:
  pooling: mean
  temperature: 0.05
  matryoshka_dims: [16, 32]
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

    run_train(cfg_path)
    assert (out / "model.safetensors").exists()

    from mfschat.eval.retrieval import encode_texts, rank_metrics

    vecs = encode_texts(str(out), ["hello world", "the cat"])
    assert vecs.shape == (2, 32)
    m = rank_metrics(vecs, vecs, [{0}, {1}], ks=(1,))
    assert m["recall@1"] >= 0.0  # 随机初始化，只验链路


def test_decide_e2e(tiny_model):
    """decide：choice/noul/score 三原语结构与概率归一。"""
    _, model_dir = tiny_model
    from mfschat.serve.decide import Decider

    dec = Decider(model_dir)
    res = dec.decide(
        "the",
        [
            {"name": "next", "type": "choice", "options": [" cat", " dog", " sky"]},
            {"name": "is_cat", "type": "noul", "yes": " cat", "no": " dog"},
            {"name": "sev", "type": "score", "scale": [1, 2, 3]},
        ],
    )
    assert res["next"]["selected"] in (" cat", " dog", " sky")
    assert abs(sum(res["next"]["probs"].values()) - 1.0) < 1e-6
    assert 0.0 <= res["is_cat"]["p_yes"] <= 1.0
    assert 1.0 <= res["sev"]["value"] <= 3.0
    assert abs(sum(res["sev"]["distribution"].values()) - 1.0) < 1e-6


def test_api_decide_endpoint(tiny_model):
    """serve API：/v1/decide 端点（HFEngine 复用权重）。"""
    pytest.importorskip("fastapi")
    _, model_dir = tiny_model
    from fastapi.testclient import TestClient

    from mfschat.serve.api import create_app
    from mfschat.serve.engines import HFEngine

    engine = HFEngine(model_dir, device_map=None)
    client = TestClient(create_app(engine))
    r = client.post(
        "/v1/decide",
        json={
            "state": "the",
            "questions": [{"name": "next", "type": "choice", "options": [" cat", " dog"]}],
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["next"]["selected"] in (" cat", " dog")
    h = client.get("/health")
    assert h.status_code == 200


def test_lfm2_sft(tmp_path):
    """LFM2（Liquid）架构 SFT 冒烟：transformers 原生 lfm2 走通用加载路径。"""
    from transformers import Lfm2Config, Lfm2ForCausalLM

    from mfschat.train.runner import run_train

    model_dir = str(tmp_path / "lfm2")
    cfg_model = Lfm2Config(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        conv_L_cache=8,
        max_position_embeddings=256,
    )
    Lfm2ForCausalLM(cfg_model).save_pretrained(model_dir)
    tok_dir = os.path.join(os.path.dirname(__file__), "..", "..", "_tiny", "model")
    if not os.path.isdir(tok_dir):
        pytest.skip("tiny tokenizer fixture 不存在")
    from transformers import AutoTokenizer

    AutoTokenizer.from_pretrained(tok_dir).save_pretrained(model_dir)
    data = str(tmp_path / "sft.jsonl")
    with open(data, "w") as f:
        f.write(
            '{"messages": [{"role": "user", "content": "hi"}, '
            '{"role": "assistant", "content": "hello"}]}\n'
        )
    out = str(tmp_path / "out")
    cfg_path = str(tmp_path / "lfm2.yaml")
    with open(cfg_path, "w") as f:
        f.write(
            f"""stage: sft
model:
  model_name_or_path: {model_dir}
  dtype: float32
data:
  data_files: ["{data}"]
  format: openai_messages
  max_length: 128
train:
  lr: 1.0e-3
  epochs: 1
  batch_size: 1
  grad_accum: 1
  output_dir: {out}
parallel:
  backend: none
"""
        )
    run_train(cfg_path)
    assert os.path.isfile(os.path.join(out, "adapter_model.safetensors")) or os.path.isfile(
        os.path.join(out, "model.safetensors")
    )
