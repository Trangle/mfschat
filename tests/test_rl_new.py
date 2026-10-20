"""OPD / MOPD / GSPO / Muon 新增能力的单测（纯 Python + torch CPU，无需 trl）。"""

import pytest

torch = pytest.importorskip("torch")

from mfschat.train.muon import Muon, zeropower_via_newton_schulz
from mfschat.train.stages.grpo import resolve_grpo_loss
from mfschat.train.stages.mopd import DomainBatchSampler


def test_zeropower_orthogonal():
    # Newton-Schulz（Jordan 系数）是近似正交化：核心性质是均衡奇异值，
    # 而非严格 U@U.T=I。测奇异值 max/min 比接近 1。
    G = torch.randn(8, 16)
    U = zeropower_via_newton_schulz(G, steps=5)
    s = torch.linalg.svdvals(U)
    ratio = (s.max() / s.min()).item()
    assert ratio < 2.0, f"奇异值未均衡: max/min={ratio:.3f}（输入约 3.0）"
    assert U.shape == G.shape and U.dtype == G.dtype


def test_muon_param_split():
    big = torch.nn.Parameter(torch.randn(64, 64))  # 4096 >= 128 -> muon
    small = torch.nn.Parameter(torch.randn(4, 4))  # 16 < 128 -> adam
    vec = torch.nn.Parameter(torch.randn(32))  # 1D -> adam
    opt = Muon([big, small, vec], lr=0.02, adam_lr=1e-3)
    by_id = {id(p): i for i, g in enumerate(opt.param_groups) for p in g["params"]}
    assert by_id[id(big)] == 0
    assert by_id[id(small)] == 1
    assert by_id[id(vec)] == 1
    assert opt.param_groups[0]["lr"] == 0.02
    assert opt.param_groups[1]["lr"] == 1e-3


def test_muon_step_reduces():
    torch.manual_seed(0)
    W = torch.nn.Parameter(torch.randn(32, 32))
    opt = Muon([W], lr=0.05, nesterov=False)
    x = torch.randn(16, 32)
    l0 = ((x @ W).pow(2)).mean().item()
    for _ in range(10):
        opt.zero_grad()
        ((x @ W).pow(2)).mean().backward()
        opt.step()
    l1 = ((x @ W).pow(2)).mean().item()
    assert l1 < l0, f"Muon 应下降 loss：{l0} -> {l1}"


def test_maybe_muon_optimizers():
    from mfschat.train.stages._common import maybe_muon_optimizers

    W = torch.nn.Parameter(torch.randn(32, 32))

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = W

    m = M()
    assert maybe_muon_optimizers(m, {}) == {}
    assert maybe_muon_optimizers(m, {"optim": "adamw_torch"}) == {}
    out = maybe_muon_optimizers(m, {"optim": "muon", "lr": 1e-4})
    opt, sched = out["optimizers"]
    assert isinstance(opt, Muon)
    assert sched is None
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-4 * 100)  # 默认 muon_lr=lr*100


def test_domain_batch_sampler_pure_and_repeat():
    domains = ["math"] * 7 + ["code"] * 5 + ["math"] * 3
    bs, repeat = 4, 3
    sampler = DomainBatchSampler(domains, batch_size=bs, repeat=repeat, seed=1)
    batches = list(sampler)
    # 每个 batch domain-pure
    for b in batches:
        ds = {domains[i] for i in b}
        assert len(ds) == 1, f"batch 不纯: {b}"
        assert len(b) <= bs
    # 每个 generation batch 连续重复 repeat 次
    assert len(batches) % repeat == 0
    for i in range(0, len(batches), repeat):
        assert batches[i] == batches[i + 1] == batches[i + 2]
    # len() 一致；全部 index 被覆盖
    assert len(sampler) == len(batches)
    seen = sorted(i for b in batches[::repeat] for i in b)
    assert seen == list(range(len(domains)))


def test_resolve_grpo_loss():
    assert resolve_grpo_loss("grpo", "token") == ("grpo", "token")
    assert resolve_grpo_loss("gspo", "token") == ("grpo", "sequence")  # GSPO 别名
    assert resolve_grpo_loss("gspo", "sequence") == ("grpo", "sequence")
    assert resolve_grpo_loss("luspo", "token") == ("luspo", "sequence")  # 强制
    assert resolve_grpo_loss("dapo", "token") == ("dapo", "token")
    assert resolve_grpo_loss("", "") == ("grpo", "token")


def test_new_stages_registered():
    import mfschat.train.stages as stages

    assert "opd" in stages.STAGE_REGISTRY
    assert "mopd" in stages.STAGE_REGISTRY
    assert "grpo" in stages.STAGE_REGISTRY


def test_megatron_map_and_roundtrip():
    from mfschat.train.parallel.megatron import (
        convert_hf_to_megatron_ranks,
        map_hf_key,
        merge_megatron_ranks,
    )

    # 映射表抽查（llama 系）
    assert map_hf_key("model.embed_tokens.weight") == (
        "transformer.embedding.word_embeddings.weight",
        "col",
    )
    assert map_hf_key("model.layers.3.self_attn.q_proj.weight") == ("__QKV__/3", "qkv")
    assert map_hf_key("model.layers.3.mlp.gate_proj.weight") == (
        "__GATE_UP__/3",
        "gate_up",
    )
    assert map_hf_key("model.layers.3.mlp.down_proj.weight") == (
        "transformer.layers.3.mlp.dense_4h_to_h.weight",
        "row",
    )
    assert map_hf_key("lm_head.weight") == ("transformer.output_layer.weight", "col")
    # qwen 别名
    assert map_hf_key("model.layers.0.self_attn.k_proj.weight", "qwen2") == (
        "__QKV__/0",
        "qkv",
    )
    try:
        map_hf_key("model.layers.0.self_attn.q_proj.weight", "gpt2")
        raise AssertionError("未知 family 应抛错")
    except ValueError:
        pass

    # 构造一个微型 MHA 模型做 roundtrip（tp=2）
    torch.manual_seed(0)
    H, IN, V, L = 32, 64, 128, 2  # hidden, inter, vocab, layers

    def rnd(*shape):
        return torch.randn(*shape)

    hf = {
        "model.embed_tokens.weight": rnd(V, H),
        "model.norm.weight": rnd(H),
        "lm_head.weight": rnd(V, H),
    }
    for i in range(L):
        p = f"model.layers.{i}"
        hf[f"{p}.input_layernorm.weight"] = rnd(H)
        hf[f"{p}.post_attention_layernorm.weight"] = rnd(H)
        hf[f"{p}.self_attn.q_proj.weight"] = rnd(H, H)
        hf[f"{p}.self_attn.k_proj.weight"] = rnd(H, H)
        hf[f"{p}.self_attn.v_proj.weight"] = rnd(H, H)
        hf[f"{p}.self_attn.o_proj.weight"] = rnd(H, H)
        hf[f"{p}.mlp.gate_proj.weight"] = rnd(IN, H)
        hf[f"{p}.mlp.up_proj.weight"] = rnd(IN, H)
        hf[f"{p}.mlp.down_proj.weight"] = rnd(H, IN)
    ranks = convert_hf_to_megatron_ranks(hf, tp_size=2, family="llama")
    assert len(ranks) == 2
    # 分片形状检查
    assert ranks[0]["transformer.embedding.word_embeddings.weight"].shape == (V // 2, H)
    assert ranks[0]["transformer.layers.0.attention.query_key_value.weight"].shape == (
        3 * H // 2,
        H,
    )
    assert ranks[0]["transformer.layers.0.mlp.dense_h_to_4h.weight"].shape == (IN, H)
    assert ranks[0]["transformer.layers.0.mlp.dense_4h_to_h.weight"].shape == (H, IN // 2)
    assert ranks[0]["transformer.layers.0.input_layernorm.weight"].shape == (H,)
    # roundtrip
    back = merge_megatron_ranks(ranks, family="llama")
    assert set(back) == set(hf), f"key 集合不一致: {set(hf) ^ set(back)}"
    for k in hf:
        assert torch.equal(back[k], hf[k]), f"roundtrip 不一致: {k}"


def test_mm_collator_and_image_detect():
    from mfschat.data.schema import ContentBlock, Message, Modality, Sample
    from mfschat.train.stages._common import sample_has_images
    from mfschat.train.stages.sft import _mm_collator

    class FakeTok:
        pad_token_id = 0

    s_plain = Sample(messages=[Message(role="user", content=[ContentBlock(Modality.TEXT, "hi")])])
    s_img = Sample(
        messages=[
            Message(
                role="user",
                content=[
                    ContentBlock(Modality.TEXT, "看图"),
                    ContentBlock(Modality.IMAGE, "http://x/y.png"),
                ],
            )
        ]
    )
    assert not sample_has_images(s_plain)
    assert sample_has_images(s_img)

    collate = _mm_collator(FakeTok())
    feats = [
        {"input_ids": [1, 2, 3], "labels": [1, 2, 3], "attention_mask": [1, 1, 1]},
        {"input_ids": [4, 5], "labels": [4, 5], "attention_mask": [1, 1]},
    ]
    batch = collate(feats)
    assert batch["input_ids"].shape == (2, 3)
    assert batch["labels"][1].tolist() == [4, 5, -100]
    assert batch["attention_mask"][1].tolist() == [1, 1, 0]


def test_eval_scoring(tmp_path):
    import json

    from mfschat.eval.runner import run_eval, score_prediction, summarize_eval

    assert score_prediction("答案是 2。", "2") == 1.0
    assert score_prediction("答案是 3。", "2") == 0.0
    assert score_prediction("  Paris ", "paris", mode="normalized_exact") == 1.0
    assert score_prediction("a", "b", mode="exact") == 0.0

    data = tmp_path / "q.jsonl"
    data.write_text(
        json.dumps({"prompt": "1+1=?", "reference": "gen:1+1=?"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    out = str(tmp_path / "r.jsonl")

    class FakeEngine:
        def generate(self, prompt, **kw):
            return f"gen:{prompt}"

    rp = run_eval(str(data), out, engine=FakeEngine())
    s = summarize_eval(rp)
    assert s["n"] == 1 and s["n_scored"] == 1 and s["accuracy"] == 1.0


# ---------- model soup ----------


def test_soup_avg():
    import torch

    from mfschat.export.soup import average_state_dicts

    a = {"w": torch.ones(2, 2), "b": torch.tensor([1.0, 3.0])}
    b = {"w": torch.full((2, 2), 3.0), "b": torch.tensor([3.0, 5.0])}
    out = average_state_dicts([a, b])
    assert torch.allclose(out["w"], torch.full((2, 2), 2.0))
    assert torch.allclose(out["b"], torch.tensor([2.0, 4.0]))
    # 加权
    out2 = average_state_dicts([a, b], weights=[3.0, 1.0])
    assert torch.allclose(out2["w"], torch.full((2, 2), 1.5))
    # key 不一致报错
    try:
        average_state_dicts([a, {"x": torch.ones(1)}])
    except ValueError:
        pass
    else:
        raise AssertionError("key 不一致应报错")
