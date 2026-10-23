"""异步 GRPO + partial rollout 测试（全 CPU）：

- samples 层：RolloutSample 聚合/版本戳/staleness、TrajectoryStore
  快照恢复与过期、RolloutBuffer 整组取批/陈旧丢弃/溢出计数；
- MockBackend 分段可复现性（任意分段拼接 == 一次性生成）；
- RolloutProducer 同步驱动：partial 分段跨版本完成、打分入缓冲、
  中途 snapshot/restore 后轨迹前缀保持并完成；
- IS 校正数值：各 mode 权重、staleness 校正对 loss 的影响方向；
- stage 端到端：tiny 模型 + mock/hf 后端各跑一轮冒烟。
无 torch 时 e2e 与 loss 数值用例 skip。
"""

from __future__ import annotations

import json

import pytest


def _seg(ids, version=0, finished=False, logp=-2.0):
    from mfschat.data.samples.rollout_buffer import RolloutSegment

    return RolloutSegment(
        token_ids=list(ids),
        token_logps=[logp] * len(ids),
        policy_version=version,
        finished=finished,
    )


def _sample(gid="g0", segs=None, reward=None, traj_id=""):
    from mfschat.data.samples.rollout_buffer import RolloutSample

    s = RolloutSample(
        prompt_id="p0",
        group_id=gid,
        prompt_text="prompt",
        prompt_ids=[1, 2],
        traj_id=traj_id,
        segments=segs if segs is not None else [_seg([3, 4], finished=True)],
        reward=reward,
    )
    return s


# ------------------------------------------------------------ samples 层


def test_rollout_sample_aggregation_and_staleness():
    s = _sample(segs=[_seg([3, 4], version=1), _seg([5], version=3, finished=True)])
    assert s.token_ids == [3, 4, 5]
    assert len(s.token_logps) == 3
    assert s.finished and s.versions == [1, 3]
    assert s.oldest_version == 1 and s.newest_version == 3
    assert s.staleness(5) == 4  # 以最旧段为准
    # 已完结轨迹不能再续段
    with pytest.raises(ValueError):
        s.append_segment(_seg([6], version=3))


def test_trajectory_store_snapshot_restore_expire():
    from mfschat.data.samples.rollout_buffer import TrajectoryStore

    store = TrajectoryStore()
    store.put(_sample(segs=[_seg([3], version=0)], traj_id="t1"))
    store.put(_sample(segs=[_seg([3], version=5)], traj_id="t2"))
    assert len(store) == 2
    snaps = store.snapshot()
    json.dumps(snaps)  # 必须可 JSON 序列化（落盘检查点）
    store2 = TrajectoryStore()
    assert store2.restore(snaps) == 2
    assert store2.get("t1").token_ids == [3]
    # 过期：current=10、max_age=6 -> newest=0 的 t1（落后 10）丢弃，
    # newest=5 的 t2（落后 5）保留
    assert store2.expire(current_version=10, max_age_versions=6) == 1
    assert store2.ids() == ["t2"]
    # 已完成轨迹不许入 store
    with pytest.raises(ValueError):
        store.put(_sample(segs=[_seg([3], finished=True)], traj_id="t3"))


def test_buffer_complete_groups_only():
    from mfschat.data.samples.rollout_buffer import RolloutBuffer

    buf = RolloutBuffer(capacity=100)
    for _ in range(2):
        buf.put(_sample(gid="g0"))
    buf.put(_sample(gid="g1"))
    out = buf.take_groups(2, 2)
    assert len(out) == 2 and all(s.group_id == "g0" for s in out)
    assert len(buf) == 1  # g1 不完整组留在缓冲
    assert buf.take_groups(1, 2) == []
    # 未完成样本不许入 buffer
    with pytest.raises(ValueError):
        buf.put(_sample(segs=[_seg([3], finished=False)]))


def test_buffer_stale_drop_and_overflow_counts():
    from mfschat.data.samples.rollout_buffer import RolloutBuffer

    buf = RolloutBuffer(capacity=10)
    old = _sample(gid="g0", segs=[_seg([3], version=0, finished=True)])
    new = _sample(gid="g0", segs=[_seg([3], version=3, finished=True)])
    buf.put(old)
    buf.put(new)
    out = buf.take_groups(1, 2, current_version=3, max_staleness=1)
    assert out == []  # old 被丢 -> 组不完整
    assert buf.stats()["n_stale_dropped"] == 1
    assert len(buf) == 1

    buf2 = RolloutBuffer(capacity=3)
    for _ in range(5):
        buf2.put(_sample(gid="g9"))
    assert len(buf2) == 3 and buf2.stats()["n_overflow_dropped"] == 2


def test_buffer_wait_groups():
    from mfschat.data.samples.rollout_buffer import RolloutBuffer

    buf = RolloutBuffer()
    assert buf.wait_groups(1, 2, timeout=0.2) == []
    buf.put(_sample(gid="g0"))
    buf.put(_sample(gid="g0"))
    out = buf.wait_groups(1, 2, timeout=1.0)
    assert len(out) == 2


# ------------------------------------------------------------ MockBackend


def test_mock_backend_segmentation_invariance():
    from mfschat.train.async_rollout import MockBackend

    be = MockBackend(vocab_size=32, seed=7, min_len=10, max_len=10)
    one = be.generate_segment([1, 2], [], max_new_tokens=10, stream_id="s")
    assert one.finished and len(one.token_ids) == 10
    # 分三段续写：拼接结果与一次性生成逐 token 一致
    ids, logps, prefix = [], [], []
    for seg_len in (3, 3, 4):
        out = be.generate_segment([1, 2], prefix, max_new_tokens=seg_len, stream_id="s")
        ids += out.token_ids
        logps += out.token_logps
        prefix += out.token_ids
    assert ids == one.token_ids and logps == one.token_logps
    # 不同 stream 轨迹不同（组内多样性）
    other = be.generate_segment([1, 2], [], max_new_tokens=10, stream_id="t")
    assert other.token_ids != one.token_ids


def test_mock_backend_partial_then_finish():
    from mfschat.train.async_rollout import MockBackend

    be = MockBackend(vocab_size=32, seed=1, min_len=12, max_len=12)
    out1 = be.generate_segment([9], [], max_new_tokens=5, stream_id="x")
    assert not out1.finished and len(out1.token_ids) == 5
    out2 = be.generate_segment([9], out1.token_ids, max_new_tokens=100, stream_id="x")
    assert out2.finished and len(out1.token_ids) + len(out2.token_ids) == 12


# ------------------------------------------------------------ Producer


def _producer(segment_tokens=3, max_epochs=1, scorer=None):
    from mfschat.data.samples.rollout_buffer import RolloutBuffer, TrajectoryStore
    from mfschat.train.async_rollout import MockBackend, RolloutProducer

    backend = MockBackend(vocab_size=32, seed=3, min_len=7, max_len=7)
    buffer = RolloutBuffer()
    store = TrajectoryStore()
    prompts = [
        {"prompt_id": "p0", "group_id": "g0", "text": "prompt zero", "prompt_ids": [1, 2]},
        {"prompt_id": "p1", "group_id": "g1", "text": "prompt one", "prompt_ids": [4, 5]},
    ]
    prod = RolloutProducer(
        backend,
        buffer,
        store,
        prompts,
        group_size=2,
        segment_tokens=segment_tokens,
        max_total_tokens=64,
        scorer=scorer or (lambda p, c: 1.0 if "3" in c else 0.0),
        max_epochs=max_epochs,
    )
    return prod, backend, buffer, store


def test_producer_partial_rollout_cross_version():
    prod, backend, buffer, store = _producer()
    # 第一步：每条轨迹只走一段（7 token 目标 / 段长 3 -> 未完成）
    prod.run_once()
    assert len(store) == 4 and buffer.stats()["n_put"] == 0
    assert all(len(t.segments) == 1 for t in (store.get(i) for i in store.ids()))
    # 模拟 trainer 更新并同步版本：后续段带新版本戳（轨迹跨版本）
    backend.set_policy_version(1)
    while prod.run_once():
        pass
    assert prod.done and len(store) == 0
    out = buffer.take_groups(2, 2)
    assert len(out) == 4
    for s in out:
        assert s.finished and s.reward in (0.0, 1.0)
        assert len(s.segments) >= 2  # 确实分段
        assert s.versions[0] == 0 and s.versions[-1] == 1  # 跨版本轨迹
        assert len(s.token_ids) == 7


def test_producer_snapshot_restore_midflight():
    prod, backend, buffer, store = _producer()
    prod.run_once()
    snaps = store.snapshot()
    assert len(snaps) == 4 and all(len(d["segments"]) == 1 for d in snaps)
    # 模拟进程重启：新 store/producer 从快照恢复，未完成轨迹前缀保持
    from mfschat.data.samples.rollout_buffer import RolloutBuffer, TrajectoryStore
    from mfschat.train.async_rollout import MockBackend, RolloutProducer

    store2 = TrajectoryStore()
    assert store2.restore(snaps) == 4
    prod2 = RolloutProducer(
        MockBackend(vocab_size=32, seed=3, min_len=7, max_len=7),
        RolloutBuffer(),
        store2,
        prod.prompts,
        group_size=2,
        segment_tokens=3,
        max_total_tokens=64,
        scorer=lambda p, c: 0.5,
        max_epochs=1,
    )
    while prod2.run_once():
        pass
    assert prod2.done
    # 与不中断直跑的结果逐 token 一致（mock 确定性 + 前缀保持）
    prod3, _, buffer3, _ = _producer(scorer=lambda p, c: 0.5)
    while prod3.run_once():
        pass
    got = sorted(
        (s.group_id, tuple(s.token_ids)) for s in prod2.buffer.take_groups(2, 2)
    )
    want = sorted(
        (s.group_id, tuple(s.token_ids)) for s in buffer3.take_groups(2, 2)
    )
    assert got == want


def test_vllm_backend_is_explicit_todo():
    from mfschat.train.async_rollout import VllmBackend

    with pytest.raises(RuntimeError, match="TODO"):
        VllmBackend("any-model")


# ------------------------------------------------------------ IS 校正数值


def test_is_weights_modes():
    torch = pytest.importorskip("torch")
    from mfschat.train.stages.async_grpo import is_weights

    cur = torch.tensor([-1.0, -2.0, -0.5])
    beh = torch.tensor([-1.0, -1.0, -2.0])  # ratios: 1, e^-1, e^1.5
    import math

    w = is_weights(cur, beh, "none")
    assert torch.allclose(w, torch.ones(3))
    w = is_weights(cur, beh, "token_truncate", clip_max=2.0)
    assert w[0] == pytest.approx(1.0) and w[1] == pytest.approx(math.exp(-1))
    assert w[2] == pytest.approx(2.0)  # e^1.5 被截断
    w = is_weights(cur, beh, "token_mask", clip_min=0.5, clip_max=5.0)
    assert w[1] == 0.0  # e^-1 < 0.5 -> 掩码
    assert w[2] == pytest.approx(math.exp(1.5))
    w = is_weights(cur, beh, "token_clip", clip_min=0.8, clip_max=3.0)
    assert w[1] == pytest.approx(0.8) and w[2] == pytest.approx(3.0)
    w = is_weights(cur, beh, "sequence")
    assert w.dim() == 0  # 序列级标量
    assert float(w) == pytest.approx(math.exp((0.0 - 1.0 + 1.5) / 3))
    with pytest.raises(ValueError):
        is_weights(cur, beh, "bogus")


def test_compute_advantages_groupwise():
    from mfschat.train.stages.async_grpo import compute_advantages

    samples = [
        _sample(gid="a", reward=1.0),
        _sample(gid="a", reward=3.0),
        _sample(gid="b", reward=2.0),
        _sample(gid="b", reward=2.0),
    ]
    adv = compute_advantages(samples, scale_rewards=False)
    assert adv == [-1.0, 1.0, 0.0, 0.0]
    adv_s = compute_advantages(samples, scale_rewards=True)
    assert adv_s[0] == pytest.approx(-1.0, abs=1e-3)  # std=1 -> 不变（+1e-4 平滑）
    assert adv_s[2] == 0.0  # 组内等奖励 -> 0（std=0 不除）


def test_async_loss_staleness_correction_direction():
    """行为 logp 与当前 logp 相同 -> IS 权重 1，loss 等于无校正 PG；
    行为 logp 系统性偏低（采样更分散）-> 权重放大，loss 数值随之变。"""
    torch = pytest.importorskip("torch")
    from mfschat.train.stages.async_grpo import async_grpo_loss

    class _ConstModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logit = torch.nn.Parameter(torch.zeros(8))

        def forward(self, input_ids=None, **kw):
            n = input_ids.shape[1]
            logits = self.logit.repeat(n, 1).unsqueeze(0)
            return type("O", (), {"logits": logits})()

    model = _ConstModel()
    # 当前 policy 近均匀：每 token logp = -log(8)
    import math

    beh_same = [-math.log(8)] * 4
    beh_low = [-4.0] * 4  # 行为 logp 更低 -> ratio > 1
    s1 = _sample(segs=[_seg([3, 4, 5, 6], finished=True)], reward=1.0)
    s1.token_logps  # noqa
    s1.segments[0].token_logps = beh_same
    s2 = _sample(segs=[_seg([3, 4, 5, 6], finished=True)], reward=1.0)
    s2.segments[0].token_logps = beh_low
    kw = {"device": "cpu", "is_mode": "token_truncate", "is_clip_max": 10.0}
    loss1, st1 = async_grpo_loss(model, [s1], [1.0], **kw)
    loss2, st2 = async_grpo_loss(model, [s2], [1.0], **kw)
    assert st1["mean_is_weight"] == pytest.approx(1.0)
    assert st2["mean_is_weight"] > 1.0
    # loss = -mean(w*A*logp)：同 logp 下 loss 与 IS 权重成正比
    # （校正实实在在放大了这条陈旧样本的梯度贡献，而非被忽略）
    assert float(loss2) == pytest.approx(float(loss1) * st2["mean_is_weight"], rel=1e-4)


# ------------------------------------------------------------ stage 冒烟


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    d = tmp_path_factory.mktemp("tiny_async")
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


def _run_async_stage(tiny_model, backend: str):
    d, model_dir = tiny_model
    data = d / f"async_{backend}.jsonl"
    rows = [
        {"prompt": "the sky is", "answer": " blue"},
        {"prompt": "the cat sat", "answer": " mat"},
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = d / f"out_async_{backend}"
    cfg = _write(
        d / f"async_{backend}.yaml",
        f"""
stage: async_grpo
model:
  model_name_or_path: {model_dir}
  dtype: float32
data:
  data_files: ["{data}"]
  format: grpo_prompts
async:
  backend: {backend}
  segment_tokens: 2
  max_total_tokens: 6
  prompts_per_step: 1
  max_steps: 2
  sync_interval: 1
  max_staleness: 5
  wait_timeout: 20.0
  mock_min_len: 4
  mock_max_len: 6
rl:
  num_generations: 2
  reward_names: ["math_accuracy"]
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
    assert (out / "model.safetensors").exists() or (out / "adapter_model.safetensors").exists()


def test_async_grpo_stage_e2e_mock(tiny_model):
    _run_async_stage(tiny_model, "mock")


def test_async_grpo_stage_e2e_hf(tiny_model):
    _run_async_stage(tiny_model, "hf")
