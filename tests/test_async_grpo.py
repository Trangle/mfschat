"""异步 GRPO + partial rollout 测试（全 CPU）：

- samples 层：RolloutSample 聚合/版本戳/staleness、TrajectoryStore
  快照恢复与过期、RolloutBuffer 整组取批/陈旧丢弃/溢出计数；
- MockBackend 分段可复现性（任意分段拼接 == 一次性生成）；
- RolloutProducer 同步驱动：partial 分段完成、跨版本三档门控
  （allow 旧行为 / strict 默认丢弃 / sync 同步钩子）、打分入缓冲、
  中途 snapshot/restore 后轨迹前缀保持并完成；
- 默认 staleness=1（常量）与显式传 2 的向后兼容；
- IS 校正数值：各 mode 权重、两因子拆分（split_is_log_ratio）
  恒等性与 loss stats 分开计量、staleness 校正对 loss 的影响方向；
- stage 端到端：tiny 模型 + mock/hf 后端各跑一轮冒烟；
- vLLM/SGLang 后端：fake 引擎边界（请求构造、行为 logp 提取、
  finish_reason 各取值映射、权重同步调用序列），未真机验证。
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


def _producer(
    segment_tokens=3,
    max_epochs=1,
    scorer=None,
    version_mode="strict",
    resume_sync_hook=None,
):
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
        trajectory_version_mode=version_mode,
        resume_sync_hook=resume_sync_hook,
    )
    return prod, backend, buffer, store


def test_producer_partial_rollout_cross_version():
    # 注：此用例专门验证 allow 模式的旧跨版本语义，故显式传
    # version_mode="allow"；producer/stage 的默认已改为 strict。
    prod, backend, buffer, store = _producer(version_mode="allow")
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


def test_producer_strict_is_default_and_drops_on_version_change():
    # max_epochs=2：被丢的 epoch0 轨迹由 epoch1 的新轨迹补上
    prod, backend, buffer, store = _producer(max_epochs=2)  # 不传 mode -> 默认 strict
    assert prod.trajectory_version_mode == "strict"
    prod.run_once()
    assert len(store) == 4  # 4 条轨迹各有一段 v0，未完成
    backend.set_policy_version(1)
    prod.run_once()  # 版本已变：strict 下整条丢弃，不续跑
    assert len(store) == 0 and buffer.stats()["n_put"] == 0
    assert prod.stats()["n_strict_dropped"] == 4
    # 后续新轨迹在 v1 内开/完，全部钉死单版本
    while prod.run_once():
        pass
    out = buffer.take_groups(2, 2)
    assert len(out) == 4
    for s in out:
        assert set(s.versions) == {1}


def test_producer_sync_mode_custom_hook_called_and_completes():
    calls: list[str] = []
    prod, backend, buffer, store = _producer(
        version_mode="sync", resume_sync_hook=lambda traj: calls.append(traj.traj_id)
    )
    prod.run_once()
    backend.set_policy_version(1)
    while prod.run_once():
        pass
    assert prod.done and len(store) == 0
    assert len(calls) >= 4  # 每条跨版本轨迹续跑前至少同步一次
    assert prod.stats()["n_resume_syncs"] == len(calls)
    out = buffer.take_groups(2, 2)
    assert len(out) == 4
    for s in out:  # 同步后仍跨版本完成（与 allow 的完成形态一致）
        assert s.versions[0] == 0 and s.versions[-1] == 1


def test_producer_sync_mode_falls_back_to_backend_hook():
    # 未注入自定义钩子时走后端 sync_for_resume 计数钩子（mock 无真权重）
    prod, backend, buffer, store = _producer(version_mode="sync")
    prod.run_once()
    backend.set_policy_version(1)
    while prod.run_once():
        pass
    assert backend.resume_sync_calls >= 4
    assert prod.stats()["n_resume_syncs"] == backend.resume_sync_calls
    assert len(buffer.take_groups(2, 2)) == 4


def test_producer_invalid_version_mode():
    from mfschat.data.samples.rollout_buffer import RolloutBuffer, TrajectoryStore
    from mfschat.train.async_rollout import MockBackend, RolloutProducer

    with pytest.raises(ValueError, match="trajectory_version_mode"):
        RolloutProducer(
            MockBackend(),
            RolloutBuffer(),
            TrajectoryStore(),
            [{"prompt_id": "p0", "group_id": "g0", "text": "x", "prompt_ids": [1]}],
            trajectory_version_mode="bogus",
        )


def test_default_max_staleness_is_one_and_explicit_two_still_usable():
    from mfschat.data.samples.rollout_buffer import RolloutBuffer
    from mfschat.train.stages.async_grpo import DEFAULT_MAX_STALENESS

    assert DEFAULT_MAX_STALENESS == 1
    # 向后兼容：显式 max_staleness=2 时，落后恰好 2 的样本不丢
    buf = RolloutBuffer(capacity=10)
    for _ in range(2):
        buf.put(_sample(gid="g0", segs=[_seg([3], version=0, finished=True)]))
    out = buf.take_groups(1, 2, current_version=2, max_staleness=2)
    assert len(out) == 2 and buf.stats()["n_stale_dropped"] == 0
    # 而默认口径 1 下同样的样本会被丢
    buf2 = RolloutBuffer(capacity=10)
    for _ in range(2):
        buf2.put(_sample(gid="g0", segs=[_seg([3], version=0, finished=True)]))
    out2 = buf2.take_groups(1, 2, current_version=2, max_staleness=DEFAULT_MAX_STALENESS)
    assert out2 == [] and buf2.stats()["n_stale_dropped"] == 2


def test_segment_train_logps_roundtrip_and_aggregation():
    from mfschat.data.samples.rollout_buffer import RolloutSegment

    seg = RolloutSegment(
        token_ids=[3, 4],
        token_logps=[-1.0, -2.0],
        policy_version=1,
        train_token_logps=[-0.9, -1.8],
    )
    back = RolloutSegment.from_dict(seg.to_dict())
    assert back.train_token_logps == [-0.9, -1.8]
    # 旧快照（无该字段）可解析，值为 None
    old = RolloutSegment.from_dict(
        {"token_ids": [3], "token_logps": [-1.0], "policy_version": 0}
    )
    assert old.train_token_logps is None
    with pytest.raises(ValueError):
        RolloutSegment(
            token_ids=[3], token_logps=[-1.0], policy_version=0, train_token_logps=[]
        )
    # 样本聚合：全段带齐才有值，任一段缺失 -> None
    full = _sample(
        segs=[
            RolloutSegment([3], [-1.0], 0, train_token_logps=[-0.9]),
            RolloutSegment([4], [-2.0], 0, finished=True, train_token_logps=[-1.9]),
        ]
    )
    assert full.train_token_logps == [-0.9, -1.9]
    mixed = _sample(
        segs=[
            RolloutSegment([3], [-1.0], 0, train_token_logps=[-0.9]),
            _seg([4], finished=True),
        ]
    )
    assert mixed.train_token_logps is None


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


# ------------------------------------------------- 引擎后端（fake 边界）


class _FakeLogprob:
    """vLLM Logprob 的最小替身：后端只读 .logprob 字段。"""

    def __init__(self, logprob: float) -> None:
        self.logprob = logprob


class _FakeTokensPrompt:
    def __init__(self, prompt_token_ids=None, **kwargs) -> None:
        self.prompt_token_ids = list(prompt_token_ids or [])


class _FakeSamplingParams:
    def __init__(self, **kwargs) -> None:
        self.kwargs = dict(kwargs)
        for k, v in kwargs.items():
            setattr(self, k, v)


class _FakeCompletionOutput:
    def __init__(self, token_ids, logprobs, finish_reason) -> None:
        self.token_ids = token_ids
        self.logprobs = logprobs
        self.finish_reason = finish_reason


class _FakeVllmModel:
    """vLLM worker 内模型句柄替身：记录 load_weights 调用。"""

    def __init__(self) -> None:
        self.load_calls: list[list] = []

    def load_weights(self, weights) -> None:
        self.load_calls.append(list(weights))


class _FakeLLM:
    """vLLM LLM 替身：脚本化 generate 输出 + TRL 路径的句柄链。"""

    def __init__(self, outputs) -> None:
        import types

        self._outputs = list(outputs)
        self.generate_calls: list = []
        self.model = _FakeVllmModel()
        self.llm_engine = types.SimpleNamespace(
            model_executor=types.SimpleNamespace(
                driver_worker=types.SimpleNamespace(
                    model_runner=types.SimpleNamespace(model=self.model)
                )
            )
        )

    def generate(self, prompts, params):
        import types

        self.generate_calls.append((prompts, params))
        return [types.SimpleNamespace(outputs=[self._outputs.pop(0)])]


def _vllm_output(token_ids, logps, finish_reason, *, decoy=True):
    """构造 CompletionOutput 替身：logprobs 为 {token_id: Logprob}。

    decoy 时在第一位置塞一个非采样 token 的条目，验证后端是按
    token id 取行为 logp 而非按位置/最大值蒙。
    """
    lp_dicts = []
    for i, (tid, lp) in enumerate(zip(token_ids, logps, strict=True)):
        d = {tid: _FakeLogprob(lp)}
        if decoy and i == 0:
            d[999] = _FakeLogprob(lp - 5.0)
        lp_dicts.append(d)
    return _FakeCompletionOutput(list(token_ids), lp_dicts, finish_reason)


@pytest.fixture()
def fake_vllm_modules(monkeypatch):
    """把 vllm / vllm.inputs 换成替身模块（本机未装 vllm 时必需）。"""
    import sys
    import types

    mod = types.ModuleType("vllm")
    mod.SamplingParams = _FakeSamplingParams
    mod.LLM = _FakeLLM
    inputs = types.ModuleType("vllm.inputs")
    inputs.TokensPrompt = _FakeTokensPrompt
    monkeypatch.setitem(sys.modules, "vllm", mod)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)
    return mod


class _FakeSglangEngine:
    """SGLang Engine 替身：脚本化 generate + 记录权重同步调用。"""

    def __init__(self, outputs=()) -> None:
        self._outputs = list(outputs)
        self.generate_calls: list[dict] = []
        self.weight_calls: list = []

    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        return self._outputs.pop(0)

    def begin_weight_update(self, selector="all"):
        self.weight_calls.append(("begin", selector))

    def update_weights_from_tensor(
        self, named_tensors=None, load_format=None, flush_cache=True
    ):
        self.weight_calls.append(
            ("update", [n for n, _ in named_tensors], load_format, flush_cache)
        )

    def end_weight_update(self):
        self.weight_calls.append(("end",))


class _FakeSglangEngineLegacy:
    """旧版 SGLang Engine 替身：无 weight-update session 方法。"""

    def __init__(self, outputs=()) -> None:
        self._outputs = list(outputs)
        self.generate_calls: list[dict] = []
        self.weight_calls: list = []

    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        return self._outputs.pop(0)

    def update_weights_from_tensor(
        self, named_tensors=None, load_format=None, flush_cache=True
    ):
        self.weight_calls.append(
            ("update", [n for n, _ in named_tensors], load_format, flush_cache)
        )


def _sglang_output(token_ids, logps, finish):
    """构造 SGLang generate 返回 dict 替身（meta_info 现行结构）。"""
    return {
        "text": "fake",
        "output_ids": list(token_ids),
        "meta_info": {
            "finish_reason": finish,
            "output_token_logprobs": [
                (lp, tid, None) for tid, lp in zip(token_ids, logps, strict=True)
            ],
        },
    }


def test_vllm_backend_missing_dep_error():
    import importlib.util

    if importlib.util.find_spec("vllm") is not None:
        pytest.skip("本机装有 vllm，缺失依赖路径不适用")
    from mfschat.train.async_rollout import VllmBackend

    with pytest.raises(ImportError, match=r"mfschat\[vllm\]"):
        VllmBackend("any-model")


def test_sglang_backend_missing_dep_error():
    import importlib.util

    if importlib.util.find_spec("sglang") is not None:
        pytest.skip("本机装有 sglang，缺失依赖路径不适用")
    from mfschat.train.async_rollout import SglangBackend

    with pytest.raises(ImportError, match=r"mfschat\[sglang\]"):
        SglangBackend("any-model")


def test_make_backend_engine_backends_injection():
    from mfschat.train.async_rollout import SglangBackend, VllmBackend, make_backend

    assert isinstance(make_backend("vllm", llm=_FakeLLM([])), VllmBackend)
    assert isinstance(make_backend("sglang", engine=_FakeSglangEngine()), SglangBackend)
    with pytest.raises(ValueError, match="unknown rollout backend"):
        make_backend("nope")


def test_vllm_backend_request_and_logp_extraction(fake_vllm_modules):
    from mfschat.train.async_rollout import VllmBackend

    llm = _FakeLLM([_vllm_output([11, 12], [-0.5, -1.25], "stop")])
    be = VllmBackend(llm=llm)
    out = be.generate_segment([1, 2], [3], max_new_tokens=5, temperature=0.7, top_p=0.9)
    assert out.token_ids == [11, 12] and out.finished
    # 按 token id 取行为 logp（第一位置有 decoy 条目，不影响结果）
    assert out.token_logps == [-0.5, -1.25]
    prompts, params = llm.generate_calls[0]
    assert prompts[0].prompt_token_ids == [1, 2, 3]  # prompt + prefix 续写
    assert params.kwargs["max_tokens"] == 5
    assert params.kwargs["temperature"] == 0.7 and params.kwargs["top_p"] == 0.9
    assert params.kwargs["logprobs"] == 0  # 只取采样 token 的行为 logp


@pytest.mark.parametrize(
    "reason,finished", [("stop", True), ("length", False), ("abort", False)]
)
def test_vllm_backend_finish_reason_mapping(fake_vllm_modules, reason, finished):
    from mfschat.train.async_rollout import VllmBackend

    llm = _FakeLLM([_vllm_output([11], [-0.5], reason, decoy=False)])
    out = VllmBackend(llm=llm).generate_segment([1], [], max_new_tokens=1)
    assert out.finished is finished


def test_vllm_backend_missing_sampled_logp_raises(fake_vllm_modules):
    from mfschat.train.async_rollout import VllmBackend

    bad = _FakeCompletionOutput([11], [{999: _FakeLogprob(-0.5)}], "stop")
    llm = _FakeLLM([bad])
    with pytest.raises(RuntimeError, match="缺少采样 token"):
        VllmBackend(llm=llm).generate_segment([1], [], max_new_tokens=1)


def test_vllm_backend_sync_from_loads_all_params():
    torch = pytest.importorskip("torch")
    from mfschat.train.async_rollout import VllmBackend

    src = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    llm = _FakeLLM([])
    be = VllmBackend(llm=llm)
    be.sync_from(src)
    names = [name for call in llm.model.load_calls for name, _ in call]
    assert names == list(src.state_dict().keys())  # 逐参数、全覆盖（TRL 口径）
    loaded = {name: p for call in llm.model.load_calls for name, p in call}
    for name, p in src.state_dict().items():
        assert torch.equal(loaded[name], p)
    assert be.policy_version == 0  # sync_from 不递增版本（stage 的职责）


def test_vllm_backend_sync_from_unresolvable_handle():
    from mfschat.train.async_rollout import VllmBackend

    be = VllmBackend(llm=object())  # 无句柄链（如 V1 多进程引擎）
    with pytest.raises(RuntimeError, match="Weight Transfer"):
        be.sync_from(object())


def test_sglang_backend_request_and_extraction():
    from mfschat.train.async_rollout import SglangBackend

    eng = _FakeSglangEngine(
        [_sglang_output([21, 22], [-0.3, -0.9], {"type": "stop", "matched": 2})]
    )
    be = SglangBackend(engine=eng)
    out = be.generate_segment([5, 6], [7], max_new_tokens=4, temperature=0.8, top_p=0.95)
    assert out.token_ids == [21, 22] and out.finished
    assert out.token_logps == [-0.3, -0.9]  # 三元组 [0] 为行为 logp
    call = eng.generate_calls[0]
    assert call["input_ids"] == [5, 6, 7]  # prompt + prefix 续写
    assert call["sampling_params"] == {
        "max_new_tokens": 4,
        "temperature": 0.8,
        "top_p": 0.95,
    }
    assert call["return_logprob"] is True and call["logprob_start_len"] == -1


@pytest.mark.parametrize(
    "finish,finished",
    [
        ({"type": "stop", "matched": 2}, True),
        ({"type": "length", "length": 4}, False),
        ({"type": "abort", "message": "sync"}, False),
        ("stop", True),  # 旧版/OpenAI 兼容层的裸字符串
        ("length", False),
    ],
)
def test_sglang_backend_finish_reason_forms(finish, finished):
    from mfschat.train.async_rollout import SglangBackend

    eng = _FakeSglangEngine([_sglang_output([21], [-0.3], finish)])
    out = SglangBackend(engine=eng).generate_segment([5], [], max_new_tokens=1)
    assert out.finished is finished


def test_sglang_backend_sync_from_session_order():
    torch = pytest.importorskip("torch")
    from mfschat.train.async_rollout import SglangBackend

    src = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    eng = _FakeSglangEngine()
    be = SglangBackend(engine=eng)
    be.sync_from(src)
    kinds = [c[0] for c in eng.weight_calls]
    assert kinds == ["begin", "update", "end"]  # session 内更新（官方 refit 流程）
    _, names, load_format, flush_cache = eng.weight_calls[1]
    assert names == list(src.state_dict().keys())
    assert load_format is None and flush_cache is True
    assert be.policy_version == 0  # sync_from 不递增版本（stage 的职责）


def test_sglang_backend_sync_from_legacy_engine_without_session():
    torch = pytest.importorskip("torch")
    from mfschat.train.async_rollout import SglangBackend

    eng = _FakeSglangEngineLegacy()
    SglangBackend(engine=eng).sync_from(torch.nn.Linear(3, 2))
    assert [c[0] for c in eng.weight_calls] == ["update"]


def test_engine_backend_producer_partial_rollout(fake_vllm_modules):
    """新后端与 MockBackend 同契约：经 RolloutProducer 分段完成轨迹。"""
    from mfschat.data.samples.rollout_buffer import RolloutBuffer, TrajectoryStore
    from mfschat.train.async_rollout import RolloutProducer, VllmBackend

    outs = [
        _vllm_output([11, 12], [-0.5, -0.6], "length", decoy=False)
        for _ in range(4)  # 2 prompts x G=2 条轨迹的第一段（未完）
    ] + [
        _vllm_output([13], [-0.7], "stop", decoy=False)
        for _ in range(4)  # 每条轨迹的第二段（完结）
    ]
    backend = VllmBackend(llm=_FakeLLM(outs))
    buffer, store = RolloutBuffer(), TrajectoryStore()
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
        segment_tokens=2,
        max_total_tokens=64,
        scorer=lambda p, c: 1.0,
        max_epochs=1,
    )
    while prod.run_once():
        pass
    assert prod.done and len(store) == 0
    got = buffer.take_groups(2, 2)
    assert len(got) == 4
    for s in got:
        assert s.finished and len(s.segments) == 2  # partial 分段后完成
        assert s.token_ids == [11, 12, 13] and len(s.token_logps) == 3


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


def test_is_split_components():
    torch = pytest.importorskip("torch")
    from mfschat.train.stages.async_grpo import is_weights, split_is_log_ratio

    cur = torch.tensor([-1.0, -2.0, -0.5])
    beh = torch.tensor([-1.0, -1.0, -2.0])  # 推理引擎产出的行为 logp
    train_beh = torch.tensor([-0.9, -1.2, -1.8])  # 同版本 trainer 侧 old logp
    total, disc, stale = split_is_log_ratio(cur, beh, train_beh)
    assert torch.allclose(disc, train_beh - beh)  # 训练-推理分布差
    assert torch.allclose(stale, cur - train_beh)  # 策略过期
    assert torch.allclose(disc + stale, total)  # 两因子恒等重组总比率
    # 缺 trainer 侧 old logp：两因子不可分（missing old logits）
    total2, disc2, stale2 = split_is_log_ratio(cur, beh)
    assert torch.allclose(total2, total) and disc2 is None and stale2 is None
    # 拆分不改变权重数值
    w1 = is_weights(cur, beh, "token_truncate", clip_max=10.0)
    w2 = is_weights(cur, beh, "token_truncate", clip_max=10.0, train_beh_logps=train_beh)
    assert torch.allclose(w1, w2)


def test_async_loss_reports_split_stats_only_with_train_logps():
    torch = pytest.importorskip("torch")
    from mfschat.data.samples.rollout_buffer import RolloutSegment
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
    kw = {"device": "cpu", "is_mode": "token_truncate", "is_clip_max": 10.0}
    # train logp == 行为 logp -> 分布差因子为 0，过期因子即总比率
    s = _sample(
        segs=[
            RolloutSegment(
                [3, 4, 5, 6],
                [-4.0] * 4,
                0,
                finished=True,
                train_token_logps=[-4.0] * 4,
            )
        ],
        reward=1.0,
    )
    _, st = async_grpo_loss(model, [s], [1.0], **kw)
    assert st["mean_abs_is_discrepancy"] == pytest.approx(0.0)
    assert st["mean_abs_is_staleness"] == pytest.approx(st["mean_abs_log_ratio"])
    # 无 train logp 的样本：不报告拆分项（不可分，不编造）
    s2 = _sample(segs=[_seg([3, 4, 5, 6], finished=True)], reward=1.0)
    _, st2 = async_grpo_loss(model, [s2], [1.0], **kw)
    assert "mean_abs_is_discrepancy" not in st2 and "mean_abs_is_staleness" not in st2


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
