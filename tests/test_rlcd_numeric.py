"""rlcd/rlcd2 数值护栏测试：fp16 极端 logits 下采样与读出不崩。

复现背景：Colab v9（T4、Qwen/Qwen2.5-0.5B、dtype=float16）上
rlcd 与 rlcd2 都在首个采样步崩于 transformers _sample 的
torch.multinomial —— RuntimeError: probability tensor contains
either inf, nan or element < 0。根因是纯 fp16 前向在个别位置吐
NaN/+inf logits，generate 的采样 softmax 前无人清洗（库自带
InfNanRemoveLogitsProcessor 默认不进链）。CPU tiny 预验用 fp32，
不复现。本文件以构造的 fp16 极端 logits 在 CPU 上断言护栏行为：
分布有限、非负、和为 1，采样不抛错，读出对 NaN 选项位给 0 概率。
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")


def _extreme_scores():
    """行 0：+inf 与有限值混合；行 1：NaN 与有限值；行 2：整行 NaN
    （前向全坏兜底）；行 3：正常极端量级（±80）；行 4：-inf mask。"""
    return torch.tensor(
        [
            [float("inf"), 1.0, -1.0, 80.0],
            [float("nan"), 2.0, -80.0, 0.0],
            [float("nan"), float("nan"), float("nan"), float("nan")],
            [80.0, -80.0, 0.0, -0.0],
            [float("-inf"), 3.0, float("-inf"), 1.0],
        ],
        dtype=torch.float16,
    )


def test_sanitize_logits_extreme():
    from mfschat.train.stages._common import sanitize_logits

    out = sanitize_logits(_extreme_scores(), tag="test-extreme")
    assert out.dtype == torch.float32
    assert not torch.isnan(out).any()
    assert not (out == float("inf")).any()
    # 每行至少一个有限值（softmax 有定义）
    assert torch.isfinite(out).any(dim=-1).all()
    assert out[0, 0] == 80.0  # +inf -> 行内最大有限值
    assert out[1, 0] == float("-inf")  # NaN -> -inf（不可采样）
    assert out[2].eq(0.0).all()  # 整行全坏 -> 置 0（均匀兜底）


def test_sanitize_logits_passthrough_normal(capsys):
    from mfschat.train.stages._common import sanitize_logits

    x = torch.tensor([[1.0, 2.0, -3.0]], dtype=torch.float16)
    out = sanitize_logits(x, tag="test-clean")
    assert out.dtype == torch.float32
    assert torch.allclose(out, x.float())
    assert capsys.readouterr().out == ""  # 无修正、无告警


def test_sampling_processor_multinomial_never_raises(capsys):
    from mfschat.train.stages._common import make_sampling_processor

    proc = make_sampling_processor()
    ids = torch.zeros((5, 1), dtype=torch.long)
    fixed = proc(ids, _extreme_scores())
    assert fixed.dtype == torch.float32
    probs = torch.softmax(fixed, dim=-1)
    assert torch.isfinite(probs).all()
    assert (probs >= 0).all()
    assert torch.allclose(probs.sum(-1), torch.ones(5), atol=1e-6)
    assert probs[2].tolist() == pytest.approx([0.25] * 4)  # 兜底行均匀
    for _ in range(64):
        torch.multinomial(probs, num_samples=1)  # 原崩点：不抛错即过
    assert "sampling" in capsys.readouterr().out  # 修正有告警，不静默


def test_stable_softmax_extreme_logits():
    from mfschat.train.stable_losses import stable_log_softmax, stable_softmax

    z = torch.tensor([80.0, -80.0, 0.0, float("-inf")])
    p = stable_softmax(z)
    assert torch.isfinite(p).all()
    assert (p >= 0).all()
    assert float(p.sum()) == pytest.approx(1.0, abs=1e-6)
    assert p[3] == 0.0  # -inf mask 位概率恰为 0
    assert p[0] > p[2] > p[1]
    lp = stable_log_softmax(z)
    assert torch.isfinite(lp[:3]).all()
    assert lp[3] == float("-inf")


class _StubTok:
    def __call__(self, text, return_tensors=None):
        from transformers import BatchEncoding

        return BatchEncoding({"input_ids": torch.zeros((1, 3), dtype=torch.long)})


class _StubModel:
    """只为 _readout_probs 提供 (1, 1, V) logits 的假模型。"""

    def __init__(self, row):
        self._logits = row.reshape(1, 1, -1)

    def __call__(self, **kw):
        class _Out:
            pass

        out = _Out()
        out.logits = self._logits
        return out


def test_rlcd2_readout_probs_extreme_fp16():
    from mfschat.train.stages.rlcd2 import _readout_probs

    row = torch.tensor(
        [80.0, -80.0, float("nan"), 5.0, float("-inf"), 0.0, 30.0, float("inf")],
        dtype=torch.float16,
    )
    model = _StubModel(row)
    probs = _readout_probs(
        model, _StubTok(), "p", "t", torch.tensor([0, 1, 3, 6]), torch.device("cpu"), "Answer:"
    )
    assert all(math.isfinite(p) and p >= 0 for p in probs)
    assert sum(probs) == pytest.approx(1.0, abs=1e-6)
    assert probs[0] == max(probs)
    # 选项位是 NaN 时：该选项概率为 0，其余正常归一
    probs_nan = _readout_probs(
        model, _StubTok(), "p", "t", torch.tensor([2, 3]), torch.device("cpu"), "Answer:"
    )
    assert probs_nan[0] == 0.0
    assert probs_nan[1] == pytest.approx(1.0)
