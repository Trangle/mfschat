"""async_grpo 的 GAC 梯度对齐稳定器测试（全 CPU）：

- gac_weight 数值性质：离散度 0（版本差 0/同分布）权重恒 1；
  离散度越大权重越小、单调衰减且以 floor 为下限；参数校验；
- segment_divergence：同分布为 0、恒定偏移只计均值项、抖动
  增大、空段为 0；
- gac_token_weights 段级门控：版本差 < min_staleness 的段不
  缩放、无版本上下文不缩放、陈旧且失配的段才缩放；
- parse_gac_config 默认关闭与 async.gac 嵌套 dict 透传；
- loss 接入：关闭时与基线逐数值一致（stats 无 GAC 项）；
  开启时陈旧失配段的梯度被缩放、stats 报告 GAC 项；新鲜段
  （含版本差 0）不受影响。
无 torch 时 loss/权重数值用例 skip。
"""

from __future__ import annotations

import math

import pytest


def _seg(ids, logps, version=0, finished=True):
    from mfschat.data.samples.rollout_buffer import RolloutSegment

    return RolloutSegment(
        token_ids=list(ids),
        token_logps=list(logps),
        policy_version=version,
        finished=finished,
    )


def _sample(segs, reward=1.0):
    from mfschat.data.samples.rollout_buffer import RolloutSample

    return RolloutSample(
        prompt_id="p0",
        group_id="g0",
        prompt_text="prompt",
        prompt_ids=[1, 2],
        segments=segs,
        reward=reward,
    )


# ------------------------------------------------------------ gac_weight


def test_gac_weight_zero_divergence_is_one():
    from mfschat.train.stages.async_grpo import gac_weight

    assert gac_weight(0.0) == 1.0
    assert gac_weight(0.0, floor=0.0, kappa=5.0) == 1.0
    # 负离散度（不应出现）钳到 0 -> 仍为 1，不放大梯度
    assert gac_weight(-3.0) == 1.0


def test_gac_weight_monotonic_decrease_with_floor():
    from mfschat.train.stages.async_grpo import gac_weight

    floor, kappa = 0.1, 1.0
    ds = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0]
    ws = [gac_weight(d, floor=floor, kappa=kappa) for d in ds]
    assert ws[0] == 1.0
    assert all(a > b for a, b in zip(ws, ws[1:]))  # 严格单调衰减
    assert all(w >= floor for w in ws)  # 下限
    assert gac_weight(1e6, floor=floor, kappa=kappa) == pytest.approx(floor)
    # 公式抽查
    assert gac_weight(1.0, floor=floor, kappa=kappa) == pytest.approx(
        floor + (1 - floor) * math.exp(-1.0)
    )
    # kappa 越大衰减越快；kappa=0 时恒 1（衰减关闭）
    assert gac_weight(1.0, kappa=2.0) < gac_weight(1.0, kappa=0.5)
    assert gac_weight(3.0, kappa=0.0) == 1.0
    # floor=0 合法：大离散度趋于 0
    assert gac_weight(50.0, floor=0.0) == pytest.approx(0.0, abs=1e-20)


def test_gac_weight_param_validation():
    from mfschat.train.stages.async_grpo import gac_weight

    with pytest.raises(ValueError):
        gac_weight(1.0, floor=1.0)
    with pytest.raises(ValueError):
        gac_weight(1.0, floor=-0.1)
    with pytest.raises(ValueError):
        gac_weight(1.0, kappa=-1.0)


def test_segment_divergence_properties():
    torch = pytest.importorskip("torch")
    from mfschat.train.stages.async_grpo import segment_divergence

    cur = torch.tensor([-1.0, -2.0, -0.5])
    assert segment_divergence(cur - cur) == 0.0  # 同分布 -> 0
    # 恒定偏移：std=0，d 只剩 mean|lr|
    assert segment_divergence(torch.full((4,), 0.7)) == pytest.approx(0.7)
    assert segment_divergence(torch.full((4,), -0.7)) == pytest.approx(0.7)
    # 同均值下抖动越大 d 越大
    flat = segment_divergence(torch.tensor([1.0, 1.0, 1.0, 1.0]))
    jit = segment_divergence(torch.tensor([0.0, 2.0, 0.0, 2.0]))
    assert jit > flat == pytest.approx(1.0)
    # 单 token：std=0
    assert segment_divergence(torch.tensor([2.5])) == pytest.approx(2.5)
    # 空段
    assert segment_divergence(torch.zeros(0)) == 0.0


def test_gac_token_weights_segment_gating():
    torch = pytest.importorskip("torch")
    from mfschat.train.stages.async_grpo import gac_token_weights

    # 两段各 2 token：段 0 版本 0（旧），段 1 版本 2（新）；当前版本 2
    cur = torch.tensor([-1.0, -1.0, -1.0, -1.0])
    beh = torch.tensor([-5.0, -5.0, -5.0, -5.0])  # 两段 log-ratio 均为 4
    segs = [_seg([3, 4], [-5.0, -5.0], version=0), _seg([5, 6], [-5.0, -5.0], version=2)]
    w, info = gac_token_weights(cur, beh, segs, 2, min_staleness=2, floor=0.1, kappa=1.0)
    expected = 0.1 + 0.9 * math.exp(-4.0)
    assert w[0] == pytest.approx(expected) and w[1] == pytest.approx(expected)
    assert w[2] == 1.0 and w[3] == 1.0  # 新段不缩放（版本差 0）
    assert info["n_scaled_segments"] == 1
    assert info["mean"] == pytest.approx((2 * expected + 2) / 4)
    # 无版本上下文 -> 全 1
    w2, info2 = gac_token_weights(cur, beh, segs, None, min_staleness=2)
    assert torch.allclose(w2, torch.ones(4)) and info2["mean"] == 1.0
    # 版本差不够（当前 1，段版本 0，差 1 < 2）-> 全 1
    w3, _ = gac_token_weights(cur, beh, segs, 1, min_staleness=2)
    assert torch.allclose(w3, torch.ones(4))
    # 陈旧但完全对齐（log-ratio 0）-> 权重仍 1
    w4, info4 = gac_token_weights(cur, cur.clone(), segs, 2, min_staleness=2)
    assert torch.allclose(w4, torch.ones(4)) and info4["n_scaled_segments"] == 0


# ------------------------------------------------------------ 配置


def test_parse_gac_config_defaults_and_validation():
    from mfschat.train.stages.async_grpo import (
        GAC_DEFAULT_FLOOR,
        GAC_DEFAULT_KAPPA,
        GAC_DEFAULT_MIN_STALENESS,
        parse_gac_config,
    )

    cfg = parse_gac_config(None)
    assert cfg == {
        "enabled": False,
        "min_staleness": GAC_DEFAULT_MIN_STALENESS,
        "floor": GAC_DEFAULT_FLOOR,
        "kappa": GAC_DEFAULT_KAPPA,
    }
    cfg = parse_gac_config({"enabled": True, "floor": 0.2})
    assert cfg["enabled"] is True and cfg["floor"] == 0.2
    with pytest.raises(ValueError):
        parse_gac_config({"floor": 1.5})
    with pytest.raises(ValueError):
        parse_gac_config({"kappa": -0.5})
    with pytest.raises(ValueError):
        parse_gac_config([1, 2])


def test_gac_config_survives_stage_config_parsing():
    """async.gac 嵌套 dict 经 build_stage_config -> section 透传不丢。"""
    from mfschat.train.runner import build_stage_config
    from mfschat.train.stages._common import section
    from mfschat.train.stages.async_grpo import parse_gac_config

    cfg = build_stage_config(
        {
            "stage": "async_grpo",
            "model": {"model_name_or_path": "m"},
            "async": {"backend": "mock", "gac": {"enabled": True, "min_staleness": 3}},
        }
    )
    gac = parse_gac_config(section(cfg, "async").get("gac"))
    assert gac["enabled"] is True and gac["min_staleness"] == 3
    # 不写 gac 段 -> 默认关闭
    cfg2 = build_stage_config({"stage": "async_grpo", "model": {"model_name_or_path": "m"}})
    assert parse_gac_config(section(cfg2, "async").get("gac"))["enabled"] is False


# ------------------------------------------------------------ loss 接入


def _const_model(torch):
    class _ConstModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logit = torch.nn.Parameter(torch.zeros(8))

        def forward(self, input_ids=None, **kw):
            n = input_ids.shape[1]
            logits = self.logit.repeat(n, 1).unsqueeze(0)
            return type("O", (), {"logits": logits})()

    return _ConstModel()


def _loss_and_grad(torch, sample, **kw):
    from mfschat.train.stages.async_grpo import async_grpo_loss

    model = _const_model(torch)
    loss, stats = async_grpo_loss(model, [sample], [1.0], device="cpu", **kw)
    loss.backward()
    return float(loss.detach()), stats, float(model.logit.grad.norm())


def test_loss_gac_disabled_matches_baseline():
    torch = pytest.importorskip("torch")
    # 行为 logp 系统性偏离当前（均匀）分布：log-ratio ~ 3.92
    s = _sample([_seg([3, 4, 5, 6], [-6.0] * 4, version=0)])
    kw = {"is_mode": "none"}
    base = _loss_and_grad(torch, s, **kw)
    off = _loss_and_grad(torch, s, gac={"enabled": False}, current_version=5, **kw)
    none_cv = _loss_and_grad(torch, s, gac={"enabled": True}, current_version=None, **kw)
    assert off[0] == pytest.approx(base[0]) and off[2] == pytest.approx(base[2])
    assert none_cv[0] == pytest.approx(base[0])  # 无版本上下文不生效
    for _, st, _ in (base, off):
        assert "mean_gac_weight" not in st and "n_gac_scaled_samples" not in st


def test_loss_gac_scales_stale_diverged_segment_gradient():
    torch = pytest.importorskip("torch")
    s = _sample([_seg([3, 4, 5, 6], [-6.0] * 4, version=0)])
    kw = {"is_mode": "none"}
    _, _, g_base = _loss_and_grad(torch, s, **kw)
    loss_g, st, g_gac = _loss_and_grad(
        torch, s, gac={"enabled": True}, current_version=2, **kw
    )
    # 离散度 ~ log(8) 与 -6 之差：d = |-log8 - (-6)| = 6 - log 8
    d = 6.0 - math.log(8)
    w_expected = 0.1 + 0.9 * math.exp(-d)
    assert st["mean_gac_weight"] == pytest.approx(w_expected)
    assert st["n_gac_scaled_samples"] == 1
    # is_mode=none 下 PG 梯度被段权重等比缩放
    assert g_gac == pytest.approx(g_base * w_expected, rel=1e-5)
    assert loss_g == pytest.approx(
        float(_loss_and_grad(torch, s, **kw)[0]) * w_expected, rel=1e-5
    )


def test_loss_gac_leaves_fresh_segments_alone():
    torch = pytest.importorskip("torch")
    kw = {"is_mode": "none"}
    # 版本差 0 的段：即使行为 logp 漂移，GAC 不介入（门控未达）
    s = _sample([_seg([3, 4, 5, 6], [-6.0] * 4, version=2)])
    base = _loss_and_grad(torch, s, **kw)
    on = _loss_and_grad(torch, s, gac={"enabled": True}, current_version=2, **kw)
    assert on[0] == pytest.approx(base[0]) and on[2] == pytest.approx(base[2])
    assert on[1]["mean_gac_weight"] == 1.0 and on[1]["n_gac_scaled_samples"] == 0
    # 陈旧但与当前分布逐 token 对齐（beh == 当前 logp = -log 8）：d=0，权重 1
    s2 = _sample([_seg([3, 4, 5, 6], [-math.log(8)] * 4, version=0)])
    on2 = _loss_and_grad(torch, s2, gac={"enabled": True}, current_version=3, **kw)
    base2 = _loss_and_grad(torch, s2, **kw)
    assert on2[0] == pytest.approx(base2[0])
    assert on2[1]["mean_gac_weight"] == pytest.approx(1.0)
