"""PPO 熵奖励单测：token_entropies / entropy_bonus（纯 torch CPU，无需 trl）。"""

import math

import pytest

torch = pytest.importorskip("torch")

from mfschat.train.stages.ppo import entropy_bonus, token_entropies


def test_entropy_uniform_is_ln_v():
    # 均匀分布（logits 全 0）：每个位置的熵恰为 ln(V)
    for v in (8, 257):
        ent = token_entropies(torch.zeros(3, 5, v))
        assert ent.shape == (3, 5)
        assert torch.allclose(ent, torch.full_like(ent, math.log(v)), atol=1e-5)


def test_entropy_one_hot_is_zero():
    # 近 one-hot（目标 logit 领先 40）：熵 ≈ 0
    logits = torch.zeros(4, 16)
    logits[:, 3] = 40.0
    ent = token_entropies(logits)
    assert ent.shape == (4,)
    assert float(ent.max()) < 1e-5


def test_entropy_within_bounds_random():
    # 任意分布：0 <= H <= ln(V)
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(64, 50, generator=g) * 3.0
    ent = token_entropies(logits)
    assert float(ent.min()) >= -1e-6
    assert float(ent.max()) <= math.log(50) + 1e-5


def test_entropy_large_margin_not_rounded_away():
    # 大 margin 下次优项仍贡献熵（标准 softmax 在 fp32 会更早舍入）：
    # 两项分布 [0, -20] 的熵 = -(p·log p + q·log q)，q = e^-20
    logits = torch.tensor([[0.0, -20.0]])
    ent = token_entropies(logits)
    q = math.exp(-20.0)
    p_big, p_small = 1.0 / (1.0 + q), q / (1.0 + q)
    expected = -(p_big * math.log(p_big) + p_small * math.log(p_small))
    assert float(ent[0]) == pytest.approx(expected, rel=1e-4)


def test_entropy_bonus_coef_zero_is_zero():
    # coef=0：奖励项恒为 0，加到任意 loss 上不改变其值（路径不变）
    ent = token_entropies(torch.randn(4, 10))
    bonus = entropy_bonus(ent, 0.0)
    assert float(bonus) == 0.0
    ploss = torch.tensor(1.25)
    assert float(ploss + bonus) == float(ploss)


def test_entropy_bonus_value_and_sign():
    # coef>0：bonus = -coef · mean(H)，均匀分布时为 -coef · ln(V)
    ent = token_entropies(torch.zeros(2, 32))
    bonus = entropy_bonus(ent, 0.1)
    assert float(bonus) == pytest.approx(-0.1 * math.log(32), rel=1e-5)


def test_entropy_bonus_backprop_flows():
    # 熵项可回传：对偏离均匀的 logits 求梯度应非零（熵奖励能推动分布）
    logits = torch.tensor([[2.0, 0.0, 0.0, 0.0]], requires_grad=True)
    loss = entropy_bonus(token_entropies(logits), 0.5)
    loss.backward()
    assert logits.grad is not None and float(logits.grad.abs().sum()) > 0.0
