"""ORPO/SimPO 共享数学的 CPU 数值测试（torch 可用，无需 transformers）。"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from mfschat.train.stages._pref import (
    log_odds_from_mean_logp,
    masked_mean_logps,
    pref_collator,
    tokenize_pref_pair,
)


class FakeTok:
    bos_token_id = 1
    eos_token_id = 2

    def __call__(self, text, add_special_tokens=False):
        # 每个字符一个 token（ord 保证确定性）
        return type("E", (), {"input_ids": [ord(c) % 200 + 10 for c in text]})()


def test_tokenize_pref_pair_labels():
    tok = FakeTok()
    out = tokenize_pref_pair(tok, "Q?", "yes", "no", max_length=64)
    assert set(out) == {
        "chosen_input_ids",
        "chosen_attention_mask",
        "chosen_labels",
        "rejected_input_ids",
        "rejected_attention_mask",
        "rejected_labels",
    }
    # prompt 段 labels 为 -100
    prompt_len = 1 + len("Q?")  # bos + prompt
    assert out["chosen_labels"][:prompt_len] == [-100] * prompt_len
    assert out["chosen_labels"][prompt_len] != -100
    # input_ids 以 bos 开头、eos 结尾
    assert out["chosen_input_ids"][0] == 1
    assert out["chosen_input_ids"][-1] == 2


def test_pref_collator_pads():
    tok = FakeTok()
    feats = [
        tokenize_pref_pair(tok, "Q?", "yes", "no"),
        tokenize_pref_pair(tok, "Q?", "a much longer answer here", "no"),
    ]
    b = pref_collator(feats)
    assert b["chosen_input_ids"].shape[0] == 2
    assert b["chosen_input_ids"].shape[1] == b["chosen_labels"].shape[1]
    # 短的那条 labels 尾部应为 -100
    assert (b["chosen_labels"][0, -3:] == -100).all()


def test_masked_mean_logps():
    # B=1, T=3, V=2：构造 logits 使 token 0/2 的 logp 可手算
    logits = torch.tensor([[[2.0, 0.0], [0.0, 0.0], [0.0, 3.0]]])
    labels = torch.tensor([[0, -100, 1]])
    got = masked_mean_logps(logits, labels).item()
    lp0 = math.log(math.exp(2.0) / (math.exp(2.0) + 1.0))
    lp2 = math.log(math.exp(3.0) / (math.exp(3.0) + 1.0))
    assert got == pytest.approx((lp0 + lp2) / 2, rel=1e-5)


def test_log_odds():
    # p=0.5 -> log odds = 0
    assert log_odds_from_mean_logp(torch.tensor([-math.log(2)])).item() == pytest.approx(
        0.0, abs=1e-6
    )
    # p 越大 log odds 越大；p<0.5 时为负
    a = log_odds_from_mean_logp(torch.tensor([-1.0])).item()  # p=0.368
    b = log_odds_from_mean_logp(torch.tensor([-0.1])).item()  # p=0.905
    assert a < 0 < b


def test_orpo_loss_direction():
    import torch.nn.functional as F

    # chosen 平均 logp 更高 -> loss_or 更小
    def orpo_loss(lp_c, lp_r, lam=0.1):
        nll = -lp_c.mean()
        lo = log_odds_from_mean_logp(lp_c) - log_odds_from_mean_logp(lp_r)
        return (nll + lam * -F.logsigmoid(lo).mean()).item()

    good = orpo_loss(torch.tensor([-0.5]), torch.tensor([-2.0]))
    bad = orpo_loss(torch.tensor([-2.0]), torch.tensor([-0.5]))
    assert good < bad


def test_simpo_loss_direction():
    import torch.nn.functional as F

    def simpo_loss(lp_c, lp_r, beta=2.0, gamma=1.0):
        return (-F.logsigmoid(beta * (lp_c - lp_r) - gamma).mean()).item()

    # margin 为正且超过 gamma/beta -> loss 小
    good = simpo_loss(torch.tensor([-0.5]), torch.tensor([-2.0]))
    bad = simpo_loss(torch.tensor([-2.0]), torch.tensor([-0.5]))
    assert good < bad
    assert good < math.log(2)  # margin>gamma 时 loss < ln2
