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
