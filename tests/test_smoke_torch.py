"""torch 真实冒烟：分块交叉熵数值等价 + tiny 模型一步训练。

需要 torch（CPU 即可）；缺则整文件跳过。
"""

import pytest

torch = pytest.importorskip("torch")
torch.nn.functional  # noqa
import torch.nn.functional as F

from mfschat.train.chunk_ce import chunked_cross_entropy


def test_chunked_ce_matches_full():
    gen = torch.Generator().manual_seed(0)
    T, V, B = 64, 200, 2
    logits_full = torch.randn(B * T, V, generator=gen)
    labels = torch.randint(0, V, (B * T,), generator=gen)
    labels[::7] = -100  # 混入 ignore

    def logits_fn(s, e):
        return logits_full[s:e]

    got = chunked_cross_entropy(logits_fn, labels.view(B, T), chunk_size=16)
    want = F.cross_entropy(logits_full, labels, ignore_index=-100)
    assert torch.isclose(got, want, atol=1e-5), f"{got} vs {want}"


def test_chunked_ce_empty_labels():
    labels = torch.full((4,), -100, dtype=torch.long)
    got = chunked_cross_entropy(lambda s, e: torch.randn(e - s, 10), labels, chunk_size=2)
    assert got.item() == 0.0


def test_one_training_step_tiny_model():
    """tiny transformer：forward -> chunked CE -> backward -> step，全链路通。"""
    gen = torch.Generator().manual_seed(1)
    V, D, T, B = 128, 32, 32, 2
    model = torch.nn.TransformerEncoder(
        torch.nn.TransformerEncoderLayer(d_model=D, nhead=4, dim_feedforward=64, batch_first=True),
        num_layers=2,
    )
    embed = torch.nn.Embedding(V, D)
    head = torch.nn.Linear(D, V, bias=False)
    opt = torch.optim.AdamW(
        list(model.parameters()) + list(embed.parameters()) + list(head.parameters()), lr=1e-3
    )

    input_ids = torch.randint(0, V, (B, T), generator=gen)
    labels = torch.randint(0, V, (B, T), generator=gen)
    labels[:, :8] = -100  # 模拟 prompt 部分被 mask

    before = [p.detach().clone() for p in head.parameters()]
    h = model(embed(input_ids))  # [B, T, D]

    def logits_fn(s, e):
        # 注意：这里为冒烟简化，按展平位置切 h；真实用法按 shift 后的序列切
        return head(h.reshape(-1, D)[s:e])

    loss = chunked_cross_entropy(logits_fn, labels, chunk_size=16)
    assert torch.isfinite(loss).item()
    opt.zero_grad()
    loss.backward()
    opt.step()
    after = [p.detach().clone() for p in head.parameters()]
    assert any(not torch.equal(b, a) for b, a in zip(before, after))
