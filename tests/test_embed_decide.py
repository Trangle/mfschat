"""embed loss / 检索指标 / decide softmax 纯函数测试（torch 在则跑）。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


def test_info_nce_perfect_match_low_loss():
    from mfschat.train.embed_model import info_nce_loss

    q = torch.eye(4)
    p = torch.eye(4)
    loss = info_nce_loss(q, p, temperature=0.05)
    assert loss.item() < 0.1  # 完美对齐时 loss 应接近 0


def test_info_nce_hard_negative_mask():
    from mfschat.train.embed_model import info_nce_loss

    q = torch.eye(2)
    p = torch.eye(2)
    n = torch.eye(2).unsqueeze(1)  # 难负例 = 自身方向（最难）
    loss_masked = info_nce_loss(q, p, n, 0.05, n_mask=torch.zeros(2, 1))
    loss_plain = info_nce_loss(q, p, None, 0.05)
    assert abs(loss_masked.item() - loss_plain.item()) < 1e-5  # mask 后等于无负例
    loss_hard = info_nce_loss(q, p, n, 0.05)
    assert loss_hard.item() > loss_plain.item()  # 真难负例应抬高 loss


def test_matryoshka_dims():
    from mfschat.train.embed_model import matryoshka_info_nce

    q = torch.randn(4, 16)
    p = q.clone()
    loss = matryoshka_info_nce(q, p, dims=[4, 8, 16], temperature=0.1)
    assert loss.item() >= 0


def test_rank_metrics_perfect():
    import numpy as np

    from mfschat.eval.retrieval import rank_metrics

    q = np.eye(3, dtype=np.float32)
    d = np.eye(3, dtype=np.float32)
    m = rank_metrics(q, d, [{0}, {1}, {2}], ks=(1, 2))
    assert m["recall@1"] == 1.0 and m["mrr"] == 1.0 and m["ndcg@1"] == 1.0


def test_decide_softmax():
    from mfschat.serve.decide import softmax

    ps = softmax([1.0, 1.0, 1.0])
    assert all(abs(p - 1 / 3) < 1e-9 for p in ps)
    ps2 = softmax([10.0, 0.0])
    assert ps2[0] > 0.99


def test_clip_loss_symmetric():
    from mfschat.train.mm_embed_model import clip_loss

    a = torch.eye(4)
    b = torch.eye(4)
    loss = clip_loss(a, b, temperature=0.05)
    assert loss.item() < 0.1
    # 对称性
    assert abs(clip_loss(a, b, 0.05).item() - clip_loss(b, a, 0.05).item()) < 1e-6


def test_question_options():
    from mfschat.train.stages.decision import question_options

    opts, t, r = question_options(
        {"name": "x", "type": "choice", "options": [" a", " b"], "answer": " b", "rejected": " a"}
    )
    assert opts == [" a", " b"] and t == 1 and r == 0
    opts, t, _ = question_options({"name": "y", "type": "noul", "answer": True})
    assert t == 0
    opts, t, _ = question_options({"name": "z", "type": "score", "scale": [1, 2, 3], "answer": 2})
    assert opts == [" 1", " 2", " 3"] and t == 1


def test_decision_items():
    from mfschat.data.schema import Sample
    from mfschat.train.stages.decision import decision_items

    s = Sample(
        prompt="ctx",
        meta={
            "questions": [
                {"name": "n", "type": "choice", "options": [" a", " b"], "answer": " a"},
                {"name": "skip", "type": "choice", "options": [" a"]},  # 无 answer 跳过
            ]
        },
    )
    items = decision_items([s])
    assert len(items) == 1 and items[0]["target"] == 0
    assert items[0]["context"] == "ctx\nn: "
