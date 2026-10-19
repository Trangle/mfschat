"""DAPO 在线组过滤的纯逻辑测试（不依赖 trl，用 FakeBase 注入）。"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mfschat.train.stages.grpo import _build_online_filter_trainer


class _FakeBase:
    def _generate_and_score_completions(self, inputs):  # 仅用于 hasattr 探测
        raise NotImplementedError


def _make_trainer(g: int):
    cls = _build_online_filter_trainer(_FakeBase, g)
    assert cls is not None
    return cls.__new__(cls)


def _out(advantages, n_completion_tokens: int = 1):
    n = len(advantages)
    return {
        "advantages": torch.tensor(advantages, dtype=torch.float32),
        "prompt_ids": torch.arange(n).unsqueeze(1),
        "completion_ids": torch.arange(n).unsqueeze(1),
        "completion_mask": torch.ones(n, n_completion_tokens),
        "prompts": [f"p{i // 4}" for i in range(n)],
        "num_items_in_batch": torch.tensor(float(n)),
    }


def test_drops_zero_advantage_groups():
    t = _make_trainer(4)
    res = t._filter_zero_advantage_groups(_out([0.0] * 4 + [0.5, -0.5, 0.25, -0.25] + [0.0] * 4), 4)
    assert res["advantages"].tolist() == [0.5, -0.5, 0.25, -0.25]
    assert res["completion_ids"].shape[0] == 4
    assert res["prompts"] == ["p1"] * 4
    assert float(res["num_items_in_batch"]) == 4.0


def test_no_filter_when_all_varied():
    t = _make_trainer(4)
    out = _out([0.5, -0.5, 0.25, -0.25] * 2)
    res = t._filter_zero_advantage_groups(out, 4)
    assert res is out  # 无需过滤时原样返回


def test_keeps_first_group_when_all_zero():
    t = _make_trainer(4)
    res = t._filter_zero_advantage_groups(_out([0.0] * 8), 4)
    assert res["advantages"].shape[0] == 4
    assert float(res["num_items_in_batch"]) == 4.0


def test_no_base_method_returns_none():
    class NoMethod:
        pass

    assert _build_online_filter_trainer(NoMethod, 4) is None
