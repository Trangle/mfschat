"""collator 可 pickle 回归（Python 3.14 forkserver）.

Python 3.14 起 Linux 的 multiprocessing 默认启动方式改为 forkserver，
DataLoader worker 要求 data_collator 可 pickle；工厂闭包/嵌套函数在
3.12（fork）下没事、在 3.14 下让所有 Trainer 系 e2e 炸
PicklingError。本测试把每个 stage 的 collator 工厂产物逐个 pickle
往返并实调一遍，钉死这条线。
"""

from __future__ import annotations

import pickle

from mfschat.train.stages._common import causal_lm_collator
from mfschat.train.stages._pref import pref_collator
from mfschat.train.stages.critic import _value_collator
from mfschat.train.stages.decision import _DecisionCollator
from mfschat.train.stages.embed import _EmbedCollator
from mfschat.train.stages.embed_mm import _EmbedMmCollator
from mfschat.train.stages.sft import _mm_collator


class _StubTokenizer:
    pad_token_id = 0
    eos_token_id = 0


def _roundtrip(obj):
    return pickle.loads(pickle.dumps(obj))


def test_causal_lm_collator_picklable_and_works():
    c = _roundtrip(causal_lm_collator(_StubTokenizer()))
    batch = c([{"input_ids": [1, 2, 3], "labels": [1, 2, -100]},
               {"input_ids": [4], "labels": [4]}])
    assert batch["input_ids"].tolist() == [[1, 2, 3], [4, 0, 0]]
    assert batch["labels"].tolist() == [[1, 2, -100], [4, -100, -100]]


def test_pref_collator_picklable():
    _roundtrip(pref_collator)  # 顶层函数，本就可 pickle，锁住不回退


def test_value_collator_picklable_and_works():
    c = _roundtrip(_value_collator(0))
    batch = c([{"input_ids": [1, 2], "attention_mask": [1, 1], "return": 0.5},
               {"input_ids": [3], "attention_mask": [1], "return": 1.5}])
    assert batch["input_ids"].tolist() == [[1, 2], [3, 0]]
    assert batch["returns"].tolist() == [0.5, 1.5]


def test_mm_collator_picklable_and_works():
    c = _roundtrip(_mm_collator(_StubTokenizer()))
    batch = c([{"input_ids": [1, 2], "labels": [1, 2], "attention_mask": [1, 1]},
               {"input_ids": [3], "labels": [3], "attention_mask": [1]}])
    assert batch["input_ids"].tolist() == [[1, 2], [3, 0]]
    assert batch["labels"].tolist() == [[1, 2], [3, -100]]


def test_embed_collator_picklable_and_works():
    c = _roundtrip(_EmbedCollator(0))
    item = {"input_ids": [1, 2], "attention_mask": [1, 1]}
    out = c([{"q": item, "p": item, "n": []}])
    assert out["q_input_ids"].tolist() == [[1, 2]]


def test_embed_mm_collator_picklable_and_works():
    c = _roundtrip(_EmbedMmCollator("text", "text"))
    item = {"input_ids": [1, 2]}
    out = c([{"a": item, "b": item}])
    assert out["a"]["input_ids"].tolist() == [[1, 2]]


def test_decision_collator_picklable_and_works():
    c = _roundtrip(_DecisionCollator(0))
    out = c([{"seqs": [{"input_ids": [1, 2], "opt_len": 1}], "target": 0, "rejected": -1}])
    assert out["input_ids"].tolist() == [[1, 2]]
    assert out["groups"] == [(0, 1, 0, -1)]


def test_list_dataset_picklable():
    """各 stage 共用的 ListDataset：本地 Dataset 子类同理不可 pickle，
    已统一收口到 _common 的顶层类。"""
    from mfschat.train.stages._common import ListDataset

    ds = _roundtrip(ListDataset([{"a": 1}, {"a": 2}]))
    assert len(ds) == 2 and ds[1] == {"a": 2}
