"""reward 层纯 Python 测试：rule / math_verify / combine_scores."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mfschat.data.rewards import (
    REWARD_REGISTRY,
    combine_scores,
    get_reward,
)
from mfschat.data.rewards.math_verify import _extract_boxed, answers_equal


def test_registry_has_all():
    for name in (
        "format_reward",
        "length_reward",
        "keyword_reward",
        "repetition_penalty",
        "math_accuracy",
        "hf_reward_model",
        "remote_rm",
    ):
        assert name in REWARD_REGISTRY, name


def test_format_reward():
    fn = get_reward("format_reward")
    good = "<think>先算一下</think><answer>42</answer>"
    bad = "直接给答案 42"
    broken = "<think>a</think><think>b</think><answer>42</answer>"  # 标签重复
    missing_close = "<think>没闭合<answer>42</answer>"
    out2 = fn(["q"], [missing_close])["format"]
    assert out2[0] == 0.0
    out = fn(["q"] * 3, [good, bad, broken])["format"]
    assert out[0] == 1.0
    assert out[1] == 0.0
    assert out[2] == 0.5


def test_format_reward_wrong_order():
    fn = get_reward("format_reward")
    out = fn(["q"], ["<answer>42</answer><think>后想</think>"])["format"]
    assert out[0] == 0.5


def test_length_reward():
    fn = get_reward("length_reward")
    outs = fn(["q"] * 4, ["x" * 100, "x" * 5, "x" * 2000, ""])["length"]
    assert outs[0] == 1.0
    assert 0.0 < outs[1] < 1.0
    assert 0.0 <= outs[2] < 1.0
    assert outs[3] == 0.0


def test_keyword_reward():
    fn = get_reward("keyword_reward")
    outs = fn(["q"] * 3, ["苹果和香蕉", "只有苹果", "什么都没有"], keywords=["苹果", "香蕉"])[
        "keyword"
    ]
    assert outs[0] == 1.0
    assert outs[1] == 0.5
    assert outs[2] == 0.0


def test_keyword_reward_case_insensitive():
    fn = get_reward("keyword_reward")
    outs = fn(["q"], ["Hello WORLD"], keywords=["hello"])["keyword"]
    assert outs[0] == 1.0


def test_repetition_penalty():
    fn = get_reward("repetition_penalty")
    rep = " ".join(["hello world"] * 20)
    ok = "the quick brown fox jumps over the lazy dog"
    outs = fn(["q", "q"], [rep, ok])["repetition"]
    assert outs[0] < outs[1]
    assert outs[1] == 1.0


def test_extract_boxed():
    assert _extract_boxed(r"答案是 \boxed{42} 没错") == "42"
    assert _extract_boxed(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    # 取最后一个
    assert _extract_boxed(r"\boxed{1} 然后 \boxed{2}") == "2"
    assert _extract_boxed("没有盒子") is None


def test_answers_equal():
    assert answers_equal("42", "42")
    assert answers_equal("42.0", "42")
    assert answers_equal("1/2", "0.5")
    assert answers_equal(r"\frac{1}{2}", "0.5")
    assert answers_equal("50%", "0.5")
    assert not answers_equal("43", "42")
    assert answers_equal("  42 ", "42")


def test_math_accuracy():
    fn = get_reward("math_accuracy")
    outs = fn(
        ["1+1=?", "1+1=?", "1+1=?"],
        [r"\boxed{2}", r"\boxed{3}", "直接写 2"],
        answer="2",
    )["accuracy"]
    assert outs == [1.0, 0.0, 0.0]


def test_math_accuracy_multi_answers():
    fn = get_reward("math_accuracy")
    outs = fn(["q", "q"], [r"\boxed{0.5}", r"\boxed{1/2}"], answer=["1/2", "0.5"])["accuracy"]
    assert outs == [1.0, 1.0]


def test_math_accuracy_no_gold():
    fn = get_reward("math_accuracy")
    outs = fn(["q"], [r"\boxed{2}"])["accuracy"]
    assert outs == [0.0]


def test_combine_scores():
    scores = {"a": [1.0, 0.0], "b": [0.0, 1.0]}
    out = combine_scores(scores, weights={"a": 3.0, "b": 1.0})
    assert out == [0.75, 0.25]


def test_combine_scores_default_equal_weights():
    out = combine_scores({"a": [1.0], "b": [1.0]})
    assert out == [1.0]


def test_unknown_reward_raises():
    try:
        get_reward("not_exist")
    except KeyError:
        pass
    else:
        raise AssertionError("应抛 KeyError")
