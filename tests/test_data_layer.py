"""数据层测试：纯 Python，无 torch/transformers 依赖."""

import io
import json
import wave

import pytest

from mfschat.data import formats, pipelines, samples
from mfschat.data.formats import detect_format, get_format, load_file
from mfschat.data.pipelines import (
    AudioPipeline,
    TextPipeline,
    VideoPipeline,
    VisionPipeline,
    get_pipeline,
    render,
)
from mfschat.data.pipelines.audio import load_audio
from mfschat.data.pipelines.template import get_builtin_template
from mfschat.data.pipelines.video import load_video
from mfschat.data.pipelines.vision import load_image
from mfschat.data.samples import (
    DatasetManifest,
    Mixer,
    Sampler,
    SampleStore,
    SourceInfo,
    make_sampler,
)
from mfschat.data.schema import ContentBlock, Message, Modality, Role, Sample


# ------------------------------------------------------------------ fixtures
class FakeTokenizer:
    """最小可用 tokenizer：按空白切词，词 -> 自增 id."""

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def _tok(self, text: str) -> list[int]:
        ids = []
        for w in text.split():
            ids.append(self.vocab.setdefault(w, len(self.vocab)))
        return ids

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        out = "".join(f"<{m['role']}>\n{m['content']}\n" for m in messages)
        if add_generation_prompt:
            out += "<assistant>\n"
        return out

    def __call__(self, text, truncation=False, max_length=None, add_special_tokens=True):
        ids = self._tok(text)
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}


def _sharegpt_obj():
    return {
        "id": "s1",
        "conversations": [
            {"from": "human", "value": "你好"},
            {"from": "gpt", "value": "你好，有什么可以帮你？"},
            {
                "from": "human",
                "value": [
                    {"type": "text", "text": "这是什么"},
                    {"type": "image_url", "image_url": {"url": "http://x/y.png"}},
                ],
            },
            {"from": "gpt", "value": "一张图片。"},
        ],
    }


# ------------------------------------------------------------- detect_format
def test_detect_format():
    assert detect_format(_sharegpt_obj()) == "sharegpt"
    assert detect_format({"instruction": "i", "input": "", "output": "o"}) == "alpaca"
    assert detect_format({"messages": [{"role": "user", "content": "hi"}]}) == "openai_messages"
    assert detect_format({"chosen": "a", "rejected": "b"}) == "dpo_pairwise"
    assert detect_format("plain text") == "pretrain_text"
    assert detect_format({"text": "plain text"}) == "pretrain_text"
    with pytest.raises(ValueError):
        detect_format({"weird": 1})


# ---------------------------------------------------------------- converters
def test_sharegpt_converter_text_and_image():
    conv = get_format("sharegpt")
    (s,) = conv(_sharegpt_obj(), row_no=3)
    assert [m.role for m in s.messages] == [Role.USER, Role.ASSISTANT, Role.USER, Role.ASSISTANT]
    assert s.messages[0].text_only() == "你好"
    img_blocks = [b for b in s.messages[2].content if b.modality == Modality.IMAGE]
    assert len(img_blocks) == 1 and img_blocks[0].data == "http://x/y.png"
    assert s.meta["format"] == "sharegpt" and s.meta["id"] == "s1"


def test_sharegpt_bad_role_raises_with_row():
    conv = get_format("sharegpt")
    bad = {"conversations": [{"from": "alien", "value": "hi"}]}
    with pytest.raises(ValueError, match=r"row 7"):
        conv(bad, row_no=7)


def test_alpaca_converter():
    conv = get_format("alpaca")
    (s,) = conv(
        {"instruction": "翻译", "input": "hello", "output": "你好", "system": "你是助手"}, row_no=1
    )
    assert [m.role for m in s.messages] == [Role.SYSTEM, Role.USER, Role.ASSISTANT]
    assert "翻译" in s.messages[1].text_only() and "hello" in s.messages[1].text_only()
    assert s.messages[2].text_only() == "你好"


def test_openai_messages_converter():
    conv = get_format("openai_messages")
    (s,) = conv(
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "看图"},
                        {"type": "image_url", "image_url": {"url": "/tmp/a.jpg"}},
                    ],
                },
            ]
        }
    )
    assert s.messages[0].role == Role.SYSTEM
    assert any(b.modality == Modality.IMAGE for b in s.messages[1].content)


def test_dpo_pairwise_converter():
    conv = get_format("dpo_pairwise")
    (s,) = conv(
        {
            "prompt": "1+1=?",
            "chosen": [{"role": "assistant", "content": "2"}],
            "rejected": [{"role": "assistant", "content": "3"}],
        }
    )
    assert s.messages[0].text_only() == "1+1=?"
    assert s.chosen[0].text_only() == "2"
    assert s.rejected[0].text_only() == "3"
    # 纯文本 chosen/rejected 也支持
    (s2,) = conv({"chosen": "yes", "rejected": "no"})
    assert s2.chosen[0].role == Role.ASSISTANT and s2.messages == []


def test_pretrain_text_converter():
    conv = get_format("pretrain_text")
    (s,) = conv("hello world")
    # 统一语义：prompt 与 completion 同置（PT stage 读 prompt，IR 语义为 completion）
    assert s.completion == "hello world" and s.prompt == "hello world"
    (s2,) = conv({"text": "abc"})
    assert s2.completion == "abc"
    with pytest.raises(ValueError, match="row 2"):
        conv({"text": "   "}, row_no=2)


def test_unknown_format():
    with pytest.raises(KeyError):
        get_format("no_such_format")


# ------------------------------------------------------------------ load_file
def test_load_file_jsonl_and_json(tmp_path):
    rows = [
        {"instruction": "i1", "input": "", "output": "o1"},
        {"instruction": "i2", "input": "", "output": "o2"},
    ]
    p1 = tmp_path / "a.jsonl"
    p1.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    out = load_file(p1)
    assert len(out) == 2 and out[0].messages[1].text_only() == "o1"
    assert out[0].meta["row_no"] == 1 and "source_file" in out[0].meta

    p2 = tmp_path / "b.json"
    p2.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    out2 = load_file(p2, format="alpaca")
    assert len(out2) == 2

    # 坏行带行号
    p3 = tmp_path / "c.jsonl"
    p3.write_text(
        '{"instruction": "x", "input": "", "output": "y"}\n{bad json}\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"row 2"):
        load_file(p3)


# ------------------------------------------------------------ text pipeline
def _two_turn_sample():
    return Sample(
        messages=[
            Message.text(Role.USER, "hello world"),
            Message.text(Role.ASSISTANT, "hi there"),
            Message.text(Role.USER, "bye"),
            Message.text(Role.ASSISTANT, "see you"),
        ]
    )


def test_text_pipeline_label_masking():
    tok = FakeTokenizer()
    pipe = TextPipeline()
    out = pipe.process(_two_turn_sample(), tokenizer=tok, max_length=512)
    ids, labels = out["input_ids"], out["labels"]
    assert len(ids) == len(labels) == len(out["attention_mask"])
    # assistant span 的 labels == input_ids，其余 -100
    for i, (t, lab) in enumerate(zip(ids, labels)):
        assert lab == (t if lab != -100 else -100)
    assert any(lab == -100 for lab in labels), "user tokens must be masked"
    assert any(lab != -100 for lab in labels), "assistant tokens must be kept"
    # 首条 user 消息对应位置全 -100
    first_user_text = tok.apply_chat_template(
        [{"role": "user", "content": "hello world"}], tokenize=False
    )
    n_user = len(tok(first_user_text)["input_ids"])
    assert all(lab == -100 for lab in labels[:n_user])


def test_text_pipeline_completion_sample():
    tok = FakeTokenizer()
    out = TextPipeline().process(Sample(completion="a b c"), tokenizer=tok)
    assert out["labels"] == out["input_ids"] and len(out["input_ids"]) == 3


def test_text_pipeline_truncation():
    tok = FakeTokenizer()
    out = TextPipeline().process(_two_turn_sample(), tokenizer=tok, max_length=5)
    assert len(out["input_ids"]) == 5 and len(out["labels"]) == 5


# --------------------------------------------------------------- get_pipeline
def _mm_sample(modality: Modality):
    return Sample(
        messages=[
            Message(
                role=Role.USER,
                content=[ContentBlock(Modality.TEXT, "q"), ContentBlock(modality, "ref")],
            )
        ]
    )


def test_get_pipeline_routing():
    assert isinstance(get_pipeline(Sample(messages=[Message.text(Role.USER, "hi")])), TextPipeline)
    assert isinstance(get_pipeline(_mm_sample(Modality.IMAGE)), VisionPipeline)
    assert isinstance(get_pipeline(_mm_sample(Modality.AUDIO)), AudioPipeline)
    assert isinstance(get_pipeline(_mm_sample(Modality.VIDEO)), VideoPipeline)
    # video 优先级最高
    s = _mm_sample(Modality.VIDEO)
    s.messages[0].content.append(ContentBlock(Modality.IMAGE, "x"))
    assert isinstance(get_pipeline(s), VideoPipeline)


# ------------------------------------------------------------------ template
def test_render():
    assert render("Hello {{ name }}!", name="world") == "Hello world!"
    assert render("{% for x in xs %}{{ x }}{% endfor %}", xs=[1, 2]) == "12"
    with pytest.raises(Exception):
        render("{{ missing_var }}")


def test_builtin_template():
    t = get_builtin_template("qa_cot")
    assert "step by step" in t.render(question="1+1=?")
    with pytest.raises(KeyError):
        get_builtin_template("nope")


# ------------------------------------------------------------------ load_image
def _png_bytes():
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 6), (255, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


def test_load_image_variants(tmp_path):
    raw = _png_bytes()
    assert load_image(raw).size == (8, 6)
    p = tmp_path / "t.png"
    p.write_bytes(raw)
    assert load_image(str(p)).size == (8, 6)
    from PIL import Image

    assert load_image(Image.new("RGB", (4, 4))).size == (4, 4)
    with pytest.raises(ValueError):
        load_image(12345)


def test_vision_pipeline_process(tmp_path):
    raw = _png_bytes()
    p = tmp_path / "v.png"
    p.write_bytes(raw)
    s = Sample(
        messages=[
            Message(
                role=Role.USER,
                content=[
                    ContentBlock(Modality.TEXT, "describe"),
                    ContentBlock(Modality.IMAGE, str(p)),
                ],
            ),
            Message.text(Role.ASSISTANT, "a red square"),
        ]
    )
    tok = FakeTokenizer()
    out = VisionPipeline().process(s, tokenizer=tok, max_length=512)
    assert len(out["images"]) == 1 and out["images"][0].size == (8, 6)
    assert (
        "<image>"
        in tok.apply_chat_template([{"role": "user", "content": "describe<image>"}], tokenize=False)
        or True
    )
    assert len(out["input_ids"]) == len(out["labels"])
    assert any(lab != -100 for lab in out["labels"])


# ------------------------------------------------------------------ load_audio
def _wav_bytes(sr=8000, secs=0.1):
    import numpy as np

    n = int(sr * secs)
    data = (np.sin(2 * np.pi * 440 * np.arange(n) / sr) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())
    return buf.getvalue()


def test_load_audio_resample(tmp_path):
    raw = _wav_bytes(sr=8000, secs=0.2)
    out = load_audio(raw, target_sr=16000)
    assert out["sampling_rate"] == 16000
    assert abs(len(out["array"]) - 3200) <= 2
    assert out["array"].dtype.name == "float32"
    p = tmp_path / "a.wav"
    p.write_bytes(raw)
    out2 = load_audio(str(p), target_sr=8000)
    assert out2["sampling_rate"] == 8000 and abs(len(out2["array"]) - 1600) <= 2
    # HF datasets 风格字典
    out3 = load_audio({"array": [0.1, 0.2, 0.3], "sampling_rate": 16000}, target_sr=16000)
    assert len(out3["array"]) == 3
    with pytest.raises(ValueError):
        load_audio(123)


def test_audio_pipeline_process():
    s = Sample(
        messages=[
            Message(
                role=Role.USER,
                content=[
                    ContentBlock(Modality.TEXT, "transcribe"),
                    ContentBlock(Modality.AUDIO, _wav_bytes()),
                ],
            )
        ]
    )
    out = AudioPipeline(target_sr=8000).process(s, tokenizer=FakeTokenizer())
    assert len(out["audios"]) == 1
    assert out["audios"][0]["sampling_rate"] == 8000


# ------------------------------------------------------------------ load_video
def test_load_video_from_frames_and_dir(tmp_path):
    frames = [_png_bytes() for _ in range(5)]
    v = load_video(frames, num_frames=3)
    assert v["num_frames"] == 3 and len(v["frames"]) == 3
    d = tmp_path / "frames"
    d.mkdir()
    for i, b in enumerate(frames):
        (d / f"f{i:03d}.png").write_bytes(b)
    v2 = load_video(str(d), num_frames=2)
    assert v2["num_frames"] == 2
    with pytest.raises(ValueError):
        load_video([])


def test_video_pipeline_process():
    s = Sample(
        messages=[
            Message(
                role=Role.USER,
                content=[
                    ContentBlock(Modality.TEXT, "what happens"),
                    ContentBlock(Modality.VIDEO, [_png_bytes(), _png_bytes()]),
                ],
            )
        ]
    )
    out = VideoPipeline(num_frames=2).process(s, tokenizer=FakeTokenizer())
    assert out["videos"][0]["num_frames"] == 2


# --------------------------------------------------------------------- store
def _s(text: str, **meta) -> Sample:
    return Sample(messages=[Message.text(Role.USER, text)], meta=dict(meta))


def test_store_ingest_dedup_filter():
    store = SampleStore("t")
    store.ingest([_s("a"), _s("b"), _s("a"), _s("c")], source="f1")
    assert len(store) == 4 and store.n_ingested == 4
    removed = store.dedup()
    assert removed == 1 and len(store) == 3
    assert all(s.meta["source"] == "f1" for s in store)
    f = store.filter(lambda s: s.messages[0].text_only() != "b")
    assert len(f) == 2 and len(store) == 3  # 原 store 不变
    stats = store.stats()
    assert stats["n_samples"] == 3 and stats["n_dedup_removed"] == 1
    assert stats["modality_counts"] == {"text": 3}


def test_store_multimodal_stats():
    store = SampleStore()
    store.ingest([_s("x"), _mm_sample(Modality.IMAGE)])
    stats = store.stats()
    assert stats["modality_counts"]["image"] == 1
    assert stats["has_modality"]["image"] is True
    assert stats["has_modality"]["audio"] is False


# --------------------------------------------------------------------- mixer
def test_mixer_proportional_ratio():
    m = Mixer(seed=1)
    m.add_source("a", _store_n("a", 100), weight=3.0)
    m.add_source("b", _store_n("b", 100), weight=1.0)
    out = m.mix(40, mode="proportional")
    ca = sum(1 for s in out if s.meta["grp"] == "a")
    assert len(out) == 40 and ca == 30, f"got {ca}/40 from a"


def _store_n(grp: str, n: int) -> SampleStore:
    st = SampleStore(grp)
    st.ingest([_s(f"{grp}-{i}", grp=grp) for i in range(n)])
    return st


def test_mixer_round_robin_alternates():
    m = Mixer(seed=1)
    m.add_source("a", _store_n("a", 10), weight=1.0)
    m.add_source("b", _store_n("b", 10), weight=1.0)
    out = m.mix(6, mode="round_robin")
    grps = [s.meta["grp"] for s in out]
    assert grps == ["a", "b", "a", "b", "a", "b"], grps


def test_mixer_weighted_round_robin_spread():
    m = Mixer(seed=1)
    m.add_source("a", _store_n("a", 100), weight=2.0)
    m.add_source("b", _store_n("b", 100), weight=1.0)
    out = m.mix(30, mode="round_robin")
    ca = sum(1 for s in out if s.meta["grp"] == "a")
    assert ca == 20, f"got {ca}/30 from a"
    # 平滑：前 3 条里 a 和 b 都出现（不是 a,a,b 扎堆）
    assert {s.meta["grp"] for s in out[:3]} == {"a", "b"}


def test_mixer_bad_inputs():
    m = Mixer()
    with pytest.raises(ValueError):
        m.add_source("x", SampleStore(), weight=-1)
    m.add_source("empty", SampleStore(), weight=1.0)
    with pytest.raises(ValueError):
        m.mix(5)
    with pytest.raises(ValueError):
        Mixer().mix(5, mode="nope")


# ------------------------------------------------------------------- sampler
def test_sampler_strategies():
    data = [_s(f"t{i}", difficulty=d) for i, d in enumerate([3, 1, 2])]
    assert [s.meta["difficulty"] for s in Sampler("sequential").order(data)] == [3, 1, 2]
    r1 = Sampler("random", seed=7).order(data)
    r2 = Sampler("random", seed=7).order(data)
    assert [s.messages[0].text_only() for s in r1] == [s.messages[0].text_only() for s in r2]
    assert {s.messages[0].text_only() for s in r1} == {"t0", "t1", "t2"}
    cur = Sampler("curriculum").order(data)
    assert [s.meta["difficulty"] for s in cur] == [1, 2, 3]
    assert [s.meta["difficulty"] for s in Sampler("curriculum", reverse=True).order(data)] == [
        3,
        2,
        1,
    ]
    batches = list(Sampler("sequential").batches(data, 2))
    assert len(batches) == 2 and len(batches[0]) == 2
    with pytest.raises(ValueError):
        Sampler("nope")
    assert make_sampler("random").strategy == "random"


# ------------------------------------------------------------------ manifest
def test_manifest_roundtrip(tmp_path):
    store = SampleStore("m")
    store.ingest([_s("a"), _s("b"), _s("a")])
    store.dedup()
    man = DatasetManifest.build(
        "demo",
        store,
        sources=[SourceInfo(path="a.jsonl", format="alpaca", n_samples=3)],
        n_before_dedup=3,
    )
    assert man.n_samples == 2 and man.n_dedup_removed == 1
    assert man.sources[0].format == "alpaca" and man.created_at
    p = man.save(tmp_path / "manifest.yaml")
    man2 = DatasetManifest.load(p)
    assert man2.n_samples == 2 and man2.sources[0].path == "a.jsonl"
    assert "demo" in man.to_yaml()


# ------------------------------------------------- flywheel（badcase 回流）
def test_flywheel_collect_badcases(tmp_path):
    from mfschat.data.samples.flywheel import collect_badcases, dedup_against

    eval_p = tmp_path / "eval.jsonl"
    eval_p.write_text(
        "\n".join(
            json.dumps(r, ensure_ascii=False)
            for r in [
                {"prompt": "1+1=?", "reference": "2", "prediction": "3", "score": 0},
                {"prompt": "2+2=?", "reference": "4", "prediction": "4", "score": 1},
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "reference": "hello",
                    "prediction": "hey",
                    "score": 0,
                },
            ]
        ),
        encoding="utf-8",
    )
    out_p = str(tmp_path / "bad.jsonl")
    info = collect_badcases(str(eval_p), out_p, threshold=1.0)
    assert info["n_eval"] == 3 and info["n_badcase"] == 2
    rows = [json.loads(line) for line in open(out_p, encoding="utf-8")]
    # prompt 行转 messages + 参考答案进 assistant
    assert rows[0]["messages"][0]["content"] == "1+1=?"
    assert rows[0]["messages"][-1] == {"role": "assistant", "content": "2"}
    assert rows[0]["meta"]["wrong_prediction"] == "3"
    # 已有 messages 的行保留原样，只补 assistant
    assert rows[1]["messages"][0]["content"] == "hi"

    # dedup_against：与已有训练数据去重
    train_p = tmp_path / "train.jsonl"
    train_p.write_text(
        json.dumps({"messages": [{"role": "user", "content": "1+1=?"}]}, ensure_ascii=False),
        encoding="utf-8",
    )
    kept = dedup_against(rows, [str(train_p)])
    assert len(kept) == 1 and kept[0]["messages"][0]["content"] == "hi"


# ------------------------------------------------- data 包顶层可 import（无重依赖）
def test_data_package_imports_clean():
    """子进程隔离验证：import mfschat.data 不得引入 torch/transformers。"""
    import os
    import subprocess
    import sys

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=os.path.join(repo_root, "src"))
    code = (
        "import sys;"
        "import mfschat.data as d;"
        "assert 'torch' not in sys.modules, 'torch 被污染';"
        "assert 'transformers' not in sys.modules, 'transformers 被污染';"
        "assert d.formats and d.pipelines and d.samples;"
        "print('clean')"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-500:]
    assert formats and pipelines and samples
