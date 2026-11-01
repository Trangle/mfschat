"""VLM 加载路径接入 train_precision 配方的测试（全 CPU，mock 加载类）。

背景：全参 + float16 + 纯 Trainer 时，纯 fp16 无 loss scaling 的 AdamW
会发散出全 NaN 权重（2026-10-29 Colab 实测）；文本侧 load_causal_lm 已
按 train_precision() 提升为 fp32 主权重 + AMP fp16，load_vlm 此前没有，
VLM 全参 fp16 会重蹈覆辙。这里断言：

- load_vlm 传 cfg/train_cfg 后，所选加载 dtype 与 train_precision 判定
  及 load_causal_lm 的选择逐场景一致；
- 旧调用（不传 cfg）行为不变（按 model_cfg.dtype 原样加载）；
- 提升不修改调用方传入的 model_cfg dict。

不实际加载模型：把 transformers Auto 类的 from_pretrained 换成记录
kwargs 的假实现；_resolve_dtype 在 CPU 上会把半精度降级 fp32、掩盖配方
差异，故置换为恒等映射，直接观测 loader 选定的 dtype 字符串。
"""

from __future__ import annotations

import pytest


@pytest.fixture()
def recorded(monkeypatch):
    """把 transformers Auto 类的 from_pretrained 换成记录 kwargs 的假实现。

    不 patch 模块属性：transformers 5.x 懒模块会按需回填真实类，模块属性
    补丁可能被覆盖；真实类对象是单例，直接 patch 其类方法最稳。
    """
    transformers = pytest.importorskip("transformers")
    from mfschat.train.stages import _common

    calls: list[dict] = []

    def _fake_from_pretrained(cls, model_id, **kwargs):
        calls.append({"model_id": model_id, **kwargs})
        return object()

    for name in (
        "AutoModelForImageTextToText",
        "AutoModelForVision2Seq",
        "AutoModelForCausalLM",
    ):
        cls = getattr(transformers, name, None)
        if cls is not None:
            monkeypatch.setattr(cls, "from_pretrained", classmethod(_fake_from_pretrained))
    # _resolve_dtype 在 CPU 上会把半精度降级 fp32，掩盖配方差异；置换为
    # 恒等映射，直接观测 loader 选定的 dtype 字符串。
    monkeypatch.setattr(_common, "_resolve_dtype", lambda s: s)
    return calls


def _stage_cfg(dtype="float16", backend="none", lora=None):
    from mfschat.train.runner import build_stage_config

    raw = {
        "stage": "sft",
        "model": {"model_name_or_path": "fake-vlm", "dtype": dtype},
        "data": {"data_files": ["a.jsonl"]},
        "train": {},
        "parallel": {"backend": backend},
    }
    if lora is not None:
        raw["lora"] = lora
    return build_stage_config(raw)


def test_vlm_full_fp16_promotes_to_fp32_master(recorded):
    from mfschat.train.stages._common import load_vlm

    model_cfg = {"dtype": "float16"}
    load_vlm("fake-vlm", model_cfg, cfg=_stage_cfg(), train_cfg={})
    assert recorded[-1]["torch_dtype"] == "float32"
    assert model_cfg == {"dtype": "float16"}  # 提升走复制，不改调用方 dict


def test_vlm_legacy_call_without_cfg_unchanged(recorded):
    from mfschat.train.stages._common import load_vlm

    load_vlm("fake-vlm", {"dtype": "float16"})
    assert recorded[-1]["torch_dtype"] == "float16"


def test_vlm_lora_fp16_not_promoted(recorded):
    from mfschat.train.stages._common import load_vlm

    cfg = _stage_cfg(lora={"finetuning_type": "lora"})
    load_vlm("fake-vlm", {"dtype": "float16"}, cfg=cfg, train_cfg={})
    assert recorded[-1]["torch_dtype"] == "float16"


@pytest.mark.parametrize(
    ("dtype", "backend", "lora"),
    [
        ("float16", "none", None),  # 全参纯 Trainer -> 提升 fp32
        ("float16", "none", {"finetuning_type": "lora"}),  # LoRA 不提升
        ("float16", "deepspeed", None),  # DS 自管精度
        ("float16", "fsdp2", None),  # FSDP2 自管精度
        ("bfloat16", "none", None),
        ("float32", "none", None),
    ],
)
def test_vlm_matches_causal_lm_and_train_precision(recorded, dtype, backend, lora):
    from mfschat.train.stages._common import load_causal_lm, load_vlm, train_precision

    cfg = _stage_cfg(dtype=dtype, backend=backend, lora=lora)
    expected = train_precision(cfg, {})[0]

    load_vlm("fake-vlm", {"dtype": dtype}, cfg=cfg, train_cfg={})
    assert recorded[-1]["torch_dtype"] == expected

    recorded.clear()
    load_causal_lm("fake-lm", {"dtype": dtype}, None, cfg=cfg, train_cfg={})
    assert recorded[-1]["torch_dtype"] == expected
