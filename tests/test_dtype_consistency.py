"""Colab v9 真机三例 dtype 不一致的回归测试（全 CPU，构造/注入验证）。

CUDA 上的 dtype 拒绝（SM75 无 bf16 gemm 等）在 CPU 复现不了，这里验
的是三处修法的决策逻辑与 dtype 不变量：

- OPD（bf16 混入）：能力门 _bf16_supported / _resolve_dtype /
  _amp_flags —— SM<8 时 bf16 一律降级/关闭，SM>=8 不动；老师改由
  stage 侧 load_causal_lm 加载，其 dtype 正出自 _resolve_dtype。
- PPO（Half vs Float）：value head 在构造边界与 critic 骨干同 dtype
  （build_value_head），values_from_hidden 出口恒 float32，与 fp32
  target 的 MSE 可算可反传。
- embed_mm（float vs BFloat16）：原生 dtype 不同的两塔（stub 模拟
  ViT fp32 / Qwen bf16）经 build_dual_tower 后全模块单一 dtype、投影
  头同 dtype、两塔 encode 输出同 dtype 且 clip_loss 可算；fp32 的
  pixel_values 输入进 bf16 塔在入口对齐，不相撞。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def test_bf16_capability_gate():
    from mfschat.train.stages._common import _amp_flags, _bf16_supported, _resolve_dtype

    # 能力门：Turing(SM7.5) 不支持，Ampere(SM8.0)+ 支持
    assert _bf16_supported((7, 5)) is False
    assert _bf16_supported((8, 0)) is True
    assert _bf16_supported((9, 0)) is True

    # 加载 dtype 解析：SM7.5 上 bf16 降 fp16，其余不动
    assert _resolve_dtype("bfloat16", _capability=(7, 5)) is torch.float16
    assert _resolve_dtype("bfloat16", _capability=(8, 0)) is torch.bfloat16
    assert _resolve_dtype("float16", _capability=(7, 5)) is torch.float16
    assert _resolve_dtype("float32", _capability=(7, 5)) is torch.float32

    # AMP 标志：门控关时 bf16 AMP 不开；缺省（不门控）保持旧行为
    assert _amp_flags("bfloat16", True, False, "none", _bf16_ok=False) == (False, False)
    assert _amp_flags("bfloat16", True, False, "none", _bf16_ok=True) == (True, False)
    assert _amp_flags("bfloat16", True, False, "none") == (True, False)
    assert _amp_flags("float16", True, False, "none", _bf16_ok=False) == (False, False)


def test_ppo_value_path_dtype_consistent():
    import torch.nn.functional as F

    from mfschat.train.stages.ppo import build_value_head, values_from_hidden

    # critic 骨干 fp16 时，head 同 dtype 构造，不再默认 fp32
    head = build_value_head(8, torch.float16)
    assert head.weight.dtype is torch.float16

    # fp16 hidden 进、float32 value 出（GAE/MSE 的统一口径）
    v = values_from_hidden(torch.randn(5, 8, dtype=torch.float16), head)
    assert v.dtype is torch.float32
    assert v.shape == (5,)

    # 与 fp32 target 的 value MSE 可算可反传（v9 崩溃点即此路径）
    loss = F.mse_loss(v, torch.zeros(5))
    loss.backward()
    assert head.weight.grad is not None

    # fp32 骨干口径同样成立
    head32 = build_value_head(8, torch.float32)
    assert values_from_hidden(torch.randn(3, 8), head32).dtype is torch.float32


class _StubBackbone(torch.nn.Module):
    """按指定 dtype 构造的假骨干：emb 输出即 last_hidden_state。"""

    def __init__(self, hidden: int, dtype):
        super().__init__()
        self.emb = torch.nn.Embedding(32, hidden).to(dtype)
        self.config = SimpleNamespace(hidden_size=hidden)

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None, input_values=None):
        if input_ids is not None:
            h = self.emb(input_ids)
        elif pixel_values is not None:
            b = pixel_values.shape[0]
            h = self.emb.weight[:4].unsqueeze(0).expand(b, 4, -1) * pixel_values.mean()
        else:
            b = input_values.shape[0]
            h = self.emb.weight[:4].unsqueeze(0).expand(b, 4, -1) * input_values.mean()
        return SimpleNamespace(last_hidden_state=h)


def _fake_build_tower(path, modality, trust_remote_code=True, dtype=None):
    # 模拟两塔的 config 原生 dtype：a=fp32（ViT 系）、b=bf16（Qwen 系）；
    # dtype 给定时按加载 dtype 构造（与 from_pretrained 的 dtype= 同义）
    native = {"a": torch.float32, "b": torch.bfloat16}
    hidden = {"a": 8, "b": 12}
    return _StubBackbone(hidden[path], dtype if dtype is not None else native[path])


@pytest.fixture()
def dual_tower(monkeypatch):
    from mfschat.train import mm_embed_model

    monkeypatch.setattr(mm_embed_model, "build_tower", _fake_build_tower)
    return mm_embed_model.build_dual_tower


def _batches():
    img = {"pixel_values": torch.randn(2, 3, 4, 4)}  # collator 恒产 fp32
    txt = {
        "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
        "attention_mask": torch.ones(2, 3, dtype=torch.long),
    }
    return img, txt


def test_dual_tower_unifies_native_dtypes(dual_tower):
    from mfschat.train.mm_embed_model import clip_loss

    model = dual_tower("a", "image", "b", "text")
    # 全模块（两塔 + 投影头）单一 dtype：统一到塔 A 的 fp32
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    assert model.proj_a.weight.dtype is torch.float32  # 真 Linear(8->12)，非 Identity

    img, txt = _batches()
    va, vb = model.encode_a(img), model.encode_b(txt)
    assert va.dtype == vb.dtype == torch.float32
    assert torch.isfinite(clip_loss(va, vb, 0.05))


def test_dual_tower_explicit_bf16_and_input_alignment(dual_tower):
    from mfschat.train.mm_embed_model import clip_loss

    model = dual_tower("a", "image", "b", "text", dtype=torch.bfloat16)
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}

    img, txt = _batches()
    # fp32 pixel_values 进 bf16 塔：入口对齐后不相撞，输出恒 bf16
    va, vb = model.encode_a(img), model.encode_b(txt)
    assert va.dtype == vb.dtype == torch.bfloat16
    assert torch.isfinite(clip_loss(va, vb, 0.05))
