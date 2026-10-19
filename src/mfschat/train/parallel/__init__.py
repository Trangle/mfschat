"""并行策略：deepspeed(ZeRO) / fsdp2 / ulysses(序列并行) / megatron(4D-5D)。

本包顶层只做名字导出；各后端依赖（deepspeed/megatron/torch）
一律在函数内懒导入。
"""

from __future__ import annotations

from .deepspeed import build_ds_config
from .fsdp2 import build_fsdp_config
from .megatron import hf_to_megatron, megatron_extra_args, megatron_to_hf
from .ulysses import (
    DS_SEQUENCE_PARALLEL_KEY,
    enable_deepspeed_ulysses,
    register_ulysses_attention,
)

__all__ = [
    "DS_SEQUENCE_PARALLEL_KEY",
    "build_ds_config",
    "build_fsdp_config",
    "enable_deepspeed_ulysses",
    "hf_to_megatron",
    "megatron_extra_args",
    "megatron_to_hf",
    "register_ulysses_attention",
]
