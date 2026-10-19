"""mfschat 训练基础设施：超参 / LoRA 装配 / 分块交叉熵 / 并行策略 / 统一入口。

顶层只导出名字；重型依赖（torch/transformers/peft/deepspeed/megatron）
一律在函数内懒导入，保证裸环境 `import mfschat.train` 不报错。
"""

from __future__ import annotations

from .args import (
    ALL_ARG_CLASSES,
    DataArgs,
    LoraArgs,
    ModelArgs,
    ParallelArgs,
    RLArgs,
    TrainArgs,
)
from .chunk_ce import chunked_cross_entropy
from .lora import (
    FINETUNE_TYPES,
    init_adapter,
    load_quantized_model,
    load_unsloth_model,
    resolve_target_modules,
)
from .parallel import (
    build_ds_config,
    build_fsdp_config,
    enable_deepspeed_ulysses,
    hf_to_megatron,
    megatron_extra_args,
    megatron_to_hf,
    register_ulysses_attention,
)
from .runner import (
    apply_overrides,
    build_config_from_cli,
    build_stage_config,
    load_yaml_config,
    main,
    run_train,
)

__all__ = [
    "ALL_ARG_CLASSES",
    "FINETUNE_TYPES",
    "DataArgs",
    "LoraArgs",
    "ModelArgs",
    "ParallelArgs",
    "RLArgs",
    "TrainArgs",
    "apply_overrides",
    "build_config_from_cli",
    "build_ds_config",
    "build_fsdp_config",
    "build_stage_config",
    "chunked_cross_entropy",
    "enable_deepspeed_ulysses",
    "hf_to_megatron",
    "init_adapter",
    "load_quantized_model",
    "load_unsloth_model",
    "load_yaml_config",
    "main",
    "megatron_extra_args",
    "megatron_to_hf",
    "register_ulysses_attention",
    "resolve_target_modules",
    "run_train",
]
