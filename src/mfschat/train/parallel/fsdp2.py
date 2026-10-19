"""FSDP2 封装：生成 transformers Trainer 可用的 fsdp / fsdp_config。

用法：
    mode, fsdp_config = build_fsdp_config(parallel, train,
                                          transformer_layer_cls="LlamaDecoderLayer")
    training_args = TrainingArguments(..., fsdp=mode, fsdp_config=fsdp_config)

transformers 只在真正构造 TrainingArguments 时需要，本模块顶层不导入。
"""

from __future__ import annotations

from typing import Any

from ..args import ParallelArgs, TrainArgs


def build_fsdp_config(
    parallel: ParallelArgs,
    train: TrainArgs,
    transformer_layer_cls: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """返回 (fsdp_mode, fsdp_config)。

    :param parallel: zero_stage 映射到 FSDP 分片策略：
        3 -> full_shard（参数+梯度+优化器全分片，对标 ZeRO-3）
        2 -> shard_grad_op（梯度+优化器分片，对标 ZeRO-2）
        1 -> no_shard（仅优化器分片，对标 ZeRO-1）
    :param transformer_layer_cls: 模型 decoder 层类名（如 LlamaDecoderLayer），
        用于 TRANSFORMER_BASED_WRAP；不填则用 size-based 自动 wrap。
    """
    stage = parallel.zero_stage
    if stage not in (1, 2, 3):
        raise ValueError(f"zero_stage 必须为 1/2/3，got {stage}")
    mode = {3: "full_shard", 2: "shard_grad_op", 1: "no_shard"}[stage]

    cfg: dict[str, Any] = {
        # FSDP2（基于 torch.distributed._composable.fsdp）
        "fsdp_version": 2,
        "fsdp_auto_wrap_policy": "TRANSFORMER_BASED_WRAP"
        if transformer_layer_cls
        else "SIZE_BASED_WRAP",
        "fsdp_backward_prefetch": "BACKWARD_PRE",
        "fsdp_forward_prefetch": True,
        "fsdp_use_orig_params": True,
        "fsdp_cpu_ram_efficient_loading": True,
        "fsdp_sync_module_states": True,
    }
    if transformer_layer_cls:
        cfg["fsdp_transformer_layer_cls_to_wrap"] = transformer_layer_cls
    if parallel.cpu_offload:
        cfg["fsdp_offload_params"] = True
    return mode, cfg
