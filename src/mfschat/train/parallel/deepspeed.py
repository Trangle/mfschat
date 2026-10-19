"""DeepSpeed ZeRO 配置生成：build_ds_config(parallel, train) -> dict。

借鉴旧项目 fastchat/train/config 下的 ZeRO-1/2/3 json 模板，
改为代码生成（避免十几套命名混乱的 json 文件）。
deepspeed 本体只在真正启动训练时需要，本模块顶层不导入。
"""

from __future__ import annotations

from typing import Any

from ..args import ParallelArgs, TrainArgs


def build_ds_config(
    parallel: ParallelArgs,
    train: TrainArgs,
    dtype: str = "bfloat16",
    total_steps: int | None = None,
) -> dict[str, Any]:
    """生成 DeepSpeed ZeRO 配置 dict（可直接 json.dump 给 --deepspeed）。

    :param parallel: 并行参数（zero_stage / cpu_offload / nvme_offload / zeropp）。
    :param train: 训练参数（lr / batch_size / grad_accum / warmup_ratio 等）。
    :param dtype: bfloat16 / float16 / float32，决定 bf16/fp16 开关。
    :param total_steps: 总训练步数；提供后才会生成 WarmupDecayLR
       （warmup 步数 = total_steps * warmup_ratio），否则不带 scheduler。
    """
    stage = parallel.zero_stage
    if stage not in (1, 2, 3):
        raise ValueError(f"zero_stage 必须为 1/2/3，got {stage}")
    if parallel.cpu_offload and parallel.nvme_offload:
        raise ValueError("cpu_offload 与 nvme_offload 二选一")

    zero: dict[str, Any] = {
        "stage": stage,
        "allgather_partitions": True,
        "allgather_bucket_size": 5e8,
        "overlap_comm": True,
        "reduce_scatter": True,
        "reduce_bucket_size": 5e8,
        "contiguous_gradients": True,
    }
    if stage >= 2:
        # optimizer 状态 offload（stage2/3 通用）
        if parallel.cpu_offload:
            zero["offload_optimizer"] = {"device": "cpu", "pin_memory": True}
        elif parallel.nvme_offload:
            zero["offload_optimizer"] = {
                "device": "nvme",
                "nvme_path": "/tmp/ds_nvme",
                "pin_memory": True,
                "buffer_count": 4,
                "fast_init": False,
            }
    if stage == 3:
        # 参数 offload（仅 stage3）
        if parallel.cpu_offload:
            zero["offload_param"] = {"device": "cpu", "pin_memory": True}
        elif parallel.nvme_offload:
            zero["offload_param"] = {
                "device": "nvme",
                "nvme_path": "/tmp/ds_nvme",
                "pin_memory": True,
                "buffer_count": 5,
                "buffer_size": 1e8,
                "max_in_cpu": 1e9,
            }
        if parallel.zeropp:
            # ZeRO++：量化权重/梯度降低跨机通信（deepspeed>=0.14 的官方开关）；
            # 注：旧版文档中的 zero_hierarchical_allgather 在 0.19 已不存在
            zero["zero_quantized_weights"] = True
            zero["zero_quantized_gradients"] = True
    elif parallel.zeropp:
        raise ValueError("zeropp 仅在 zero_stage=3 时有意义")

    cfg: dict[str, Any] = {
        "train_micro_batch_size_per_gpu": train.batch_size,
        "gradient_accumulation_steps": train.grad_accum,
        "optimizer": {
            "type": "AdamW",
            "params": {"lr": train.lr, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0},
        },
        "zero_optimization": zero,
        "gradient_clipping": train.max_grad_norm,
        "steps_per_print": train.logging_steps,
        "wall_clock_breakdown": False,
    }

    d = (dtype or "bfloat16").lower()
    if d == "bfloat16":
        cfg["bf16"] = {"enabled": True}
    elif d == "float16":
        cfg["fp16"] = {
            "enabled": True,
            "loss_scale": 0,
            "initial_scale_power": 16,
            "loss_scale_window": 1000,
            "hysteresis": 2,
            "min_loss_scale": 1,
        }

    if total_steps is not None and train.warmup_ratio > 0:
        warmup_steps = max(1, int(total_steps * train.warmup_ratio))
        cfg["scheduler"] = {
            "type": "WarmupDecayLR",
            "params": {
                "warmup_min_lr": 0,
                "warmup_max_lr": train.lr,
                "warmup_num_steps": warmup_steps,
                "total_num_steps": total_steps,
            },
        }
    return cfg


def build_ds_config_from_dict(
    parallel_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    dtype_str: str = "bfloat16",
) -> dict[str, Any]:
    """dict 版入口（给 train/stages 用）：dict -> Args -> 完整版 build_ds_config."""
    parallel = ParallelArgs.from_dict(dict(parallel_cfg or {}))
    train = TrainArgs.from_dict(dict(train_cfg or {}))
    return build_ds_config(parallel, train, dtype=dtype_str or "bfloat16")
