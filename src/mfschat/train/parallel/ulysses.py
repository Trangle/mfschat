"""Ulysses 序列并行（DeepSpeed 版）。

原理一句话：把 Q/K/V 在序列维做 all-to-all 重排，
每个 rank 拿到全序列、但只算一部分 attention head，
算完再 all-to-all 换回来。通信量随序列长线性增长，
显存 O(T*H/sp)，是长上下文训练（32k~1M）的关键。

两处启用点（依据 deepspeed 官方 ulysses 教程）：
1. deepspeed config 加 "sequence_parallel_size": sp_size
2. 训练入口调用 UlyssesSPAttentionHF.register_with_transformers(...)
   把 HF 模型的 attention 替换为序列并行版本（需提供 position_ids；
   与 ZeRO-2/3 可叠加；sp_size 需整除 head 数与 GPU 总数）。

deepspeed 只在函数内懒导入，裸环境 import 本模块不报错。
"""

from __future__ import annotations

from typing import Any

from ..args import ModelArgs, ParallelArgs

# deepspeed 官方 ulysses 教程的 config 键（deepspeedai/deepspeed
# docs/_tutorials/ulysses-alst-sequence-parallelism.md）
DS_SEQUENCE_PARALLEL_KEY = "sequence_parallel_size"


def enable_deepspeed_ulysses(ds_config: dict[str, Any], sp_size: int) -> dict[str, Any]:
    """在已生成的 deepspeed config dict 上打开 Ulysses 序列并行（原地修改并返回）。

    :param ds_config: build_ds_config() 的产物。
    :param sp_size: 序列并行度，必须 >1 且整除 GPU 总数。
    """
    if sp_size <= 1:
        raise ValueError(f"sp_size 必须 > 1 才需要启用 Ulysses，got {sp_size}")
    try:
        import deepspeed  # noqa: F401  仅做可用性检查
    except ImportError as e:
        raise ImportError(
            "ulysses_sp_size > 1 需要 deepspeed（含 sequence parallel 支持）："
            "pip install 'mfschat[deepspeed]'"
        ) from e
    ds_config[DS_SEQUENCE_PARALLEL_KEY] = sp_size
    return ds_config


def register_ulysses_attention(
    model_args: ModelArgs,
    parallel: ParallelArgs,
    max_length: int,
    micro_batch_size: int = 1,
    attn_implementation: str = "sdpa",
) -> Any:
    """向 HF transformers 注册 Ulysses 序列并行 attention（训练入口调用）。

    返回 UlyssesSPAttentionHF.register_with_transformers() 的 mpu 对象。
    要求：已完成 torch.distributed 初始化（nccl），sp_size 整除 head 数。
    """
    sp_size = parallel.ulysses_sp_size
    if sp_size <= 1:
        raise ValueError("ulysses_sp_size <= 1，无需注册 Ulysses attention")
    try:
        from deepspeed.runtime.sequence_parallel.ulysses_sp import UlyssesSPAttentionHF
    except ImportError as e:
        raise ImportError(
            "UlyssesSPAttentionHF 需要较新版 deepspeed：pip install -U 'mfschat[deepspeed]'"
        ) from e
    try:
        import torch
    except ImportError as e:
        raise ImportError("Ulysses 需要 torch + GPU") from e
    if not torch.cuda.is_available():
        raise RuntimeError("Ulysses 序列并行需要 GPU（nccl），当前无可用 CUDA")
    return UlyssesSPAttentionHF.register_with_transformers(
        model_name_or_path=model_args.model_name_or_path,
        core_attn_implementation=attn_implementation,
        sequence_parallel_size=sp_size,
        max_length=max_length,
        micro_batch_size=micro_batch_size,
        seq_length_is_variable=True,
    )
