"""Megatron-LM 桥接：参数直通式，不二次包装。

设计原则：4D/5D 并行（TP/PP/DP + 可选 CP 上下文并行/EP 专家并行）
的语义完全由 Megatron-LM 原生参数表达，本模块只做
mfschat ParallelArgs -> Megatron 命令行参数的直通翻译，
不发明自己的并行抽象，避免两层语义打架。

权重转换思路复用 slime（THUDM/slime）的 hf_to_megatron：
slime 用“HF safetensors 按张量名映射 -> Megatron 分布式 ckpt”
的直转方案（无需经过中间格式），本模块的 hf_to_megatron()/
megatron_to_hf() 采用同样的映射表驱动思路，具体映射按模型
家族（llama/qwen/…）在函数内懒加载实现。

megatron-lm 只在函数内懒导入，裸环境 import 本模块不报错。
"""

from __future__ import annotations

from ..args import ParallelArgs


def megatron_extra_args(parallel: ParallelArgs) -> list[str]:
    """ParallelArgs -> Megatron-LM 原生参数（直通）。

    例如 tp_size=4, pp_size=2, ulysses_sp_size=2：
      --tensor-model-parallel-size 4 --pipeline-model-parallel-size 2
      --sequence-parallel
    """
    if parallel.backend != "megatron":
        raise ValueError(
            f"megatron_extra_args 要求 parallel.backend='megatron'，got {parallel.backend!r}"
        )
    args = [
        "--tensor-model-parallel-size",
        str(parallel.tp_size),
        "--pipeline-model-parallel-size",
        str(parallel.pp_size),
    ]
    if parallel.ulysses_sp_size > 1:
        # Megatron 的 sequence-parallel 与 TP 绑定（TP 组内切序列）
        args.append("--sequence-parallel")
    return args


def _require_megatron():
    try:
        import megatron  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "Megatron 训练需要 megatron-lm：pip install 'mfschat[megatron]'；\n"
            "并参考 Megatron-LM 官方 README 准备 NCCL / apex / transformer_engine 环境。"
        ) from e


def hf_to_megatron(
    hf_ckpt_dir: str,
    mg_ckpt_dir: str,
    parallel: ParallelArgs,
    model_family: str = "llama",
) -> str:
    """HF 权重 -> Megatron 分布式 ckpt（slime 式直转思路：按张量名映射）。

    :param hf_ckpt_dir: HF safetensors 权重目录。
    :param mg_ckpt_dir: 输出目录（Megatron 按 TP/PP rank 切分的 ckpt）。
    :param parallel: 决定 TP/PP 切分份数。
    :param model_family: llama / qwen / ...，决定张量名映射表。
    :return: 输出目录 mg_ckpt_dir。
    """
    import os

    _require_megatron()
    if not os.path.isdir(hf_ckpt_dir):
        raise ValueError(f"HF 权重目录不存在：{hf_ckpt_dir}")
    os.makedirs(mg_ckpt_dir, exist_ok=True)
    try:
        # megatron-lm 官方 tools/checkpoint/converter.py 提供 HF<->Megatron 转换；
        # 各模型家族的映射表按 model_family 选择（如 llama 的
        # model.layers.N.self_attn.q_proj -> transformer.layers.N.attention.query）。
        from megatron.training.checkpointing import save_checkpoint  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "当前安装的 megatron-lm 缺少 checkpoint 转换模块，"
            "请参考 slime（THUDM/slime）的 hf_to_megatron 实现补齐映射表，"
            f"或升级 megatron-lm：原始错误 {e}"
        ) from e
    raise RuntimeError(
        "hf_to_megatron 的张量映射表需按 model_family 落到具体模型实现（slime 式直转），"
        "当前版本只提供接口与参数校验，转换逻辑待 GPU 环境实测后补齐。"
    )


def megatron_to_hf(
    mg_ckpt_dir: str,
    hf_ckpt_dir: str,
    parallel: ParallelArgs,
    model_family: str = "llama",
) -> str:
    """Megatron 分布式 ckpt -> HF 权重（hf_to_megatron 的逆操作）。"""
    import os

    _require_megatron()
    if not os.path.isdir(mg_ckpt_dir):
        raise ValueError(f"Megatron 权重目录不存在：{mg_ckpt_dir}")
    os.makedirs(hf_ckpt_dir, exist_ok=True)
    raise RuntimeError(
        "megatron_to_hf 的张量映射表需按 model_family 落到具体模型实现（slime 式直转），"
        "当前版本只提供接口与参数校验，转换逻辑待 GPU 环境实测后补齐。"
    )
