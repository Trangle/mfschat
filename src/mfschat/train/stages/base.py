"""训练 stage 协议：每个算法一个目录（pt/sft/dpo/rm/grpo/kto），内含 workflow + run.

借鉴 LlamaFactory stage 目录制：
- 每个 stage 目录提供 run(cfg: StageConfig) -> None
- StageConfig 统一字段（超参 dataclass 在 mfschat.train.args 定义）
- tuner 按 stage 名分发；trainer 内部用 HF/TRL/deepspeed，不自研优化器
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class StageConfig:
    """各 stage 通用配置（stage 私有超参放各自模块的 dataclass）。"""

    stage: str  # sft / dpo / grpo / rm / pt / kto
    model_name_or_path: str
    data_files: list[str] = field(default_factory=list)
    output_dir: str = "outputs"
    extra: dict[str, Any] = field(default_factory=dict)


STAGE_REGISTRY: dict[str, Any] = {}


def register_stage(name: str):
    def deco(fn) -> Any:
        STAGE_REGISTRY[name] = fn
        return fn

    return deco


def run_stage(cfg: StageConfig) -> None:
    try:
        runner = STAGE_REGISTRY[cfg.stage]
    except KeyError:
        raise KeyError(
            f"unknown stage '{cfg.stage}', available: {sorted(STAGE_REGISTRY)}"
        ) from None
    runner(cfg)
