"""训练 stages 入口：import 即注册全部 stage."""

from . import dpo, grpo, kto, pt, rm, sft
from .base import STAGE_REGISTRY, StageConfig, register_stage, run_stage

__all__ = [
    "STAGE_REGISTRY",
    "StageConfig",
    "dpo",
    "grpo",
    "kto",
    "pt",
    "register_stage",
    "rm",
    "run_stage",
    "sft",
]
