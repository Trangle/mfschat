"""训练 stages 入口：import 即注册全部 stage."""

from . import (
    decision,
    dpo,
    embed,
    embed_mm,
    grpo,
    kto,
    mopd,
    opd,
    orpo,
    pt,
    rlcd,
    rloo,
    rm,
    sft,
    simpo,
)
from .base import STAGE_REGISTRY, StageConfig, register_stage, run_stage

__all__ = [
    "STAGE_REGISTRY",
    "StageConfig",
    "decision",
    "rlcd",
    "dpo",
    "embed",
    "embed_mm",
    "grpo",
    "kto",
    "mopd",
    "opd",
    "orpo",
    "pt",
    "register_stage",
    "rloo",
    "rm",
    "run_stage",
    "sft",
    "simpo",
]
