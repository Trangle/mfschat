"""reward 计算层入口：import 即注册全部 reward 函数."""

from . import math_verify, model, remote, rule
from .base import REWARD_REGISTRY, combine_scores, get_reward, register_reward

__all__ = [
    "REWARD_REGISTRY",
    "combine_scores",
    "get_reward",
    "math_verify",
    "model",
    "register_reward",
    "remote",
    "rule",
]
