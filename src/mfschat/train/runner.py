"""训练统一入口：YAML -> 各 Args -> StageConfig -> run_stage。

YAML 结构（见 examples/train_sft.yaml）：
    stage: sft
    model:   {model_name_or_path, dtype, ...}     # ModelArgs
    data:    {data_files, format, max_length, ...} # DataArgs
    lora:    {finetuning_type, lora_rank, ...}     # LoraArgs
    train:   {lr, epochs, batch_size, ...}         # TrainArgs
    rl:      {num_generations, ...}                 # RLArgs（grpo 等 RL stage 用）
    parallel:{backend, zero_stage, ...}            # ParallelArgs

yaml 只在函数内懒导入；各 stage 的 run() 实现在
mfschat.train.stages.<stage> 并通过 register_stage 注册。
"""

from __future__ import annotations

import argparse
import os
from typing import Any

from .args import DataArgs, LoraArgs, ModelArgs, ParallelArgs, RLArgs, TrainArgs
from .stages.base import StageConfig, run_stage


def load_yaml_config(config_path: str) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as e:
        raise ImportError("读取 YAML 配置需要 pyyaml：pip install 'mfschat[train]'") from e
    if not os.path.isfile(config_path):
        raise ValueError(f"配置文件不存在：{config_path}")
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"配置文件顶层必须是 mapping，got {type(cfg)}")
    return cfg


def build_stage_config(cfg: dict[str, Any]) -> StageConfig:
    """dict 配置 -> StageConfig（组装各 Args dataclass，extra 透传）。"""
    stage = cfg.get("stage", "sft")
    model = ModelArgs.from_dict(cfg.get("model", {}))
    data = DataArgs.from_dict(cfg.get("data", {}))
    lora = LoraArgs.from_dict(cfg.get("lora", {}))
    train = TrainArgs.from_dict(cfg.get("train", {}))
    rl = RLArgs.from_dict(cfg.get("rl", {}))
    parallel = ParallelArgs.from_dict(cfg.get("parallel", {}))

    known = {"stage", "model", "data", "lora", "train", "rl", "parallel"}
    extra_sections = {k: v for k, v in cfg.items() if k not in known}

    return StageConfig(
        stage=stage,
        model_name_or_path=model.model_name_or_path,
        data_files=list(data.data_files),
        output_dir=train.output_dir,
        extra={
            "model": model,
            "data": data,
            "lora": lora,
            "train": train,
            "rl": rl,
            "parallel": parallel,
            "raw": cfg,
            **extra_sections,  # dpo: 等 stage 私有段直接透传
        },
    )


def run_train(config_path: str) -> None:
    """训练统一入口：读 YAML -> StageConfig -> 按 stage 分发执行。"""
    cfg = load_yaml_config(config_path)
    stage_cfg = build_stage_config(cfg)
    run_stage(stage_cfg)


def build_config_from_cli(argv: list[str] | None = None) -> tuple[str, dict[str, Any]]:
    """从命令行解析配置：--config 路径 + --set key=value 覆盖。

    返回 (config_path, overrides)，overrides 形如 {"train.lr": 1e-4}。
    调用方把 overrides 合并进 YAML dict 后再调 build_stage_config。
    """
    p = argparse.ArgumentParser(description="mfschat 训练入口")
    p.add_argument("--config", required=True, help="YAML 配置文件路径")
    p.add_argument(
        "--set", action="append", default=[], help="覆盖配置项，格式 section.key=value，可重复"
    )
    ns = p.parse_args(argv)
    overrides: dict[str, Any] = {}
    for item in ns.set:
        if "=" not in item or "." not in item.split("=")[0]:
            raise ValueError(f"--set 格式应为 section.key=value，got {item!r}")
        lhs, rhs = item.split("=", 1)
        overrides[lhs.strip()] = _coerce(rhs.strip())
    return ns.config, overrides


def _coerce(v: str) -> Any:
    """--set 值的轻量类型推断：bool/int/float/其余按 str。"""
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


def apply_overrides(cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """把 {"train.lr": 1e-4} 合并进 YAML dict（原地修改并返回）。"""
    for lhs, val in overrides.items():
        section, key = lhs.split(".", 1)
        cfg.setdefault(section, {})[key] = val
    return cfg


def main(argv: list[str] | None = None) -> None:
    config_path, overrides = build_config_from_cli(argv)
    cfg = load_yaml_config(config_path)
    apply_overrides(cfg, overrides)
    run_stage(build_stage_config(cfg))


if __name__ == "__main__":
    main()
