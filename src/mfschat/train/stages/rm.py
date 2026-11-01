"""RM stage：reward model 训练（pairwise，TRL RewardTrainer）.

训练出的 RM 可用于：RLHF 的 reward 打分、remote_rm 服务的后端、
hf_reward_model 的 model_name_or_path。

模型形态：AutoModelForSequenceClassification(num_labels=1)，与 critic
stage 同口径。不能用 causal LM：TRL RewardTrainer 对实例化模型硬性
校验 config.num_labels == 1，而 Qwen2.5 等 causal LM 的 config
num_labels=2，trainer 初始化即 ValueError。SequenceClassification
自带池化 + score 头，保存与回读走标准 config（num_labels=1）；
从 causal LM 权重初始化时 score 头随机初始化，训 RM 时无妨。

cfg.extra 参数（-> 默认值）：
    model.*: 同 sft
    data.format: auto | dpo_pairwise | rm_pairwise -> auto
    data.max_length: int -> 2048
    rm.center_rewards_coefficient: float -> 0（TRL RewardConfig 原生参数，
        按 batch 中心化奖励，缓解 RM 分数漂移）
    lora.*: 同 sft（RM 训练同样支持 LoRA）
    train.*: 同 sft（lr 默认 1e-5，epochs 默认 1）
    parallel.*: 同 sft
"""

from __future__ import annotations

from ._common import (
    _resolve_dtype,
    base_args_dict,
    build_config,
    build_training_args,
    load_samples,
    load_tokenizer,
    maybe_apply_lora,
    promoted_model_cfg,
    rm_rows,
    section,
    train_with_resume,
)
from .base import StageConfig, register_stage


def _load_reward_model(
    model_id: str,
    model_cfg: dict,
    pad_token_id: int | None,
    cfg=None,
    train_cfg: dict | None = None,
):
    """加载 num_labels=1 的序列分类模型作 RM（见模块 docstring 的选型理由）。

    dtype 走 _common 的统一提升口径（promoted_model_cfg）：全参 + fp16 +
    纯 Trainer 时提升 fp32 主权重，与 build_training_args 的 AMP fp16
    配方成对，否则 fp16 权重会撞 GradScaler 的 unscale 报错。
    """
    from transformers import AutoModelForSequenceClassification

    model_cfg = promoted_model_cfg(model_cfg, cfg, train_cfg)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=1,
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        dtype=_resolve_dtype(model_cfg.get("dtype", "bfloat16")),
        low_cpu_mem_usage=True,
    )
    if getattr(model.config, "pad_token_id", None) is None and pad_token_id is not None:
        # 池化靠 pad_token_id 定位最后非 pad token，缺失时必须补，
        # 且随 config 保存，保证回读一致
        model.config.pad_token_id = pad_token_id
    return model


@register_stage("rm")
def run(cfg: StageConfig) -> None:
    from datasets import Dataset
    from trl import RewardConfig, RewardTrainer

    data_cfg = section(cfg, "data")
    model_cfg = section(cfg, "model")
    rm_cfg = section(cfg, "rm")
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 1e-5)
    train_cfg.setdefault("epochs", 1)

    samples = load_samples(cfg)

    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    rows = rm_rows(samples, tokenizer)
    if not rows:
        raise ValueError("无有效 RM 偏好对（需要 chosen 与 rejected 均非空）")
    print(f"[mfschat][rm] 偏好对数: {len(rows)}")

    model = _load_reward_model(
        cfg.model_name_or_path,
        model_cfg,
        getattr(tokenizer, "pad_token_id", None),
        cfg=cfg,
        train_cfg=train_cfg,
    )
    model = maybe_apply_lora(model, cfg)

    base_args = build_training_args(cfg, train_cfg)
    rm_kwargs = dict(
        **base_args_dict(base_args),
        max_length=data_cfg.get("max_length", 2048),
        center_rewards_coefficient=rm_cfg.get("center_rewards_coefficient", 0),
    )
    args = build_config(RewardConfig, rm_kwargs, "rm")

    trainer = RewardTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
    )
    train_with_resume(trainer, cfg, train_cfg)
    trainer.save_model(cfg.output_dir)
    print(f"[mfschat][rm] 完成，RM 已保存到 {cfg.output_dir}")
