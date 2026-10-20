"""RM stage：reward model 训练（pairwise，TRL RewardTrainer）.

训练出的 RM 可用于：RLHF 的 reward 打分、remote_rm 服务的后端、
hf_reward_model 的 model_name_or_path。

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
    build_config,
    build_training_args,
    load_causal_lm,
    load_tokenizer,
    maybe_apply_lora,
    read_records,
    rm_rows,
    samples_from_records,
    section,
    train_with_resume,
)
from .base import StageConfig, register_stage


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

    records = read_records(cfg.data_files)
    samples = samples_from_records(records, data_cfg.get("format", "auto"))

    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    rows = rm_rows(samples, tokenizer)
    if not rows:
        raise ValueError("无有效 RM 偏好对（需要 chosen 与 rejected 均非空）")
    print(f"[mfschat][rm] 偏好对数: {len(rows)}")

    model = load_causal_lm(cfg.model_name_or_path, model_cfg, section(cfg, "parallel"))
    model = maybe_apply_lora(model, cfg)

    base_args = build_training_args(cfg, train_cfg)
    rm_kwargs = dict(
        output_dir=base_args.output_dir,
        learning_rate=base_args.learning_rate,
        num_train_epochs=base_args.num_train_epochs,
        per_device_train_batch_size=base_args.per_device_train_batch_size,
        gradient_accumulation_steps=base_args.gradient_accumulation_steps,
        warmup_ratio=getattr(base_args, "warmup_ratio", 0.0),
        logging_steps=base_args.logging_steps,
        save_steps=base_args.save_steps,
        save_total_limit=base_args.save_total_limit,
        seed=base_args.seed,
        report_to=base_args.report_to,
        bf16=base_args.bf16,
        fp16=base_args.fp16,
        gradient_checkpointing=base_args.gradient_checkpointing,
        deepspeed=base_args.deepspeed,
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
