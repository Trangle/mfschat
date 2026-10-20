"""KTO stage：TRL KTOTrainer 薄封装.

KTO 只需要二元反馈（好/坏），不需要成对偏好，适合从点赞/点踩、
人工打分阈值切分等弱信号做对齐。

cfg.extra 参数（-> 默认值）：
    model.*: 同 sft
    data.format: auto | kto -> auto
        （record: {"prompt", "completion", "label"}，label 为 bool）
    data.max_length: int -> 4096
    kto.beta: float -> 0.1
    kto.desirable_weight / undesirable_weight: float -> 1.0 / 1.0
    lora.*: 同 sft
    train.*: 同 sft（lr 默认 5e-7，epochs 默认 1）
    parallel.*: 同 sft
"""

from __future__ import annotations

from ._common import (
    build_config,
    build_training_args,
    kto_rows,
    load_causal_lm,
    load_tokenizer,
    maybe_apply_lora,
    read_records,
    samples_from_records,
    section,
    train_with_resume,
)
from .base import StageConfig, register_stage


@register_stage("kto")
def run(cfg: StageConfig) -> None:
    from datasets import Dataset
    from trl import KTOConfig, KTOTrainer

    data_cfg = section(cfg, "data")
    model_cfg = section(cfg, "model")
    kto_cfg = section(cfg, "kto")
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 5e-7)
    train_cfg.setdefault("epochs", 1)

    records = read_records(cfg.data_files)
    samples = samples_from_records(records, data_cfg.get("format", "auto"))

    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    rows = kto_rows(samples, tokenizer)
    if not rows:
        raise ValueError("无有效 KTO 样本（需要 completion 与 label）")
    n_pos = sum(1 for r in rows if r["label"])
    print(f"[mfschat][kto] 样本数: {len(rows)}（正例 {n_pos}，负例 {len(rows) - n_pos}）")

    model = load_causal_lm(cfg.model_name_or_path, model_cfg, section(cfg, "parallel"))
    model = maybe_apply_lora(model, cfg)

    base_args = build_training_args(cfg, train_cfg)
    kto_kwargs = dict(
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
        beta=kto_cfg.get("beta", 0.1),
        desirable_weight=kto_cfg.get("desirable_weight", 1.0),
        undesirable_weight=kto_cfg.get("undesirable_weight", 1.0),
        max_length=data_cfg.get("max_length", 4096),
    )
    args = build_config(KTOConfig, kto_kwargs, "kto")

    trainer = KTOTrainer(
        model=model,
        ref_model=None,
        args=args,
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
    )
    train_with_resume(trainer, cfg, train_cfg)
    trainer.save_model(cfg.output_dir)
    print(f"[mfschat][kto] 完成，模型已保存到 {cfg.output_dir}")
