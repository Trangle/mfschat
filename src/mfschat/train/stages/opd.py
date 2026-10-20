"""OPD stage：On-Policy Distillation（TRL DistillationTrainer，即 GKD）.

学生自己采样 rollout，frozen teacher 对学生轨迹做 next-token 分布
监督（generalized JSD，beta 在 forward KL / reverse KL / JSD 间插值）。
RL 的廉价替代：Qwen3 小模型用 OPD 替代了 RL 后两阶段（约 1/10 成本）。

cfg.extra 参数（-> 默认值）：
    opd.teacher_model: str（必填，老师模型路径/HF id，需与学生同词表）
    opd.beta: float -> 0.5（JSD 插值：0=forward KL，0.5=JSD，1=reverse KL）
    opd.temperature: float -> 1.0（采样温度）
    opd.max_completion_length: int -> 512
    opd.top_p / top_k / min_p / repetition_penalty -> 1.0 / 0 / None / 1.0
    opd.use_vllm: bool -> False（rollout 用 vLLM 加速，需 GPU）
    model.*: 同 sft（dtype / trust_remote_code）
    data.format: auto | sharegpt | alpaca | openai_messages | pretrain_text -> auto
    data.max_length: int -> 2048（prompt 截断）
    lora.*: 同 sft（OPD 支持 LoRA 学生）
    train.*: 同 sft（lr 默认 1e-6，epochs 默认 3；train.optim=muon 可用）
    parallel.*: 同 sft
"""

from __future__ import annotations

from ._common import (
    build_config,
    build_training_args,
    grpo_rows,
    load_causal_lm,
    load_tokenizer,
    maybe_apply_lora,
    maybe_muon_optimizers,
    read_records,
    samples_from_records,
    section,
    train_with_resume,
)
from .base import StageConfig, register_stage


@register_stage("opd")
def run(cfg: StageConfig) -> None:
    from datasets import Dataset
    from trl import DistillationConfig, DistillationTrainer

    data_cfg = section(cfg, "data")
    model_cfg = section(cfg, "model")
    opd_cfg = section(cfg, "opd")
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 1e-6)
    train_cfg.setdefault("epochs", 3)

    teacher_path = opd_cfg.get("teacher_model")
    if not teacher_path:
        raise ValueError("opd.teacher_model 必填：老师模型路径或 HF id")

    records = read_records(cfg.data_files)
    samples = samples_from_records(records, data_cfg.get("format", "auto"))
    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    rows = grpo_rows(samples, tokenizer)  # 只要 prompt 列
    if not rows:
        raise ValueError("无有效 OPD prompt")
    max_plen = data_cfg.get("max_length", 2048)
    prompts = []
    for r in rows:
        ids = tokenizer(r["prompt"], truncation=True, max_length=max_plen)["input_ids"]
        prompts.append(tokenizer.decode(ids, skip_special_tokens=False))
    print(f"[mfschat][opd] prompt 数: {len(prompts)}, teacher: {teacher_path}")

    model = load_causal_lm(cfg.model_name_or_path, model_cfg, section(cfg, "parallel"))
    model = maybe_apply_lora(model, cfg)

    base_args = build_training_args(cfg, train_cfg)
    distill_kwargs = dict(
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
        beta=float(opd_cfg.get("beta", 0.5)),
        temperature=float(opd_cfg.get("temperature", 1.0)),
        max_completion_length=int(opd_cfg.get("max_completion_length", 512)),
        top_p=opd_cfg.get("top_p", 1.0),
        top_k=opd_cfg.get("top_k", 0),
        min_p=opd_cfg.get("min_p"),
        repetition_penalty=float(opd_cfg.get("repetition_penalty", 1.0)),
        use_vllm=bool(opd_cfg.get("use_vllm", False)),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
    )
    args = build_config(DistillationConfig, distill_kwargs, "opd")

    trainer = DistillationTrainer(
        model=model,
        teacher_model=teacher_path,
        args=args,
        train_dataset=Dataset.from_list([{"prompt": p} for p in prompts]),
        processing_class=tokenizer,
        **maybe_muon_optimizers(model, train_cfg),
    )
    train_with_resume(trainer, cfg, train_cfg)
    trainer.save_model(cfg.output_dir)
    print(f"[mfschat][opd] 完成，模型已保存到 {cfg.output_dir}")
