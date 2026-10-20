"""RLOO stage：TRL RLOOTrainer + 注册表 reward.

RLOO（REINFORCE Leave-One-Out）：无 critic 的在线 RL，
用组内 leave-one-out 基线估计 advantage；TRL 已移除 PPOTrainer，
RLOO/GRPO 是其官方推荐的在线 RL 路线。

cfg.extra 参数（-> 默认值）：
    model.*: 同 sft
    data.format: auto | openai_messages | grpo_prompts -> auto
    data.max_length: int -> 2048（prompt token 截断护栏）
    rl.num_generations: int -> 4（每 prompt 采样数，RLOO 建议 >= 2）
    rl.max_completion_length: int -> 512
    rl.beta: float -> 0.05（KL 系数，TRL RLOO 默认）
    rl.temperature / top_p / top_k / min_p / repetition_penalty
        -> 1.0 / 1.0 / 0 / None / 1.0
    rl.reward_names: list[str] -> ["math_accuracy"]
    rl.reward_weights: dict[str, float] | None -> None（等权）
    rl.reward_kwargs: dict[str, dict] -> {}
    rl.use_vllm: bool -> False
    rl.vllm_gpu_memory_utilization: float -> 0.5
    rl.vllm_tensor_parallel_size: int -> 1
    lora.*: 同 sft（RLOO 支持 LoRA）
    train.*: 同 sft（lr 默认 1e-6，epochs 默认 1；train.optim=muon 可用）
    parallel.*: 同 sft
"""

from __future__ import annotations

import importlib.util

from ._common import (
    build_config,
    build_training_args,
    grpo_rows,
    load_causal_lm,
    load_tokenizer,
    make_reward_adapters,
    maybe_apply_lora,
    maybe_muon_optimizers,
    read_records,
    require_cuda,
    samples_from_records,
    section,
    train_with_resume,
)
from .base import StageConfig, register_stage


@register_stage("rloo")
def run(cfg: StageConfig) -> None:
    from datasets import Dataset
    from trl import RLOOConfig, RLOOTrainer

    data_cfg = section(cfg, "data")
    model_cfg = section(cfg, "model")
    rl_cfg = section(cfg, "rl")
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 1e-6)
    train_cfg.setdefault("epochs", 1)

    records = read_records(cfg.data_files)
    samples = samples_from_records(records, data_cfg.get("format", "auto"))

    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    rows = grpo_rows(samples, tokenizer)
    if not rows:
        raise ValueError("无有效 RLOO prompt")
    max_plen = data_cfg.get("max_length", 2048)
    n_trunc = 0
    for r in rows:
        ids = tokenizer(r["prompt"], truncation=True, max_length=max_plen)["input_ids"]
        if len(ids) == max_plen:
            r["prompt"] = tokenizer.decode(ids, skip_special_tokens=False)
            n_trunc += 1
    if n_trunc:
        print(f"[mfschat][rloo] {n_trunc} 条 prompt 超长已截断到 {max_plen} tokens")
    print(f"[mfschat][rloo] prompt 数: {len(rows)}")

    reward_names = rl_cfg.get("reward_names", ["math_accuracy"])
    adapters = make_reward_adapters(reward_names, rl_cfg.get("reward_kwargs", {}) or {})
    reward_weights = rl_cfg.get("reward_weights")
    if reward_weights:
        weights = [float(reward_weights.get(n, 1.0)) for n in reward_names]
    else:
        weights = None

    use_vllm = rl_cfg.get("use_vllm", False)
    if use_vllm:
        require_cuda("RLOO vLLM 生成后端")
        if importlib.util.find_spec("vllm") is None:
            raise RuntimeError(
                "rl.use_vllm=true 但未安装 vllm，请执行: pip install 'mfschat[vllm]'"
            )

    model = load_causal_lm(cfg.model_name_or_path, model_cfg, section(cfg, "parallel"))
    model = maybe_apply_lora(model, cfg)

    base_args = build_training_args(cfg, train_cfg)
    rloo_kwargs = dict(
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
        num_generations=rl_cfg.get("num_generations", 4),
        max_completion_length=rl_cfg.get("max_completion_length", 512),
        beta=rl_cfg.get("beta", 0.05),
        temperature=rl_cfg.get("temperature", 1.0),
        top_p=rl_cfg.get("top_p", 1.0),
        top_k=rl_cfg.get("top_k", 0),
        min_p=rl_cfg.get("min_p"),
        repetition_penalty=rl_cfg.get("repetition_penalty", 1.0),
        reward_weights=weights,
        use_vllm=use_vllm,
        vllm_mode=rl_cfg.get("vllm_mode", "colocate"),
        vllm_gpu_memory_utilization=rl_cfg.get("vllm_gpu_memory_utilization", 0.5),
        vllm_tensor_parallel_size=rl_cfg.get("vllm_tensor_parallel_size", 1),
    )
    args = build_config(RLOOConfig, rloo_kwargs, "rloo")

    trainer = RLOOTrainer(
        model=model,
        reward_funcs=adapters,
        args=args,
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
        **maybe_muon_optimizers(model, train_cfg),
    )
    train_with_resume(trainer, cfg, train_cfg)
    trainer.save_model(cfg.output_dir)
    print(f"[mfschat][rloo] 完成，模型已保存到 {cfg.output_dir}")
