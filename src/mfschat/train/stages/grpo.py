"""GRPO stage：TRL GRPOTrainer + 注册表 reward + DAPO 在线组过滤.

reward 函数走 mfschat.data.rewards.REWARD_REGISTRY（配置 reward_names +
reward_weights + reward_kwargs），每个注册函数返回多维分数，
本模块用 combine_scores 合成为一维后交给 TRL（TRL 再按 reward_weights
对多个 reward 函数加权）。

DAPO 在线组过滤（online_filtering）：rollout 打分后，丢弃组内奖励
全相等（全对/全错 -> advantage 为 0）的组，防止训练坍缩。通过
GRPOTrainer 子类覆写 _generate_and_score_completions 实现；
若当前 trl 版本无此方法则告警并降级为不过滤。

vLLM 生成后端：rl.use_vllm=true 时走 TRL vLLM colocate 模式；
未安装 vllm 时给出明确安装指引（pip install 'mfschat[vllm]'）。

cfg.extra 参数（-> 默认值）：
    model.*: 同 sft
    data.format: auto | openai_messages | grpo_prompts -> auto
    data.max_length: int -> 2048（prompt token 截断，trl 1.x 无原生
        max_prompt_length，本模块在行构建后做截断护栏）
    rl.num_generations: int -> 8（每 prompt 采样组大小 G）
    rl.max_completion_length: int -> 512
    rl.num_iterations: int -> 1（每 batch 策略更新轮数）
    rl.beta: float -> 0.02（KL 系数）
    rl.epsilon: float -> 0.2（clip 范围）
    rl.temperature / top_p / top_k / min_p / repetition_penalty
        -> 1.0 / 1.0 / None / None / 1.0
    rl.reward_names: list[str] -> ["math_accuracy"]
    rl.reward_weights: dict[str, float] | None -> None（等权）
    rl.reward_kwargs: dict[str, dict] -> {}（按 reward 名透传超参）
    rl.online_filtering: bool -> False
    rl.use_vllm: bool -> False
    rl.vllm_gpu_memory_utilization: float -> 0.5
    rl.vllm_tensor_parallel_size: int -> 1
    rl.log_completions: bool -> False
    rl.loss_type: grpo | bnpo | dr_grpo | dapo | cispo | sapo | luspo | vespo | gspo
        -> grpo（gspo 是便捷别名：自动设为 grpo + importance_sampling_level=sequence，
        即 GSPO 论文配置；luspo 要求 sequence 级别）
    rl.importance_sampling_level: token | sequence -> token
        （sequence = 序列级重要性权重，GSPO 式；luspo 强制 sequence）
    rl.scale_rewards: bool -> True
    lora.*: 同 sft（GRPO 支持 LoRA）
    train.*: 同 sft（lr 默认 1e-6，epochs 默认 1；train.optim=muon 可用）
    parallel.*: 同 sft（GRPO 建议 zero_stage=3 + cpu_offload）
"""

from __future__ import annotations

import importlib.util

from ._common import (
    build_config,
    build_training_args,
    grpo_rows,
    load_causal_lm,
    load_tokenizer,
    maybe_apply_lora,
    maybe_muon_optimizers,
    read_records,
    require_cuda,
    samples_from_records,
    section,
)
from .base import StageConfig, register_stage


def resolve_grpo_loss(loss_type: str, importance_sampling_level: str) -> tuple[str, str]:
    """解析 GRPO loss 配置（含 gspo 便捷别名）.

    gspo -> (grpo, sequence)，即 GSPO 论文配置（序列级重要性权重）；
    luspo 强制 sequence 级别。
    """
    lt, isl = loss_type or "grpo", importance_sampling_level or "token"
    if lt == "gspo":
        lt, isl = "grpo", "sequence"
    if lt == "luspo" and isl != "sequence":
        isl = "sequence"
    return lt, isl


def _make_reward_adapters(reward_names: list[str], reward_kwargs: dict) -> list:
    """注册表 reward -> TRL reward 函数适配器（多维分数合成一维）。"""
    from mfschat.data.rewards import combine_scores, get_reward

    adapters = []
    for name in reward_names:
        fn = get_reward(name)  # 未注册名直接抛 KeyError，明示可用名单
        fn_kw = dict(reward_kwargs.get(name, {}) or {})

        def _adapter(prompts, completions, _fn=fn, _kw=fn_kw, **kw):
            dims = _fn(prompts, completions, **{**_kw, **kw})
            return combine_scores(dims)

        _adapter.__name__ = f"reward_{name}"
        adapters.append(_adapter)
    return adapters


def _build_online_filter_trainer(base_cls, num_generations: int):
    """构造带 DAPO 组过滤的 GRPOTrainer 子类；无内部方法则返回 None。"""
    if not hasattr(base_cls, "_generate_and_score_completions"):
        return None

    class _OnlineFilterGRPOTrainer(base_cls):
        def _generate_and_score_completions(self, inputs):
            # super() 自身异常直接上抛；只对"过滤"步骤做降级
            out = super()._generate_and_score_completions(inputs)
            try:
                return self._filter_zero_advantage_groups(out, num_generations)
            except Exception as e:  # noqa: BLE001 - 过滤失败不阻断训练
                print(f"[mfschat][grpo] 在线过滤失败，降级为不过滤: {e}")
                return out

        def _filter_zero_advantage_groups(self, out: dict, g: int) -> dict:
            """DAPO 组过滤：组内 advantages 全 ~0（全对/全错）则丢弃该组.

            trl 1.x 的 _generate_and_score_completions 直接返回 advantages
            （advantages = rewards - 组均值），故按 advantages 零方差判定；
            过滤后按 TRL 原公式重算 num_items_in_batch（loss 归一化用）。
            """
            import torch

            adv = out.get("advantages")
            if adv is None:
                return out
            a = adv.detach().float()
            if a.numel() % g != 0:
                return out
            b = a.numel() // g
            grp = a.view(b, g)
            keep_group = grp.abs().amax(dim=1) > 1e-8
            if keep_group.all():
                return out
            if not keep_group.any():
                print("[mfschat][grpo] 整 batch 组优势恒零，保留首组避免空 batch")
                keep_group[0] = True
            keep = keep_group.repeat_interleave(g)
            n = keep.numel()
            filtered = {}
            for k, v in out.items():
                if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n:
                    filtered[k] = v[keep]
                elif isinstance(v, list) and len(v) == n:
                    filtered[k] = [x for x, m in zip(v, keep.tolist()) if m]
                else:
                    filtered[k] = v
            # 重算 loss 归一化项：loss_mask = completion_mask [× tool_mask]
            cm = filtered.get("completion_mask")
            if torch.is_tensor(cm):
                tm = filtered.get("tool_mask")
                loss_mask = cm if tm is None else cm * tm
                try:
                    gathered = self.accelerator.gather(loss_mask.sum())
                    filtered["num_items_in_batch"] = gathered.sum()
                except Exception:  # noqa: BLE001 - 单卡降级
                    filtered["num_items_in_batch"] = loss_mask.sum()
            dropped = b - int(keep_group.sum())
            print(f"[mfschat][grpo] 在线过滤丢弃 {dropped}/{b} 个零优势组")
            return filtered

    return _OnlineFilterGRPOTrainer


@register_stage("grpo")
def run(cfg: StageConfig) -> None:
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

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
        raise ValueError("无有效 GRPO prompt")
    # prompt 截断护栏（trl 1.x GRPOConfig 无 max_prompt_length）
    max_plen = data_cfg.get("max_length", 2048)
    n_trunc = 0
    for r in rows:
        ids = tokenizer(r["prompt"], truncation=True, max_length=max_plen)["input_ids"]
        if len(ids) == max_plen:
            r["prompt"] = tokenizer.decode(ids, skip_special_tokens=False)
            n_trunc += 1
    if n_trunc:
        print(f"[mfschat][grpo] {n_trunc} 条 prompt 超长已截断到 {max_plen} tokens")
    print(f"[mfschat][grpo] prompt 数: {len(rows)}")

    reward_names = rl_cfg.get("reward_names", ["math_accuracy"])
    adapters = _make_reward_adapters(reward_names, rl_cfg.get("reward_kwargs", {}) or {})
    reward_weights = rl_cfg.get("reward_weights")
    if reward_weights:
        weights = [float(reward_weights.get(n, 1.0)) for n in reward_names]
    else:
        weights = None

    use_vllm = rl_cfg.get("use_vllm", False)
    if use_vllm:
        require_cuda("GRPO vLLM 生成后端")
        if importlib.util.find_spec("vllm") is None:
            raise RuntimeError(
                "rl.use_vllm=true 但未安装 vllm，请执行: pip install 'mfschat[vllm]'"
            )

    model = load_causal_lm(cfg.model_name_or_path, model_cfg)
    model = maybe_apply_lora(model, cfg)

    base_args = build_training_args(cfg, train_cfg)
    loss_type, isl = resolve_grpo_loss(
        rl_cfg.get("loss_type", "grpo"),
        rl_cfg.get("importance_sampling_level", "token"),
    )
    if rl_cfg.get("loss_type") == "gspo":
        print("[mfschat][grpo] loss_type=gspo -> grpo + importance_sampling_level=sequence")
    grpo_kwargs = dict(
        output_dir=base_args.output_dir,
        learning_rate=base_args.learning_rate,
        num_train_epochs=base_args.num_train_epochs,
        per_device_train_batch_size=base_args.per_device_train_batch_size,
        gradient_accumulation_steps=base_args.gradient_accumulation_steps,
        warmup_ratio=base_args.warmup_ratio,
        logging_steps=base_args.logging_steps,
        save_steps=base_args.save_steps,
        save_total_limit=base_args.save_total_limit,
        seed=base_args.seed,
        report_to=base_args.report_to,
        bf16=base_args.bf16,
        fp16=base_args.fp16,
        gradient_checkpointing=base_args.gradient_checkpointing,
        deepspeed=base_args.deepspeed,
        max_completion_length=rl_cfg.get("max_completion_length", 512),
        num_generations=rl_cfg.get("num_generations", 8),
        num_iterations=rl_cfg.get("num_iterations", 1),
        beta=rl_cfg.get("beta", 0.02),
        epsilon=rl_cfg.get("epsilon", 0.2),
        temperature=rl_cfg.get("temperature", 1.0),
        top_p=rl_cfg.get("top_p", 1.0),
        top_k=rl_cfg.get("top_k"),
        min_p=rl_cfg.get("min_p"),
        repetition_penalty=rl_cfg.get("repetition_penalty", 1.0),
        max_prompt_length=data_cfg.get("max_length", 2048),
        log_completions=rl_cfg.get("log_completions", False),
        reward_weights=weights,
        scale_rewards=rl_cfg.get("scale_rewards", True),
        loss_type=loss_type,
        importance_sampling_level=isl,
        mask_truncated_completions=rl_cfg.get("mask_truncated_completions", False),
        use_vllm=use_vllm,
        vllm_mode=rl_cfg.get("vllm_mode", "colocate"),
        vllm_gpu_memory_utilization=rl_cfg.get("vllm_gpu_memory_utilization", 0.5),
        vllm_tensor_parallel_size=rl_cfg.get("vllm_tensor_parallel_size", 1),
    )
    args = build_config(GRPOConfig, grpo_kwargs, "grpo")

    trainer_cls = GRPOTrainer
    if rl_cfg.get("online_filtering"):
        filtered_cls = _build_online_filter_trainer(GRPOTrainer, args.num_generations)
        if filtered_cls is None:
            print(
                "[mfschat][grpo] 当前 trl 版本不支持 _generate_and_score_completions，"
                "online_filtering 自动关闭"
            )
        else:
            trainer_cls = filtered_cls
            print("[mfschat][grpo] DAPO 在线组过滤已启用")

    trainer = trainer_cls(
        model=model,
        reward_funcs=adapters,
        args=args,
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
        **maybe_muon_optimizers(model, train_cfg),
    )
    trainer.train()
    trainer.save_model(cfg.output_dir)
    print(f"[mfschat][grpo] 完成，模型已保存到 {cfg.output_dir}")
