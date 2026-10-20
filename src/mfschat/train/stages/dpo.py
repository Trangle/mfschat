"""DPO stage：TRL DPOTrainer + SyncRefModelCallback.

SyncRefModelCallback 借鉴旧项目（model-fs-chat train/rlft/dpo）思想：
训练过程中定时把 policy 权重复制到 ref model，防止 ref 过时导致
KL 约束漂移。ZeRO-3 下参数分片、直接拷贝不可靠，此时自动降级为
TRL 原生 ref_model_sync_steps。

cfg.extra 参数（-> 默认值）：
    model.*: 同 sft（dtype / attn_implementation / trust_remote_code）
    data.format: auto | dpo_pairwise -> auto
    data.max_length: int -> 4096
    dpo.beta: float -> 0.1
    dpo.loss_type: str | list[str] -> sigmoid（TRL 1.15 DPOTrainer 支持 15 种，
        可组合：sigmoid / hinge / ipo / exo_pair / nca_pair / robust /
        bco_pair / sppo_hard / aot / aot_unpaired / apo_zero / apo_down /
        discopop / sft / sigmoid_norm；TRL 已移除 PPOTrainer，在线 RL 走 rloo/grpo）
    dpo.loss_weights: list[float] | None -> None（多 loss 组合权重，与 loss_type 对齐）
    dpo.sync_ref_steps: int -> 500（<=0 则关闭回调同步）
    dpo.precompute_ref_log_probs: bool -> False
    lora.*: 同 sft（DPO 同样支持 LoRA）
    train.*: 同 sft（lr 默认 5e-7，epochs 默认 1）
    parallel.*: 同 sft（DPO 建议 zero_stage=3，policy+ref 双模型）
"""

from __future__ import annotations

from ._common import (
    build_config,
    build_training_args,
    dpo_rows,
    load_causal_lm,
    load_tokenizer,
    maybe_apply_lora,
    read_records,
    samples_from_records,
    section,
    train_with_resume,
)
from .base import StageConfig, register_stage

try:
    from transformers import TrainerCallback as _TrainerCallback
except Exception:  # 无 transformers 的环境（如纯逻辑单测）退回 object
    _TrainerCallback = object  # type: ignore[assignment,misc]


class SyncRefModelCallback(_TrainerCallback):
    """定时同步 policy -> ref model 权重.

    用法：cb = SyncRefModelCallback(sync_steps=500);
         trainer.add_callback(cb); cb.bind(trainer.model, trainer.ref_model, zero_stage)
    transformers 5.x 的 CallbackHandler 会直接调全部 on_* 事件方法，
    必须继承 TrainerCallback（自带 no-op 实现），鸭子类型对象会 AttributeError。
    """

    def __init__(self, sync_steps: int = 500):
        self.sync_steps = sync_steps
        self._policy = None
        self._ref = None
        self._zero_stage = 0
        self._warned = False

    def bind(self, policy, ref_model, zero_stage: int = 0) -> None:
        self._policy, self._ref = policy, ref_model
        self._zero_stage = zero_stage

    def _params(self, model):
        # 兼容 deepspeed 包裹：尽量拿到原始 nn.Module
        m = model
        for attr in ("module",):
            if hasattr(m, attr):
                m = getattr(m, attr)
        return m

    def on_step_end(self, args, state, control, **kwargs):
        if self.sync_steps <= 0 or self._policy is None or self._ref is None:
            return
        step = state.global_step
        if step == 0 or step % self.sync_steps != 0:
            return
        if self._zero_stage == 3 and not self._warned:
            print("[mfschat][dpo] ZeRO-3 下跳过权重拷贝同步，请用 TRL 原生 ref_model_sync_steps")
            self._warned = True
            return
        if self._zero_stage == 3:
            return
        import torch

        policy = self._params(self._policy)
        ref = self._params(self._ref)
        ref_state = dict(ref.named_parameters())
        copied = 0
        with torch.no_grad():
            for name, p in policy.named_parameters():
                r = ref_state.get(name)
                if r is not None and r.shape == p.shape:
                    r.data.copy_(p.data)
                    copied += 1
        print(f"[mfschat][dpo] step={step} 已同步 {copied} 个参数 policy -> ref model")


@register_stage("dpo")
def run(cfg: StageConfig) -> None:
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    data_cfg = section(cfg, "data")
    model_cfg = section(cfg, "model")
    dpo_cfg = section(cfg, "dpo")
    parallel_cfg = section(cfg, "parallel")
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 5e-7)
    train_cfg.setdefault("epochs", 1)

    records = read_records(cfg.data_files)
    samples = samples_from_records(records, data_cfg.get("format", "auto"))

    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    rows = dpo_rows(samples, tokenizer)
    if not rows:
        raise ValueError("无有效 DPO 偏好对（需要 chosen 与 rejected 均非空）")
    print(f"[mfschat][dpo] 偏好对数: {len(rows)}")

    model = load_causal_lm(cfg.model_name_or_path, model_cfg, section(cfg, "parallel"))
    model = maybe_apply_lora(model, cfg)

    base_args = build_training_args(cfg, train_cfg)
    loss_type = dpo_cfg.get("loss_type", "sigmoid")
    if isinstance(loss_type, str):
        loss_type = [loss_type]
    dpo_kwargs = dict(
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
        beta=dpo_cfg.get("beta", 0.1),
        loss_type=loss_type,
        loss_weights=dpo_cfg.get("loss_weights"),
        max_length=data_cfg.get("max_length", 4096),
        precompute_ref_log_probs=dpo_cfg.get("precompute_ref_log_probs", False),
        ref_model_sync_steps=dpo_cfg.get("ref_model_sync_steps", 0),
    )
    args = build_config(DPOConfig, dpo_kwargs, "dpo")

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # TRL 自动从 policy 复制初始化
        args=args,
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
    )
    sync_steps = dpo_cfg.get("sync_ref_steps", 500)
    cb = SyncRefModelCallback(sync_steps=sync_steps)
    trainer.add_callback(cb)
    cb.bind(
        trainer.model,
        getattr(trainer, "ref_model", None),
        zero_stage=parallel_cfg.get("zero_stage", 2),
    )

    train_with_resume(trainer, cfg, train_cfg)
    trainer.save_model(cfg.output_dir)
    print(f"[mfschat][dpo] 完成，模型已保存到 {cfg.output_dir}")
