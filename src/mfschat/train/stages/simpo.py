"""SimPO stage：单模型偏好优化，无需 reference model。

论文：SimPO: Simple Preference Optimization with a Reference-Free Reward
（arXiv 2405.14734）。reward = β * 平均 logp（长度归一化），
loss = -log σ(β*lp_chosen - β*lp_rejected - γ)。

配置段 simpo: {beta: 2.0, gamma: 1.0}。
"""

from __future__ import annotations

from ._common import (
    build_training_args,
    dpo_rows,
    load_causal_lm,
    load_tokenizer,
    maybe_apply_lora,
    maybe_muon_optimizers,
    read_records,
    samples_from_records,
    section,
    train_with_resume,
)
from ._pref import masked_mean_logps, pref_collator, tokenize_pref_pair
from .base import StageConfig, register_stage


@register_stage("simpo")
def run(cfg: StageConfig) -> None:
    from torch.utils.data import Dataset as TorchDataset
    from transformers import Trainer, TrainingArguments

    data_cfg = section(cfg, "data")
    model_cfg = section(cfg, "model")
    simpo_cfg = section(cfg, "simpo")
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 8e-6)
    train_cfg.setdefault("epochs", 1)

    beta: float = float(simpo_cfg.get("beta", 2.0))
    gamma: float = float(simpo_cfg.get("gamma", 1.0))
    max_length: int = int(data_cfg.get("max_length", 4096))

    records = read_records(cfg.data_files)
    samples = samples_from_records(records, data_cfg.get("format", "auto"))
    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    rows = dpo_rows(samples, tokenizer)
    if not rows:
        raise ValueError("无有效 SimPO 样本（需要 chosen/rejected 对）")
    print(f"[mfschat][simpo] 样本数: {len(rows)}，beta={beta} gamma={gamma}")

    feats = [
        tokenize_pref_pair(
            tokenizer, r["prompt"], r["chosen"], r["rejected"], max_length=max_length
        )
        for r in rows
    ]

    model = load_causal_lm(cfg.model_name_or_path, model_cfg, section(cfg, "parallel"))
    model = maybe_apply_lora(model, cfg)
    base_args = build_training_args(cfg, train_cfg)

    args = TrainingArguments(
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
        remove_unused_columns=False,
    )

    class _ListDataset(TorchDataset):
        def __init__(self, feats):
            self.feats = feats

        def __len__(self):
            return len(self.feats)

        def __getitem__(self, i):
            return self.feats[i]

    class SimPOTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            import torch.nn.functional as F

            out_c = model(
                input_ids=inputs["chosen_input_ids"],
                attention_mask=inputs["chosen_attention_mask"],
            )
            out_r = model(
                input_ids=inputs["rejected_input_ids"],
                attention_mask=inputs["rejected_attention_mask"],
            )
            lp_c = masked_mean_logps(out_c.logits, inputs["chosen_labels"])
            lp_r = masked_mean_logps(out_r.logits, inputs["rejected_labels"])
            logits = beta * (lp_c - lp_r) - gamma
            loss = -F.logsigmoid(logits).mean()
            self._last_metrics = {
                "acc": (logits > 0).float().mean().detach(),
                "margin": (lp_c - lp_r).mean().detach(),
            }
            return (loss, None) if return_outputs else loss

        def log(self, logs, *a, **kw):
            if getattr(self, "_last_metrics", None):
                logs.update({f"simpo_{k}": v.item() for k, v in self._last_metrics.items()})
            return super().log(logs, *a, **kw)

    trainer = SimPOTrainer(
        model=model,
        args=args,
        train_dataset=_ListDataset(feats),
        data_collator=pref_collator,
        **maybe_muon_optimizers(model, train_cfg),
    )
    train_with_resume(trainer, cfg, train_cfg)
    trainer.save_model(cfg.output_dir)
    print(f"[mfschat][simpo] 完成，模型已保存到 {cfg.output_dir}")
