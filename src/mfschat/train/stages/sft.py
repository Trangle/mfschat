"""SFT stage：transformers Trainer + DataCollatorForLanguageModeling.

labels mask：优先用 mfschat.data.pipelines.TextPipeline（另一 agent 并行开发，
duck-typing 探测），不可用则用 _common.tokenize_sft_example 精确切分法。

cfg.extra 参数（-> 默认值）：
    model.dtype: bfloat16 | float16 | float32 -> bfloat16
    model.attn_implementation: auto | sdpa | flash_attention_2 | eager -> auto
        （auto 由 transformers 选择；指定值失败自动降级 sdpa -> eager）
    model.trust_remote_code: bool -> True
    data.format: auto | sharegpt | alpaca | openai_messages | pretrain_text -> auto
    data.max_length: int -> 4096
    data.packing: bool -> False
    lora.finetuning_type: full | lora | qlora | dora | rslora | pissa | freeze -> full
        （非 full 时调用 mfschat.train.lora.init_adapter(model, lora_cfg)）
    lora.lora_rank / lora_alpha / lora_dropout / lora_target / use_unsloth
        -> 由 mfschat.train.lora 模块解释
    train.lr -> 2e-4 | train.epochs -> 3 | train.batch_size -> 2
    train.grad_accum -> 8 | train.warmup_ratio -> 0.03
    train.logging_steps -> 10 | train.save_steps -> 500
    train.gradient_checkpointing -> False | train.seed -> 42
    train.report_to: none | tensorboard | wandb -> none
    train.optim: adamw_torch | muon -> adamw_torch
        （muon 时矩阵参数用 Muon 大 lr=muon_lr（默认 lr*100），其余走 AdamW）
    parallel.backend: deepspeed | none -> deepspeed
    parallel.zero_stage: 1 | 2 | 3 -> 2
    parallel.cpu_offload: bool -> False
"""

from __future__ import annotations

from ._common import (
    build_training_args,
    load_causal_lm,
    load_tokenizer,
    maybe_apply_lora,
    maybe_muon_optimizers,
    msgs_to_dicts,
    pack_tokenized,
    read_records,
    samples_from_records,
    section,
    tokenize_sft_example,
)
from .base import StageConfig, register_stage


def _tokenize_samples(samples, tokenizer, max_length: int) -> list[dict]:
    # 优先用数据管道层的 TextPipeline（并行开发中，duck-typing 探测）
    try:
        from mfschat.data.pipelines import TextPipeline  # type: ignore

        pipe = TextPipeline(tokenizer, max_length=max_length)
        for meth in ("encode_with_labels_mask", "encode_for_sft", "encode"):
            if hasattr(pipe, meth):
                out = [getattr(pipe, meth)(s) for s in samples]
                return [e for e in out if e]
    except (ImportError, AttributeError, TypeError):
        pass
    out = []
    for s in samples:
        ex = tokenize_sft_example(msgs_to_dicts(s.messages), tokenizer, max_length)
        if ex:
            out.append(ex)
    return out


@register_stage("sft")
def run(cfg: StageConfig) -> None:
    from datasets import Dataset
    from transformers import DataCollatorForLanguageModeling, Trainer

    data_cfg = section(cfg, "data")
    model_cfg = section(cfg, "model")
    train_cfg = section(cfg, "train")

    records = read_records(cfg.data_files)
    samples = samples_from_records(records, data_cfg.get("format", "auto"))
    if not samples:
        raise ValueError("无有效 SFT 样本")

    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    examples = _tokenize_samples(samples, tokenizer, data_cfg.get("max_length", 4096))
    if not examples:
        raise ValueError("tokenize 后无有效样本（可能全被截断/为空）")
    if data_cfg.get("packing"):
        examples = pack_tokenized(examples, data_cfg.get("max_length", 4096))
    print(f"[mfschat][sft] 样本数: {len(samples)} -> tokenized: {len(examples)}")

    model = load_causal_lm(cfg.model_name_or_path, model_cfg)
    model = maybe_apply_lora(model, cfg)

    args = build_training_args(cfg, train_cfg)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(examples),
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        processing_class=tokenizer,
        **maybe_muon_optimizers(model, train_cfg),
    )
    trainer.train()
    trainer.save_model(cfg.output_dir)
    print(f"[mfschat][sft] 完成，模型已保存到 {cfg.output_dir}")
