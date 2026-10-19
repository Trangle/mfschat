"""PT stage：继续预训练（causal LM，packing 可选）.

cfg.extra 参数（-> 默认值）：
    model.*: 同 sft
    data.format: auto | pretrain_text -> auto
        （record: {"text": "..."}；长文档建议先在样本管理层切分）
    data.max_length: int -> 4096
    data.packing: bool -> True（PT 默认开 packing 提升吞吐）
    lora.*: 同 sft（PT 一般全参；LoRA 也可用）
    train.*: 同 sft（lr 默认 5e-5，epochs 默认 1）
    parallel.*: 同 sft（PT 大模型建议 zero_stage=3 或 Megatron 后端）
"""

from __future__ import annotations

from ._common import (
    build_training_args,
    load_causal_lm,
    load_tokenizer,
    maybe_apply_lora,
    pack_tokenized,
    read_records,
    samples_from_records,
    section,
    train_with_resume,
)
from .base import StageConfig, register_stage


def _tokenize_pretrain(samples, tokenizer, max_length: int) -> list[dict]:
    examples = []
    for s in samples:
        text = s.prompt or ""
        if not text.strip():
            continue
        ids = tokenizer(text, truncation=True, max_length=max_length)["input_ids"]
        if len(ids) < 8:
            continue
        examples.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": list(ids)})
    return examples


@register_stage("pt")
def run(cfg: StageConfig) -> None:
    from datasets import Dataset
    from transformers import DataCollatorForLanguageModeling, Trainer

    data_cfg = section(cfg, "data")
    model_cfg = section(cfg, "model")
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 5e-5)
    train_cfg.setdefault("epochs", 1)

    records = read_records(cfg.data_files)
    samples = samples_from_records(records, data_cfg.get("format", "auto"))

    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    max_length = data_cfg.get("max_length", 4096)
    examples = _tokenize_pretrain(samples, tokenizer, max_length)
    if not examples:
        raise ValueError("tokenize 后无有效 PT 样本")
    if data_cfg.get("packing", True):
        examples = pack_tokenized(examples, max_length)
    n_tok = sum(len(e["input_ids"]) for e in examples)
    print(f"[mfschat][pt] 块数: {len(examples)}，token 总数: {n_tok}")

    model = load_causal_lm(cfg.model_name_or_path, model_cfg, section(cfg, "parallel"))
    model = maybe_apply_lora(model, cfg)

    args = build_training_args(cfg, train_cfg)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(examples),
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        processing_class=tokenizer,
    )
    train_with_resume(trainer, cfg, train_cfg)
    trainer.save_model(cfg.output_dir)
    print(f"[mfschat][pt] 完成，模型已保存到 {cfg.output_dir}")
