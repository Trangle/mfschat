"""Reasoning SFT stage（rsft）：给决策模型装上"先想后答"的能力。

RLCD2 的前提阶段：rlcd2 的奖励要比较 p0（不思考的直接分布）与
p1（给定 reasoning trace 后的分布），p1 只有在模型会产出 trace、
且 trace 后接 Answer 标记读出时才存在。本 stage 用带 trace 的
监督数据把这个行为训出来，产物作为 rlcd2 的 policy 起点与冻结
参考模型（p0/p1 双读出的载体）。

数据（两种来源，混用可）：
1. 通用 reasoning 语料：openai_messages 格式（messages 里 assistant
   已含推理文本）——原样走 SFT（蒸馏语料的常态）。
2. decision 格式带 trace：{"state", "questions": [{..., "answer",
   "trace"}]}（trace 也可放在 question 的 "rationale" 键，或样本级
   meta "traces": {question_name: trace}）。每题合成一轮对话：
   user = rlcd_prompt(context, options)（与 rlcd/rlcd2 采样、serve
   think 读出同一渲染），assistant = trace + "\\nAnswer: <字母>"，
   与 serve.decide.think_probs 的读出口径（marker 后字母分布）对齐。
   无 trace 的题跳过并计数打印——没有 trace 就没有 p1，硬凑无意义。

实现：复用 sft stage 的同一套基础设施（_common.tokenize_sft_example
的精确切分 labels mask、_common.causal_lm_collator 的保留 labels
变长 padding、build_training_args、train_with_resume），不另起训练栈。

cfg.extra 参数（-> 默认值）：
    rsft.marker: str -> "Answer:"（与 rlcd stage 的读出标记一致）
    data.format: openai_messages | decision | auto -> auto
    data.max_length: int -> 4096
    其余 model/lora/train/parallel 段与 sft 相同（train.lr 默认 1e-4）。
"""

from __future__ import annotations

import string

from ._common import (
    build_training_args,
    causal_lm_collator,
    load_causal_lm,
    load_samples,
    load_tokenizer,
    maybe_apply_lora,
    maybe_muon_optimizers,
    msgs_to_dicts,
    section,
    tokenize_sft_example,
    train_with_resume,
)
from .base import StageConfig, register_stage
from .rlcd import rlcd_prompt

_LETTERS = string.ascii_uppercase


def _question_trace(sample, q: dict) -> str | None:
    """按优先级取一题的 trace：question.trace/rationale -> 样本级 traces 映射。"""
    for key in ("trace", "rationale"):
        v = q.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    traces = sample.meta.get("traces")
    if isinstance(traces, dict):
        v = traces.get(q.get("name"))
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def reasoning_messages(samples, marker: str = "Answer:") -> tuple[list[list[dict]], dict]:
    """Sample 列表 -> SFT 对话（msg dicts 列表），返回 (conversations, stats)。

    - 带 messages 的样本：原样透传（msgs_to_dicts）；
    - decision 样本：逐题合成 user/assistant 一轮对话（需 trace + answer）。
    """
    from .decision import question_options

    convs: list[list[dict]] = []
    stats = {"passthrough": 0, "synthesized": 0, "skipped_no_trace": 0}
    for s in samples:
        if s.messages:
            convs.append(msgs_to_dicts(s.messages))
            stats["passthrough"] += 1
            continue
        state = s.prompt or ""
        for q in s.meta.get("questions") or []:
            options, target, _ = question_options(q)
            if target is None or not (2 <= len(options) <= 26):
                continue
            trace = _question_trace(s, q)
            if trace is None:
                stats["skipped_no_trace"] += 1
                continue
            suffix = q.get("prompt", f"\n{q['name']}: ")
            prompt = rlcd_prompt(state + suffix, options)
            answer = f"{marker} {_LETTERS[target]}"
            convs.append(
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": f"{trace}\n{answer}"},
                ]
            )
            stats["synthesized"] += 1
    return convs, stats


@register_stage("rsft")
def run(cfg: StageConfig) -> None:
    from datasets import Dataset
    from transformers import Trainer

    data_cfg = section(cfg, "data")
    model_cfg = section(cfg, "model")
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 1e-4)
    train_cfg.setdefault("epochs", 1)
    rsft_cfg = section(cfg, "rsft")
    marker = str(rsft_cfg.get("marker", "Answer:"))

    samples = load_samples(cfg)
    convs, stats = reasoning_messages(samples, marker)
    if not convs:
        raise ValueError(
            "无有效 reasoning 样本（messages 样本为空且 decision 题全部缺 trace）"
        )
    print(
        f"[mfschat][rsft] 对话 {len(convs)} 条：透传 {stats['passthrough']}、"
        f"合成 {stats['synthesized']}、无 trace 跳过 {stats['skipped_no_trace']}"
    )

    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    max_length = int(data_cfg.get("max_length", 4096))
    examples = []
    for c in convs:
        ex = tokenize_sft_example(c, tokenizer, max_length)
        if ex:
            examples.append(ex)
    if not examples:
        raise ValueError("tokenize 后无有效样本")
    print(f"[mfschat][rsft] tokenized: {len(examples)}")

    model = load_causal_lm(
        cfg.model_name_or_path, model_cfg, section(cfg, "parallel"), cfg=cfg, train_cfg=train_cfg
    )
    model = maybe_apply_lora(model, cfg)
    args = build_training_args(cfg, train_cfg)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(examples),
        data_collator=causal_lm_collator(tokenizer),
        processing_class=tokenizer,
        **maybe_muon_optimizers(model, train_cfg),
    )
    train_with_resume(trainer, cfg, train_cfg)
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"[mfschat][rsft] 完成，模型已保存到 {cfg.output_dir}")


__all__ = ["reasoning_messages", "run"]
