"""Decision 训练：System One 决策微调（决策 SFT + 决策 DPO）。

数据格式 decision：{"state", "questions": [{name, type, options/scale,
answer, rejected?}]}。每道题展开为一组选项序列，用因果 LM 的续写
logprob 打分（与 serve.decide 完全同一打分方式）：
- SFT loss：选项 logprob 的交叉熵（目标=正确选项）
- DPO loss：-log σ(β·(lp_chosen - lp_rejected))，question 带 rejected 时生效
配置段 decision: {beta: 0.1}。
"""

from __future__ import annotations

from ._common import (
    ListDataset,
    build_training_args,
    load_causal_lm,
    load_samples,
    load_tokenizer,
    maybe_apply_lora,
    maybe_muon_optimizers,
    section,
    train_with_resume,
)
from .base import StageConfig, register_stage


def question_options(q: dict) -> tuple[list[str], int | None, int | None]:
    """question -> (options, target_idx, rejected_idx)。

    - choice: options 原样；answer 可为选项文本或下标
    - noul:   options = [yes, no]；answer 为 bool
    - score:  options = [" v" for v in scale]；answer 为量表值
    """
    qtype = q.get("type", "choice")
    if qtype == "choice":
        options = [str(o) for o in q["options"]]
    elif qtype == "noul":
        options = [str(q.get("yes", " Yes")), str(q.get("no", " No"))]
    elif qtype == "score":
        options = [f" {v}" for v in q.get("scale", [1, 2, 3, 4, 5])]
    else:
        raise ValueError(f"未知 question type: {qtype!r}")

    target = None
    ans = q.get("answer")
    if ans is not None:
        if qtype == "noul":
            target = 0 if bool(ans) else 1
        elif qtype == "score":
            # score 的整数答案是量表值，不是下标
            text = f" {ans}"
            if text in options:
                target = options.index(text)
        elif isinstance(ans, int) and not isinstance(ans, bool) and 0 <= ans < len(options):
            target = ans
        else:
            text = str(ans)
            if text in options:
                target = options.index(text)
    rejected = None
    rej = q.get("rejected")
    if rej is not None:
        text = str(rej) if qtype != "score" else f" {rej}"
        if text in options:
            rejected = options.index(text)
    return options, target, rejected


def decision_items(samples) -> list[dict]:
    """Sample 列表 -> 训练项 [{context, options, target, rejected}]。"""
    items = []
    for s in samples:
        state = s.prompt or ""
        for q in s.meta.get("questions") or []:
            options, target, rejected = question_options(q)
            if target is None:
                continue
            suffix = q.get("prompt", f"\n{q['name']}: ")
            items.append(
                {
                    "context": state + suffix,
                    "options": options,
                    "target": target,
                    "rejected": rejected,
                }
            )
    return items


class _DecisionCollator:
    """decision collator 的可 pickle 实现（理由同 _common.CausalLmCollator）。"""

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict]) -> dict:
        import torch

        flat, groups = [], []
        for b in batch:
            groups.append((len(flat), len(b["seqs"]), b["target"], b["rejected"]))
            flat.extend(b["seqs"])
        maxlen = max(len(s["input_ids"]) for s in flat)
        pad_id = self.pad_token_id
        input_ids, attn = [], []
        for s in flat:
            ids = s["input_ids"]
            input_ids.append([pad_id] * (maxlen - len(ids)) + ids)
            attn.append([0] * (maxlen - len(ids)) + [1] * len(ids))
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "opt_lens": torch.tensor([s["opt_len"] for s in flat], dtype=torch.long),
            "seq_lens": torch.tensor([len(s["input_ids"]) for s in flat], dtype=torch.long),
            "groups": groups,
        }


@register_stage("decision")
def run(cfg: StageConfig) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import Trainer

    train_cfg = section(cfg, "train")
    dec_cfg = section(cfg, "decision")
    beta = float(dec_cfg.get("beta", 0.1))
    # 评分规则目标（内部称 RLCD2）：单规则名或 {规则: 权重} 复合；默认 log（=CE）
    rule_spec = dec_cfg.get("rules") or dec_cfg.get("rule", "log")

    samples = load_samples(cfg)
    items = decision_items(samples)
    if not items:
        raise ValueError("无有效决策样本（questions 需带 answer）")
    print(f"[mfschat][decision] 决策题数: {len(items)}，beta={beta}，rule={rule_spec}")

    tokenizer = load_tokenizer(cfg.model_name_or_path, section(cfg, "model"))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 每项展开为 len(options) 条序列：full = context + option
    # 序列构造与 serve.decide 共用 build_option_sequences，保证训推口径一致
    from mfschat.serve.decide import build_option_sequences

    feats = []
    for it in items:
        built = build_option_sequences(tokenizer, it["context"], it["options"])
        seqs = [{"input_ids": ids, "opt_len": olen} for ids, olen in built]
        feats.append({"seqs": seqs, "target": it["target"], "rejected": it["rejected"]})

    collator = _DecisionCollator(tokenizer.pad_token_id)
    model = load_causal_lm(
        cfg.model_name_or_path,
        section(cfg, "model"),
        section(cfg, "parallel"),
        cfg=cfg,
        train_cfg=train_cfg,
    )
    model = maybe_apply_lora(model, cfg)
    args = build_training_args(cfg, train_cfg)
    args.remove_unused_columns = False

    class DecisionTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):  # noqa: ANN001
            groups = inputs.pop("groups")
            opt_lens = inputs.pop("opt_lens")
            seq_lens = inputs.pop("seq_lens")
            out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            logp = torch.log_softmax(out.logits.float(), dim=-1)
            maxlen = inputs["input_ids"].size(1)
            # 每条序列的续写 logprob 之和
            seq_lp = []
            for i in range(inputs["input_ids"].size(0)):
                start = maxlen - int(seq_lens[i])
                total = None
                ids = inputs["input_ids"][i]
                for j in range(int(seq_lens[i]) - int(opt_lens[i]), int(seq_lens[i])):
                    pos = start + j - 1
                    term = logp[i, pos, ids[start + j]]
                    total = term if total is None else total + term
                seq_lp.append(total)
            seq_lp_t = torch.stack(seq_lp)
            losses = []
            for gstart, gcount, target, rejected in groups:
                lp = seq_lp_t[gstart : gstart + gcount]
                if rejected is not None:
                    losses.append(-F.logsigmoid(beta * (lp[target] - lp[rejected])))
                else:
                    from mfschat.train.scoring_rules import scoring_rule_loss

                    losses.append(scoring_rule_loss(lp, target, rule_spec))
            loss = torch.stack(losses).mean()
            return (loss, None) if return_outputs else loss

    trainer = DecisionTrainer(
        model=model,
        args=args,
        train_dataset=ListDataset(feats),
        data_collator=collator,
        **maybe_muon_optimizers(model, train_cfg),
    )
    train_with_resume(trainer, cfg, train_cfg)
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    if dec_cfg.get("calibrate"):
        # 校准闭环：训练后在训练题上拟合温度，存 calibration.json
        # （serve 侧 Decider 会自动加载，decide 输出的概率即校准后概率）
        import json as _json
        import os as _os

        from mfschat.serve.decide import Decider
        from mfschat.train.scoring_rules import fit_temperature

        decider = Decider.from_model_tokenizer(model, tokenizer)
        lp_list = [decider.option_logprobs(it["context"], it["options"]) for it in items]
        tgt_list = [it["target"] for it in items]
        temp, ece0, ece1 = fit_temperature(lp_list, tgt_list)
        cal = {"temperature": temp, "ece_before": ece0, "ece_after": ece1}
        with open(_os.path.join(cfg.output_dir, "calibration.json"), "w", encoding="utf-8") as f:
            _json.dump(cal, f, ensure_ascii=False, indent=2)
        print(f"[mfschat][decision] 温度校准: T={temp:.3f}，ECE {ece0:.4f} -> {ece1:.4f}")
    print(f"[mfschat][decision] 完成，模型已保存到 {cfg.output_dir}")


__all__ = ["decision_items", "question_options", "run"]
