"""ORPO / SimPO 共享：偏好对 tokenize、collate、序列平均 logp。

两个 stage 都是单模型偏好 loss（无 reference model），与 DPO 共用 dpo_rows
行格式 {prompt, chosen, rejected}。torch 只在函数内导入，本模块裸 import 安全。
"""

from __future__ import annotations

from typing import Any


def tokenize_pref_pair(
    tokenizer,
    prompt: str,
    chosen: str,
    rejected: str,
    max_length: int = 4096,
) -> dict[str, list[int]]:
    """把 (prompt, chosen/rejected) 编成模型输入。

    返回 chosen_input_ids / chosen_attention_mask / chosen_labels 等 6 个字段；
    labels 在 prompt 段为 -100，只在 response 段保留 token id（NLL/avg-logp 只算 response）。
    """
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids

    def _one(response: str) -> dict[str, list[int]]:
        resp_ids = tokenizer(response, add_special_tokens=False).input_ids
        input_ids = (bos + prompt_ids + resp_ids + eos)[:max_length]
        prompt_len = min(len(bos) + len(prompt_ids), len(input_ids))
        labels = [-100] * prompt_len + input_ids[prompt_len:]
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    out: dict[str, list[int]] = {}
    for name, resp in (("chosen", chosen), ("rejected", rejected)):
        for k, v in _one(resp).items():
            out[f"{name}_{k}"] = v
    return out


def pref_collator(features: list[dict[str, Any]]):
    """把 tokenize_pref_pair 的产物 pad 成 batch（torch 懒导入）。"""
    import torch

    batch: dict[str, Any] = {}
    pad_id = 0
    for key in (
        "chosen_input_ids",
        "chosen_attention_mask",
        "chosen_labels",
        "rejected_input_ids",
        "rejected_attention_mask",
        "rejected_labels",
    ):
        seqs = [f[key] for f in features]
        maxlen = max(len(s) for s in seqs)
        pad_value = -100 if key.endswith("_labels") else (0 if "attention" in key else pad_id)
        batch[key] = torch.tensor(
            [s + [pad_value] * (maxlen - len(s)) for s in seqs], dtype=torch.long
        )
    return batch


def masked_mean_logps(logits, labels):
    """logits [B,T,V], labels [B,T]（-100 为 mask）-> 每条 response 的平均 logp [B]。

    即 SimPO/ORPO 论文里的 (1/|y|) Σ log π(y_t|...)。
    """
    import torch.nn.functional as F

    logp = F.log_softmax(logits.float(), dim=-1)  # [B,T,V]
    token_logp = logp.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)  # [B,T]
    mask = (labels != -100).float()
    denom = mask.sum(dim=-1).clamp(min=1.0)
    return (token_logp * mask).sum(dim=-1) / denom


def log_odds_from_mean_logp(mean_logp):
    """mean_logp [B] -> log odds = log(p/(1-p))，p=exp(mean_logp)。

    数值稳定版：log(p) - log(1-p) = lp - log1p(-exp(lp))，把 lp 裁到 <= -1e-6
    避免 p->1 时 log1p 下溢。
    """
    import torch

    lp = mean_logp.clamp(max=-1e-6)
    return lp - torch.log1p(-torch.exp(lp))
