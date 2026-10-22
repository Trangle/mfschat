"""TIM 探针：量化训练器与采样器之间的分布漂移。

背景（arXiv:2609.20807）：RL 对训练-推理不一致（TIM）的敏感来自
drift 的逐步累积。换采样精度/量化/引擎之前，先用本探针量一量：
同一批文本在"训练器配置"与"采样器配置"下逐 token 的 logprob 差异
与 KL——差异越大，越需要 IS 校正 / score centering / 更频繁同步。

用法（CLI）：mfschat tim-probe -m <model> --texts prompts.txt \
    --trainer-dtype bfloat16 --sampler-dtype float16 [--sampler-quant int8]
"""

from __future__ import annotations

from typing import Any


def _load(model_id: str, dtype: str, quant: str | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if quant:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=quant == "int8",
            load_in_4bit=quant == "int4",
        )
    else:
        kwargs["dtype"] = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }.get(dtype, "auto")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return model, tok


def _per_token_stats(model, tok, texts: list[str]):
    """逐文本算 (真实下一 token 的 logp 序列, 每位置全分布 logp)。"""
    import torch

    out = []
    with torch.no_grad():
        for text in texts:
            ids = tok(text, return_tensors="pt")["input_ids"]
            logits = model(input_ids=ids).logits[0].float()
            logp = torch.log_softmax(logits, dim=-1)
            realized = logp[:-1].gather(-1, ids[0, 1:].unsqueeze(-1)).squeeze(-1)
            out.append((realized, logp[:-1]))
    return out


def measure_tim(
    model_id: str,
    texts: list[str],
    trainer_dtype: str = "bfloat16",
    sampler_dtype: str = "float16",
    sampler_quant: str | None = None,
) -> dict[str, float]:
    """同一模型两种配置的逐 token 漂移：mean|Δlogp| / KL(trainer||sampler)。"""

    if not texts:
        raise ValueError("texts 为空")
    t_model, tok = _load(model_id, trainer_dtype, None)
    t_stats = _per_token_stats(t_model, tok, texts)
    del t_model
    s_model, _ = _load(model_id, sampler_dtype, sampler_quant)
    s_stats = _per_token_stats(s_model, tok, texts)
    del s_model

    abs_diffs, kls = [], []
    for (t_real, t_logp), (s_real, s_logp) in zip(t_stats, s_stats, strict=False):
        n = min(len(t_real), len(s_real))
        if n == 0:
            continue
        abs_diffs.extend((t_real[:n] - s_real[:n]).abs().tolist())
        p = t_logp[:n].exp()
        kls.extend((p * (t_logp[:n] - s_logp[:n])).sum(-1).tolist())
    if not abs_diffs:
        raise ValueError("文本太短，无法计算逐 token 漂移")
    return {
        "n_tokens": float(len(abs_diffs)),
        "mean_abs_dlogp": sum(abs_diffs) / len(abs_diffs),
        "max_abs_dlogp": max(abs_diffs),
        "mean_kl_per_token": sum(kls) / len(kls),
    }


__all__ = ["measure_tim"]
