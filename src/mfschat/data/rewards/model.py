"""基于 HF reward model 的打分（sequence-classification 单 logit）.

注册名：
- hf_reward_model

transformers 全部函数内懒导入；模型只在首次调用时加载并缓存。
输入拼接：prompt + completion；若 tokenizer 有 chat template 则用模板渲染。
"""

from __future__ import annotations

from typing import Any

from .base import register_reward

_CACHE: dict[str, Any] = {}


def _load_rm(model_name_or_path: str, device: str | None, dtype: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    key = f"{model_name_or_path}|{device}|{dtype}"
    if key in _CACHE:
        return _CACHE[key]
    if device is None or device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }.get(dtype, torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path, torch_dtype=torch_dtype, trust_remote_code=True
        )
        .to(device)
        .eval()
    )
    _CACHE[key] = (tokenizer, model, device)
    return _CACHE[key]


def _render(tokenizer, prompt: str, completion: str, max_length: int) -> str:
    chat_template = getattr(tokenizer, "chat_template", None)
    if chat_template:
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}],
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            pass
    text = f"{prompt}\n{completion}"
    return text


@register_reward("hf_reward_model")
def hf_reward_model(
    prompts: list[str],
    completions: list[str],
    model_name_or_path: str | None = None,
    batch_size: int = 8,
    max_length: int = 2048,
    device: str | None = "auto",
    dtype: str = "float16",
    **kwargs,
) -> dict[str, list[float]]:
    """HF RM 打分：返回序列分类头的原始 logit（越高越好）.

    kwargs:
        model_name_or_path: RM 模型路径/HF id（必填）
        batch_size: 打分 batch（默认 8）
        max_length: 截断长度（默认 2048）
        device: auto/cuda/cpu（默认 auto）
        dtype: float32/float16/bfloat16（默认 float16）
    """
    if not model_name_or_path:
        raise ValueError("hf_reward_model 需要 kwargs['model_name_or_path'] 指定 RM 模型")
    import torch

    tokenizer, model, dev = _load_rm(model_name_or_path, device, dtype)
    texts = [_render(tokenizer, p, c, max_length) for p, c in zip(prompts, completions)]
    scores: list[float] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(dev)
            logits = model(**enc).logits
            # 取最后一个有效 token 的 logit（兼容 single-logit 与 multi-logit 头）
            if logits.dim() == 2 and logits.size(-1) > 1:
                vals = logits[:, -1]
            else:
                vals = logits.squeeze(-1)
            scores.extend(float(v) for v in vals.detach().float().cpu().tolist())
    return {"rm": scores}


def clear_rm_cache() -> None:
    """清空 RM 模型缓存（释放显存用）."""
    _CACHE.clear()
