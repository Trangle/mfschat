"""模型合并（model soup）：多个同架构全参模型的权重平均。

适用：同基座不同数据/超参微调出的多个模型，平均后往往泛化更好。
只处理 safetensors 全参权重（LoRA adapter 请先 merge-lora）。
懒导入 torch/safetensors。
"""

from __future__ import annotations

import os


def average_state_dicts(state_dicts: list[dict], weights: list[float] | None = None) -> dict:
    """纯函数：多个 state_dict 加权平均（float32 累加）。"""
    import torch

    if not state_dicts:
        raise ValueError("state_dicts 为空")
    n = len(state_dicts)
    if weights is None:
        weights = [1.0 / n] * n
    if len(weights) != n:
        raise ValueError(f"weights 长度 {len(weights)} != 模型数 {n}")
    total = sum(weights)
    if total <= 0:
        raise ValueError("weights 之和必须为正")
    weights = [w / total for w in weights]

    keys = set(state_dicts[0].keys())
    for sd in state_dicts[1:]:
        if set(sd.keys()) != keys:
            raise ValueError("各模型权重 key 集合不一致（架构不同不能合并）")

    out: dict = {}
    for k in state_dicts[0]:
        acc = None
        for w, sd in zip(weights, state_dicts, strict=True):
            t = sd[k]
            if not t.is_floating_point():
                # 非浮点（如整数 buffer）直接取第一个
                acc = t
                break
            term = t.to(torch.float32) * w
            acc = term if acc is None else acc + term
        if acc is not None and state_dicts[0][k].is_floating_point():
            acc = acc.to(state_dicts[0][k].dtype)
        out[k] = acc
    return out


def soup_models(
    model_paths: list[str],
    output_dir: str,
    weights: list[float] | None = None,
) -> str:
    """把多个 HF 模型目录的权重平均后保存到 output_dir。返回 output_dir。"""
    try:
        from safetensors.torch import load_file, save_file
        from transformers import AutoConfig, AutoTokenizer
    except ImportError as e:
        raise RuntimeError(f"model soup 需要 transformers/safetensors：{e}") from e

    if len(model_paths) < 2:
        raise ValueError("soup 至少需要 2 个模型目录")

    state_dicts = []
    for p in model_paths:
        shards = sorted(
            f for f in os.listdir(p) if f.endswith(".safetensors") and "adapter" not in f
        )
        if not shards:
            raise FileNotFoundError(f"{p} 下无 safetensors 权重")
        sd: dict = {}
        for s in shards:
            sd.update(load_file(os.path.join(p, s)))
        state_dicts.append(sd)
        print(f"[mfschat] loaded {p} ({len(sd)} tensors)")

    merged = average_state_dicts(state_dicts, weights)
    os.makedirs(output_dir, exist_ok=True)
    save_file(merged, os.path.join(output_dir, "model.safetensors"), metadata={"format": "pt"})
    # config/tokenizer 从第一个模型拷贝
    AutoConfig.from_pretrained(model_paths[0]).save_pretrained(output_dir)
    try:
        AutoTokenizer.from_pretrained(model_paths[0]).save_pretrained(output_dir)
    except Exception as e:
        print(f"[mfschat] warn: tokenizer save failed: {e}")
    print(f"[mfschat] soup of {len(model_paths)} models saved to {output_dir}")
    return output_dir
