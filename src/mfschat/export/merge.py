"""LoRA 合并导出：adapter + base -> 完整权重.

思路借鉴旧项目 tools/merge_lora_weight：peft 的 merge_and_unload，
合并后保存为标准 HF 格式，可直接用于 serve / 量化 / GGUF 导出。
peft/transformers 懒导入。
"""

from __future__ import annotations

import os


def merge_lora(
    base_model: str,
    adapter_path: str,
    output_dir: str,
    torch_dtype: str = "bfloat16",
    trust_remote_code: bool = True,
) -> str:
    """合并 LoRA adapter 到 base 模型并保存.

    返回 output_dir. 缺 peft/transformers 时报安装指引。
    """
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise RuntimeError(
            "merge_lora 需要 peft/transformers/torch（核心依赖），请执行：pip install 'mfschat'"
            f"，原始错误：{e}"
        ) from e

    dtype = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
    }.get(torch_dtype, torch.bfloat16)
    print(f"[mfschat] loading base: {base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        trust_remote_code=trust_remote_code,
    )
    print(f"[mfschat] loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)
    print("[mfschat] merging ...")
    model = model.merge_and_unload()

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    try:
        tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=trust_remote_code)
        tok.save_pretrained(output_dir)
    except Exception as e:  # tokenizer 缺失不阻断
        print(f"[mfschat] warn: tokenizer save failed: {e}")
    print(f"[mfschat] merged model saved to {output_dir}")
    return output_dir
