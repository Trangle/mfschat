"""量化导出：bnb 4bit / AWQ / GPTQ.

- bnb 4bit：transformers + bitsandbytes，加载即量化，直接 save_pretrained。
- AWQ / GPTQ：调各自官方库的量化流程（需校准数据），缺库时给安装命令。
全部懒导入。
"""

from __future__ import annotations

import os
from typing import Any


def export_bnb_4bit(
    model_path: str,
    output_dir: str,
    trust_remote_code: bool = True,
) -> str:
    """4bit 量化导出（bitsandbytes NF4）。返回 output_dir."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as e:
        raise RuntimeError(
            "4bit 量化需要 transformers/bitsandbytes，请执行：pip install bitsandbytes"
            f"，原始错误：{e}"
        ) from e

    qconf = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype="bfloat16",
        bnb_4bit_use_double_quant=True,
    )
    print(f"[mfschat] loading {model_path} in 4bit ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=qconf,
        trust_remote_code=trust_remote_code,
        device_map="auto",
    )
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    try:
        AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        ).save_pretrained(output_dir)
    except Exception as e:
        print(f"[mfschat] warn: tokenizer save failed: {e}")
    print(f"[mfschat] 4bit model saved to {output_dir}")
    return output_dir


def export_awq(
    model_path: str,
    output_dir: str,
    quant_config: dict[str, Any] | None = None,
    calib_data: str | list[str] = "pileval",
) -> str:
    """AWQ 量化导出。需 autoawq（仅支持部分 LLaMA/Qwen 架构）.

    autoawq 0.2.x 实测签名：quantize(tokenizer, quant_config, calib_data)。
    """
    try:
        from awq import AutoAWQForCausalLM
    except ImportError as e:
        raise RuntimeError(
            f"AWQ 量化需要 autoawq，请执行：pip install autoawq，原始错误：{e}"
        ) from e
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise RuntimeError(f"AWQ 量化需要 transformers：{e}") from e

    quant_config = quant_config or {
        "zero_point": True,
        "q_group_size": 128,
        "w_bit": 4,
        "version": "GEMM",
    }
    print(f"[mfschat] AWQ quantizing {model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_pretrained(model_path, safetensors=True, trust_remote_code=True)
    model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_data)
    os.makedirs(output_dir, exist_ok=True)
    model.save_quantized(output_dir)
    try:
        tokenizer.save_pretrained(output_dir)
    except Exception as e:
        print(f"[mfschat] warn: tokenizer save failed: {e}")
    print(f"[mfschat] AWQ model saved to {output_dir}")
    return output_dir


def export_gptq(
    model_path: str,
    output_dir: str,
    bits: int = 4,
    group_size: int = 128,
    calibration: list[str] | str | None = None,
) -> str:
    """GPTQ 量化导出。需 gptqmodel（auto-gptq 的后继，7.6.0 实测 API）.

    :param calibration: 校准文本列表，或每行一条文本的文件路径；
        为 None 时用 gptqmodel 内置默认。
    """
    try:
        from gptqmodel import GPTQModel, QuantizeConfig
    except ImportError as e:
        raise RuntimeError(
            f"GPTQ 量化需要 gptqmodel，请执行：pip install gptqmodel，原始错误：{e}"
        ) from e

    if isinstance(calibration, str):
        with open(calibration, encoding="utf-8") as f:
            calibration = [line.strip() for line in f if line.strip()]

    print(f"[mfschat] GPTQ quantizing {model_path} ({bits}bit) ...")
    qconf = QuantizeConfig(bits=bits, group_size=group_size)
    model = GPTQModel.load(model_path, qconf)
    model.quantize(calibration=calibration)
    os.makedirs(output_dir, exist_ok=True)
    model.save(output_dir)
    print(f"[mfschat] GPTQ model saved to {output_dir}")
    return output_dir


QUANT_METHODS = {
    "bnb-4bit": export_bnb_4bit,
    "awq": export_awq,
    "gptq": export_gptq,
}


def quantize(method: str, model_path: str, output_dir: str, **kwargs: Any) -> str:
    """按方法名分发量化导出。method ∈ {bnb-4bit, awq, gptq}."""
    try:
        fn = QUANT_METHODS[method.lower().replace("_", "-")]
    except KeyError:
        raise ValueError(
            f"unknown quant method '{method}', available: {sorted(QUANT_METHODS)}"
        ) from None
    return fn(model_path, output_dir, **kwargs)
