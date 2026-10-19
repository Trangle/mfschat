"""模型注册表：模型族 -> HF ID / chat template / 推荐 attention 实现.

借鉴旧项目 fastchat/model_define 的国产模型注册思想，
但只保留元信息（不做 import 副作用），供 train/serve/webui 查表。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelInfo:
    """单个模型族的部署/训练元信息."""

    family: str  # qwen3 / llama-3 ...
    hf_id: str  # 默认 HF 仓库，如 Qwen/Qwen3-8B
    chat_template: str = "chatml"  # chatml | llama3 | qwen | glm | deepseek | baichuan | chatglm
    attn: str = "sdpa"  # sdpa | flash_attention_2 | eager
    context_length: int = 32768
    aliases: list[str] = field(default_factory=list)
    notes: str = ""


MODEL_REGISTRY: dict[str, ModelInfo] = {}


def register_model(name: str, **info: Any) -> ModelInfo:
    """注册/覆盖一个模型族：register_model("myllm", hf_id="org/myllm", chat_template="chatml")."""
    mi = ModelInfo(family=name, **info)
    MODEL_REGISTRY[name.lower()] = mi
    for a in mi.aliases:
        MODEL_REGISTRY[a.lower()] = mi
    return mi


def get_model(name: str) -> ModelInfo:
    """按族名/别名取模型信息，大小写不敏感."""
    try:
        return MODEL_REGISTRY[name.lower()]
    except KeyError:
        raise KeyError(
            f"unknown model '{name}', "
            f"available: {sorted({m.family for m in MODEL_REGISTRY.values()})}"
        ) from None


def list_models() -> list[str]:
    return sorted({m.family for m in MODEL_REGISTRY.values()})


def _builtin() -> None:
    register_model(
        "qwen3",
        hf_id="Qwen/Qwen3-8B",
        chat_template="qwen",
        attn="flash_attention_2",
        context_length=131072,
        aliases=["qwen3-8b"],
    )
    register_model(
        "qwen2.5",
        hf_id="Qwen/Qwen2.5-7B-Instruct",
        chat_template="qwen",
        attn="flash_attention_2",
        context_length=131072,
        aliases=["qwen2_5", "qwen2.5-7b"],
    )
    register_model(
        "qwen2",
        hf_id="Qwen/Qwen2-7B-Instruct",
        chat_template="qwen",
        attn="flash_attention_2",
        context_length=32768,
    )
    register_model(
        "deepseek-v3",
        hf_id="deepseek-ai/DeepSeek-V3",
        chat_template="deepseek",
        attn="flash_attention_2",
        context_length=65536,
        notes="MoE 671B，需要多卡/量化部署",
    )
    register_model(
        "deepseek-r1",
        hf_id="deepseek-ai/DeepSeek-R1",
        chat_template="deepseek",
        attn="flash_attention_2",
        context_length=65536,
        notes="推理模型，chat 时建议 temperature 0.6",
    )
    register_model(
        "baichuan2",
        hf_id="baichuan-inc/Baichuan2-13B-Chat",
        chat_template="baichuan",
        attn="eager",
        context_length=4096,
        notes="旧项目自研支持的国产模型；xformers 补丁见旧 train_xformers.py",
    )
    register_model(
        "chatglm3",
        hf_id="THUDM/chatglm3-6b",
        chat_template="chatglm",
        attn="sdpa",
        context_length=32768,
        notes="需 trust_remote_code=True",
    )
    register_model(
        "glm-4",
        hf_id="THUDM/glm-4-9b-chat",
        chat_template="glm",
        attn="sdpa",
        context_length=131072,
    )
    register_model(
        "llama-3",
        hf_id="meta-llama/Meta-Llama-3-8B-Instruct",
        chat_template="llama3",
        attn="flash_attention_2",
        context_length=8192,
        aliases=["llama3", "llama-3-8b"],
    )
    register_model(
        "llama-3.1",
        hf_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
        chat_template="llama3",
        attn="flash_attention_2",
        context_length=131072,
    )
    register_model(
        "yi",
        hf_id="01-ai/Yi-1.5-9B-Chat",
        chat_template="chatml",
        attn="flash_attention_2",
        context_length=32768,
    )
    register_model(
        "internlm2",
        hf_id="internlm/internlm2_5-7b-chat",
        chat_template="internlm",
        attn="flash_attention_2",
        context_length=32768,
    )


_builtin()
