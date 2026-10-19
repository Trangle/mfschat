"""推理引擎门面：huggingface / vllm / sglang 统一接口.

设计（借鉴 FastChat 的 worker 思想，但去掉 controller 注册机制）：
- 一个模型 = 一个 engine 实例，`generate(prompt)` / `chat(messages)` 统一调用。
- vllm / sglang / transformers 全部懒导入：没装只在选用该 backend 时报错，
  不影响其他 backend 与模块导入。
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class InferBackend(StrEnum):
    HUGGINGFACE = "huggingface"
    VLLM = "vllm"
    SGLANG = "sglang"


class BaseEngine:
    """引擎基类：子类实现 generate / chat."""

    backend: InferBackend = InferBackend.HUGGINGFACE

    def __init__(self, model_path: str, **kwargs: Any) -> None:
        self.model_path = model_path
        self.kwargs = kwargs

    def generate(self, prompt: str, **kwargs: Any) -> str:
        raise NotImplementedError  # 由子类实现（此处为接口占位，非缺依赖）

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover
        return f"{type(self).__name__}(backend={self.backend.value}, model={self.model_path})"


class HFEngine(BaseEngine):
    """transformers 原生引擎：单卡 / device_map 多卡，CPU 也可跑（慢）."""

    backend = InferBackend.HUGGINGFACE

    def __init__(
        self,
        model_path: str,
        device_map: str | None = "auto",
        torch_dtype: str = "auto",
        trust_remote_code: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_path, **kwargs)
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise RuntimeError(
                "HFEngine 需要 transformers/torch，请执行：pip install 'mfschat'（核心依赖已包含）"
                f"，原始错误：{e}"
            ) from e
        dtype = {
            "auto": "auto",
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp32": torch.float32,
        }.get(torch_dtype, "auto")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=device_map,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
        )
        self.model.eval()

    def _apply_template(self, messages: list[dict[str, str]]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            # 无 chat template 的模型：退化为拼接
            return "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in messages)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **kwargs: Any,
    ) -> str:
        import torch

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else None,
                top_p=top_p,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(gen, skip_special_tokens=True)

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        return self.generate(self._apply_template(messages), **kwargs)


class VLLMEngine(BaseEngine):
    """vLLM 引擎：高吞吐 serving，支持 tensor_parallel_size 多卡."""

    backend = InferBackend.VLLM

    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        trust_remote_code: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_path, **kwargs)
        try:
            from vllm import LLM, SamplingParams
        except ImportError as e:
            raise RuntimeError(
                f"VLLMEngine 需要 vllm，请执行：pip install 'mfschat[vllm]'，原始错误：{e}"
            ) from e
        self._SamplingParams = SamplingParams
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )

    def _params(
        self, max_new_tokens: int = 512, temperature: float = 0.7, top_p: float = 0.9, **kwargs: Any
    ):
        return self._SamplingParams(
            max_tokens=max_new_tokens, temperature=temperature, top_p=top_p, **kwargs
        )

    def generate(self, prompt: str, **kwargs: Any) -> str:
        out = self.llm.generate([prompt], self._params(**kwargs))
        return out[0].outputs[0].text

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        out = self.llm.chat(messages, self._params(**kwargs))
        return out[0].outputs[0].text


class SGLangEngine(BaseEngine):
    """SGLang 引擎：离线 Engine 模式."""

    backend = InferBackend.SGLANG

    def __init__(
        self, model_path: str, tp_size: int = 1, trust_remote_code: bool = True, **kwargs: Any
    ) -> None:
        super().__init__(model_path, **kwargs)
        try:
            from sglang import Engine
        except ImportError as e:
            raise RuntimeError(
                f"SGLangEngine 需要 sglang，请执行：pip install 'mfschat[sglang]'，原始错误：{e}"
            ) from e
        self.engine = Engine(
            model_path=model_path, tp_size=tp_size, trust_remote_code=trust_remote_code, **kwargs
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **kwargs: Any,
    ) -> str:
        out = self.engine.generate(
            prompt,
            {
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
                **kwargs,
            },
        )
        return out["text"]

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        # sglang 离线 Engine 走 prompt 拼接
        # （其 chat 模板由模型 tokenizer 侧处理时可换用 apply_chat_template）
        prompt = "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in messages)
        return self.generate(prompt, **kwargs)


_BACKENDS: dict[str, type[BaseEngine]] = {
    InferBackend.HUGGINGFACE.value: HFEngine,
    InferBackend.VLLM.value: VLLMEngine,
    InferBackend.SGLANG.value: SGLangEngine,
}


def get_engine(backend: str | InferBackend, model_path: str, **kwargs: Any) -> BaseEngine:
    """引擎工厂：backend ∈ {huggingface, vllm, sglang}."""
    key = backend.value if isinstance(backend, InferBackend) else str(backend).lower()
    try:
        cls = _BACKENDS[key]
    except KeyError:
        raise ValueError(f"unknown backend '{backend}', available: {sorted(_BACKENDS)}") from None
    return cls(model_path, **kwargs)
