"""一键起服：建 engine -> create_app -> uvicorn.run."""

from __future__ import annotations

from typing import Any

from .api import create_app, run_app
from .engines import BaseEngine, InferBackend, get_engine


def launch_server(
    model_path: str,
    backend: str | InferBackend = "huggingface",
    host: str = "0.0.0.0",
    port: int = 8000,
    **engine_kwargs: Any,
) -> None:
    """启动 OpenAI 兼容服务（阻塞）.

    示例：launch_server("Qwen/Qwen3-8B", backend="vllm", tensor_parallel_size=2)
    """
    engine: BaseEngine = get_engine(backend, model_path, **engine_kwargs)
    app = create_app(engine)
    print(f"[mfschat] serving {model_path} via {engine.backend.value} on {host}:{port}")
    run_app(app, host=host, port=port)
