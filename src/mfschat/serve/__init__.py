"""mfschat.serve：部署层（引擎门面 + OpenAI 兼容 API + 一键起服）."""

from .api import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
    HealthResponse,
    ModelInfo,
    ModelList,
    create_app,
    run_app,
)
from .engines import (
    BaseEngine,
    HFEngine,
    InferBackend,
    SGLangEngine,
    VLLMEngine,
    get_engine,
)
from .launch import launch_server

__all__ = [
    "BaseEngine",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ChatMessage",
    "CompletionRequest",
    "CompletionResponse",
    "HFEngine",
    "HealthResponse",
    "InferBackend",
    "ModelInfo",
    "ModelList",
    "SGLangEngine",
    "VLLMEngine",
    "create_app",
    "get_engine",
    "launch_server",
    "run_app",
]
