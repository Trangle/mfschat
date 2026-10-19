"""mfschat.models：模型注册表（模型族元信息，供 train/serve/webui 查表）."""

from .registry import MODEL_REGISTRY, ModelInfo, get_model, list_models, register_model

__all__ = ["MODEL_REGISTRY", "ModelInfo", "get_model", "list_models", "register_model"]
