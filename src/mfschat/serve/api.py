"""OpenAI 兼容 API：/v1/chat/completions（含 SSE 流式）、/vllm.../completions、/v1/models、/health.

思路借鉴 FastChat openai_api_server 的协议，但直接挂 engine 门面，
去掉 controller/model_worker 两级转发。
fastapi/uvicorn/sse-starlette 全部懒导入：缺时 create_app() 报安装指引。
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from .engines import BaseEngine

# ---------------- pydantic 协议（顶层可用，pydantic 是核心依赖） ----------------


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"] = "user"
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "mfschat"
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int = Field(default=512, ge=1, le=131072)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    stream: bool = False


class CompletionRequest(BaseModel):
    model: str = "mfschat"
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=512, ge=1, le=131072)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    stream: bool = False


class DecideRequest(BaseModel):
    """System One 零 token 决策请求（非 OpenAI 标准，mfschat 扩展）。"""

    state: str = Field(min_length=1)
    questions: list[dict[str, Any]] = Field(min_length=1)
    think: bool = False  # RLCD 读出：先采样 rationale 再读分布
    auto_think: bool = False  # Read-or-Think 门控：低置信才升级 Think
    gate_threshold: float | None = None  # 门控阈值（缺省走 Decider 解析链）


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "mfschat"


class ModelList(BaseModel):
    object: str = "list"
    data: list[ModelInfo]


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChoiceMessage(BaseModel):
    role: str = "assistant"
    content: str


class ChatChoice(BaseModel):
    index: int = 0
    message: ChoiceMessage
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:8]}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = "mfschat"
    choices: list[ChatChoice]
    usage: Usage = Field(default_factory=Usage)


class CompletionChoice(BaseModel):
    index: int = 0
    text: str
    finish_reason: str = "stop"


class CompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"cmpl-{uuid.uuid4().hex[:8]}")
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = "mfschat"
    choices: list[CompletionChoice]
    usage: Usage = Field(default_factory=Usage)


class HealthResponse(BaseModel):
    status: str = "ok"
    backend: str
    model: str


# ---------------- FastAPI 应用工厂（懒导入） ----------------


def create_app(engine: BaseEngine):
    """建 FastAPI app。缺 fastapi 时报安装指引而非 ImportError."""
    try:
        from fastapi import FastAPI
        from fastapi.responses import StreamingResponse
    except ImportError as e:
        raise RuntimeError(
            f"serve API 需要 fastapi/uvicorn，请执行：pip install 'mfschat[serve]'，原始错误：{e}"
        ) from e

    app = FastAPI(title="mfschat OpenAI-compatible API", version="0.1.0")
    model_id = getattr(engine, "model_path", "mfschat")

    def _sse_chunks(text: str, req_model: str, chat: bool):
        cid = f"chatcmpl-{uuid.uuid4().hex[:8]}"
        # engine 非流式生成：按片切分模拟 SSE（首包快、实现简单）
        step = 64
        for i in range(0, len(text), step):
            piece = text[i : i + step]
            if chat:
                payload = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": req_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": piece},
                            "finish_reason": None,
                        }
                    ],
                }
            else:
                payload = {
                    "id": cid,
                    "object": "text_completion",
                    "created": int(time.time()),
                    "model": req_model,
                    "choices": [{"index": 0, "text": piece, "finish_reason": None}],
                }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    @app.get("/health", response_model=HealthResponse)
    def health():
        return HealthResponse(backend=engine.backend.value, model=model_id)

    @app.get("/v1/models", response_model=ModelList)
    def list_models():
        return ModelList(data=[ModelInfo(id=model_id)])

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest):
        text = engine.chat(
            [m.model_dump() for m in req.messages],
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
        )
        if req.stream:
            return StreamingResponse(
                _sse_chunks(text, req.model, chat=True), media_type="text/event-stream"
            )
        return ChatCompletionResponse(
            model=req.model,
            choices=[ChatChoice(message=ChoiceMessage(content=text))],
        )

    @app.post("/v1/completions")
    def completions(req: CompletionRequest):
        text = engine.generate(
            req.prompt,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
        )
        if req.stream:
            return StreamingResponse(
                _sse_chunks(text, req.model, chat=False), media_type="text/event-stream"
            )
        return CompletionResponse(model=req.model, choices=[CompletionChoice(text=text)])

    @app.post("/v1/decide")
    def decide_ep(req: DecideRequest):
        """零 token 决策（choice/noul/score）。需要本地 HF 引擎的模型权重。"""
        from fastapi import HTTPException

        model = getattr(engine, "model", None)
        tok = getattr(engine, "tokenizer", None)
        if model is None or tok is None:
            raise HTTPException(
                status_code=400,
                detail="decide 需要 HF 引擎（vllm/sglang 引擎不暴露本地权重）",
            )
        from .decide import Decider

        temperature = 1.0
        gate_threshold = None
        model_path = getattr(engine, "model_path", "")
        if model_path:
            import json
            import os

            cal_path = os.path.join(model_path, "calibration.json")
            if os.path.isfile(cal_path):
                try:
                    cal = json.load(open(cal_path, encoding="utf-8"))
                    temperature = float(cal.get("temperature", 1.0))
                    if cal.get("gate_threshold") is not None:
                        gate_threshold = float(cal["gate_threshold"])
                except Exception:
                    temperature = 1.0
        decider = Decider.from_model_tokenizer(
            model, tok, temperature=temperature, gate_threshold=gate_threshold
        )
        return decider.decide(
            req.state,
            req.questions,
            think=bool(getattr(req, "think", False)),
            auto_think=bool(getattr(req, "auto_think", False)),
            gate_threshold=getattr(req, "gate_threshold", None),
        )

    return app


def run_app(app: Any, host: str = "0.0.0.0", port: int = 8000, **kwargs: Any) -> None:
    """uvicorn 启动（懒导入）."""
    try:
        import uvicorn
    except ImportError as e:
        raise RuntimeError(
            f"启动服务需要 uvicorn，请执行：pip install 'mfschat[serve]'，原始错误：{e}"
        ) from e
    uvicorn.run(app, host=host, port=port, **kwargs)
