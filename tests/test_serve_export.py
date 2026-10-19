"""serve / export / models / eval 的纯 Python 测试.

- 不加载真实模型、不联网；缺可选依赖的分支用 sys.modules 屏蔽来触发。
- fastapi 相关测试：未安装则跳过并注明原因。
运行：PYTHONPATH=src python -m pytest tests/test_serve_export.py -v
"""

from __future__ import annotations

import json
import sys
import types

import pytest
from pydantic import ValidationError


def _block(monkeypatch, *names):
    """让 import <name> 抛 ImportError，模拟可选依赖缺失."""
    for n in names:
        monkeypatch.setitem(sys.modules, n, None)


# ---------------- engines ----------------


def test_backend_enum():
    from mfschat.serve.engines import InferBackend

    assert {b.value for b in InferBackend} == {"huggingface", "vllm", "sglang"}


def test_get_engine_unknown_backend():
    from mfschat.serve.engines import get_engine

    with pytest.raises(ValueError, match="unknown backend"):
        get_engine("tensorrt", "some-model")


def test_get_engine_vllm_missing(monkeypatch):
    _block(monkeypatch, "vllm")
    from mfschat.serve.engines import get_engine

    with pytest.raises(RuntimeError, match=r"pip install 'mfschat\[vllm\]'"):
        get_engine("vllm", "some-model")


def test_get_engine_sglang_missing(monkeypatch):
    _block(monkeypatch, "sglang")
    from mfschat.serve.engines import get_engine

    with pytest.raises(RuntimeError, match=r"pip install 'mfschat\[sglang\]'"):
        get_engine("sglang", "some-model")


def test_get_engine_hf_missing(monkeypatch):
    _block(monkeypatch, "transformers", "torch")
    from mfschat.serve.engines import get_engine

    with pytest.raises(RuntimeError, match="transformers"):
        get_engine("huggingface", "some-model")


# ---------------- models registry ----------------


def test_registry_builtin():
    from mfschat.models import get_model, list_models

    assert "qwen3" in list_models()
    mi = get_model("Qwen2.5")  # 大小写不敏感
    assert mi.hf_id == "Qwen/Qwen2.5-7B-Instruct"
    assert get_model("qwen2_5") is mi  # 别名


def test_registry_register_and_get():
    from mfschat.models import get_model, register_model

    register_model(
        "test-llm-xyz",
        hf_id="org/test-llm-xyz",
        chat_template="chatml",
        attn="sdpa",
        aliases=["txyz"],
    )
    assert get_model("test-llm-xyz").hf_id == "org/test-llm-xyz"
    assert get_model("TXYZ").family == "test-llm-xyz"


def test_registry_unknown():
    from mfschat.models import get_model

    with pytest.raises(KeyError, match="unknown model"):
        get_model("no-such-model-xyz")


# ---------------- api pydantic ----------------


def test_chat_request_validation():
    from mfschat.serve.api import ChatCompletionRequest

    r = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}])
    assert r.messages[0].role == "user"
    with pytest.raises(ValidationError):
        ChatCompletionRequest(messages=[])  # min_length=1
    with pytest.raises(ValidationError):
        ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], temperature=99)


def test_completion_request_validation():
    from mfschat.serve.api import CompletionRequest, HealthResponse, ModelList

    r = CompletionRequest(prompt="hello")
    assert r.prompt == "hello"
    with pytest.raises(ValidationError):
        CompletionRequest(prompt="")
    assert HealthResponse(backend="vllm", model="x").status == "ok"
    assert ModelList(data=[]).object == "list"


def test_create_app_routes():
    pytest.importorskip("fastapi", reason="fastapi 未安装，跳过 create_app 路由测试")
    from mfschat.serve.api import create_app
    from mfschat.serve.engines import InferBackend

    eng = types.SimpleNamespace(
        backend=InferBackend.HUGGINGFACE,
        model_path="fake-model",
        chat=lambda messages, **kw: "reply",
        generate=lambda prompt, **kw: "text",
    )
    app = create_app(eng)
    paths = {getattr(r, "path", "") for r in app.routes}
    assert "/v1/chat/completions" in paths
    assert "/v1/completions" in paths
    assert "/v1/models" in paths
    assert "/health" in paths


def test_create_app_missing_fastapi(monkeypatch):
    _block(monkeypatch, "fastapi")
    # 确保之前没导入过 fastapi（本环境若已装则跳过本测试）
    if "fastapi" in sys.modules and sys.modules["fastapi"] is not None:
        pytest.skip("fastapi 已安装，无法模拟缺失")
    from mfschat.serve.api import create_app

    with pytest.raises(RuntimeError, match=r"pip install 'mfschat\[serve\]'"):
        create_app(object())


# ---------------- export ----------------


def test_quantize_unknown_method():
    from mfschat.export import quantize

    with pytest.raises(ValueError, match="unknown quant method"):
        quantize("fp8", "m", "o")


def test_export_awq_missing(monkeypatch):
    _block(monkeypatch, "awq")
    from mfschat.export import export_awq

    with pytest.raises(RuntimeError, match="pip install autoawq"):
        export_awq("m", "o")


def test_export_gptq_missing(monkeypatch):
    _block(monkeypatch, "gptqmodel")
    from mfschat.export import export_gptq

    with pytest.raises(RuntimeError, match="pip install gptqmodel"):
        export_gptq("m", "o")


def test_merge_lora_missing_peft(monkeypatch):
    _block(monkeypatch, "peft")
    from mfschat.export import merge_lora

    with pytest.raises(RuntimeError, match="peft"):
        merge_lora("base", "adapter", "out")


def test_find_convert_script_missing(monkeypatch, tmp_path):
    import os

    monkeypatch.setattr(os.path, "isfile", lambda p: False)
    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
    from mfschat.export import find_convert_script

    with pytest.raises(RuntimeError, match="llama.cpp"):
        find_convert_script(llama_cpp_dir=str(tmp_path / "nope"))


# ---------------- eval ----------------


def test_run_eval_with_fake_engine(tmp_path):
    from mfschat.eval.runner import run_eval

    data = tmp_path / "q.jsonl"
    data.write_text(
        json.dumps({"prompt": "1+1=?", "reference": "2"}, ensure_ascii=False)
        + "\n"
        + json.dumps({"messages": [{"role": "user", "content": "hi"}]}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    out = str(tmp_path / "r.jsonl")

    class FakeEngine:
        def generate(self, prompt, **kw):
            return f"gen:{prompt}"

        def chat(self, messages, **kw):
            return f"chat:{messages[-1]['content']}"

    rp = run_eval(str(data), out, engine=FakeEngine(), max_new_tokens=8)
    rows = [json.loads(ln) for ln in open(rp, encoding="utf-8")]
    assert len(rows) == 2
    assert rows[0]["prediction"] == "gen:1+1=?"
    assert rows[0]["reference"] == "2"
    assert rows[1]["prediction"] == "chat:hi"


def test_run_eval_needs_model_or_engine():
    from mfschat.eval.runner import run_eval

    with pytest.raises(ValueError, match="engine 和 model_path"):
        run_eval("d.jsonl", "o.jsonl")


def test_run_lm_eval_missing(monkeypatch):
    _block(monkeypatch, "lm_eval")
    from mfschat.eval.runner import run_lm_eval

    with pytest.raises(RuntimeError, match=r"pip install 'mfschat\[eval\]'"):
        run_lm_eval("mmlu")
