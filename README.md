# mfschat

LLM 训练 / 微调 / 部署一体化平台。从 `aifor/model-fs-chat`（FastChat fork）整体重构而来。

## 快速开始

```bash
# 安装（uv，Python >=3.12，3.14 已验证）
uv sync
# GPU 机器默认装 CUDA 版 torch；纯 CPU 开发机：
# uv pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cpu

# SFT + LoRA
mfschat train --config examples/sft_lora.yaml

# GRPO
mfschat train --config examples/grpo.yaml

# 部署（OpenAI 兼容 API）
mfschat serve -m Qwen/Qwen2.5-7B-Instruct --backend vllm --port 8000

# 训练页面
mfschat webui

# 数据检查
mfschat data inspect data/train.jsonl
```

## 能力

- **训练**：PT / SFT / LoRA（+unsloth 加速）/ QLoRA / DPO / KTO / RM / GRPO（TRL，DAPO 在线过滤）
- **数据四层**：格式组织 → 多模态管道（text/vision/audio/video）→ 样本管理 → reward 计算层
- **并行**：DeepSpeed ZeRO-1/2/3（+offload/ZeRO++）、FSDP2、Ulysses 序列并行、Megatron 桥接（4D/5D）
- **部署**：hf / vllm / sglang 引擎门面，OpenAI 兼容 API，GGUF 导出
- **页面**：Gradio 训练/评测/推理/导出四 tab

详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 可选依赖

| extra | 用途 |
|---|---|
| `mfschat[vllm]` | vLLM 推理/部署 |
| `mfschat[sglang]` | SGLang 推理 |
| `mfschat[serve]` | OpenAI 兼容 API（fastapi/uvicorn） |
| `mfschat[webui]` | 训练页面（gradio） |
| `mfschat[unsloth]` | 单卡 LoRA/GRPO 加速（需 NVIDIA GPU） |
| `mfschat[megatron]` | Megatron-LM 4D/5D 并行 |
| `mfschat[eval]` | lm-eval 评测 |
