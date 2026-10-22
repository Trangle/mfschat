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

# GRPO / RLOO / OPD / MOPD
mfschat train --config examples/grpo.yaml

# ORPO / SimPO（单模型偏好优化，无需 ref 模型）
mfschat train --config examples/orpo.yaml

# 部署（OpenAI 兼容 API）
mfschat serve -m Qwen/Qwen2.5-7B-Instruct --backend vllm --port 8000

# 训练页面
mfschat webui

# 数据检查 / 飞轮回流
mfschat data inspect data/train.jsonl
mfschat data flywheel --eval outputs/eval.jsonl --output data/badcase.jsonl
```

## 能力

- **训练**：PT / SFT / LoRA·DoRA·PiSSA·IA3·Prompt/Prefix Tuning（+unsloth 加速）/ QLoRA / DPO（15 种 loss 组合）/ ORPO / SimPO /
  KTO / RM / GRPO（GSPO/DAPO/vLLM 采样、GRPO-λ、iGRPO、Groupwise GRS/GAR）/ RLOO /
  PPO（手写，含 VAPO 变体）/ OPD / MOPD（含 MOPD² 前缀模式）/ TreeOPSD（树后验自蒸馏）/ Muon 优化器
- **数据四层**：格式组织 → 多模态管道（text/vision/audio/video）→ 样本管理（含飞轮回流）→ reward 计算层
- **并行**：DeepSpeed ZeRO-1/2/3（+offload/ZeRO++）、FSDP2、Ulysses 序列并行、Megatron 桥接（4D/5D）
- **部署**：hf / vllm / sglang 引擎门面，OpenAI 兼容 API，离线批量推理（`mfschat infer`），零 token 决策（`mfschat decide`，choice/noul/score），GGUF / AWQ / GPTQ / bnb-4bit 导出，model soup 合并
- **评测**：本地问答集打分、检索评估（Recall@K/NDCG/MRR）、lm-eval、LightEval；eval 结果进 Gradio
- **向量**：embed stage 文本双塔（InfoNCE + Matryoshka + 难负例）、embed_mm 多模态双塔（图文/音文 CLIP 式对称 InfoNCE），`mfschat embed` 向量导出
- **决策**：System One 范式——`mfschat decide` 零 token 决策接口 + decision stage 决策微调（决策 SFT / 决策 DPO）
- **页面**：Gradio 训练/评测/推理/导出四 tab
- **容错**：`train.resume: auto` 断点续训

详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 与 [docs/runbook_gpu.md](docs/runbook_gpu.md)。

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
| `mfschat[lighteval]` | LightEval 评测 |
