# mfschat 架构

## 分层总览

```
mfschat/
├── data/                  ★ 数据四层（硬性分区，层间只通过 Sample IR 交互）
│   ├── formats/           ① 数据格式组织与管理：格式注册 / 识别 / 转换 / 校验
│   ├── pipelines/         ② 多模态数据管道：text / vision / audio / video
│   ├── samples/           ③ 样本管理：入库 / 去重 / 过滤 / 混合 / 采样 / manifest
│   └── rewards/           ④ reward 计算层：规则 / RM / verifier / 远端（与 trainer 解耦）
├── train/
│   ├── stages/            算法 stage：pt / sft / dpo / orpo / simpo / rm / grpo / rloo / kto / opd / mopd / embed / embed_mm / decision
│   ├── parallel/          并行策略：deepspeed ZeRO / FSDP2 / Ulysses SP / Megatron 桥接
│   ├── args.py            超参 dataclass（YAML/CLI 同源）
│   ├── lora.py            LoRA 装配（finetuning_type 分流，unsloth 可选）
│   └── chunk_ce.py        分块交叉熵（大词表防 OOM）
├── serve/                 部署：hf/vllm/sglang 引擎门面 + OpenAI 兼容 API + /v1/decide 零 token 决策
├── webui/                 训练页面（Gradio 四 tab）
├── models/                模型注册表（含国产模型）
├── export/                导出：merge-lora / 量化 / GGUF
└── eval/                  评测
```

## 数据四层分区（硬要求）

所有层围绕**统一 IR** `mfschat.data.schema.Sample`：

```
原始文件 → ① formats → Sample → ② pipelines → 模型输入
                         ↓
                    ③ samples（入库/去重/混合/采样/manifest）
                         ↓
                    ④ rewards（GRPO/PPO 按名取用，与 trainer 解耦）
```

| 层 | 职责 | 不碰 |
|---|---|---|
| ① formats | 格式注册、自动识别、转 Sample、schema 校验 | 不做 tokenize |
| ② pipelines | 按模态选 pipeline：chat template、labels mask、多模态 processor | 不管数据来源 |
| ③ samples | 去重指纹、过滤、多源混合、采样策略、manifest 版本记录 | 不管训练算法 |
| ④ rewards | reward 函数协议 `(prompts, completions) -> {dim: scores}`，按名注册 | 不感知 trainer |

trainer 只从 `REWARD_REGISTRY` 按名取 reward 函数；reward 层不知道谁在调用。

## 训练

- 统一入口：`mfschat train --config xxx.yaml` → `train/runner.py` 组装 Args → `run_stage()` 分发。
- SFT/DPO/RM/KTO：TRL trainer + transformers；GRPO：TRL GRPOTrainer + DeepSpeed。
- 自研 DPO 的 reference-model 同步回调思想保留为 `SyncRefModelCallback`。
- 长上下文 SP：Ulysses（deepspeed sequence）；4D/5D：Megatron 桥接（参数直通）。

## 部署

- `InferBackend` 枚举 + 三引擎门面；`mfschat serve` 起 OpenAI 兼容 API + /v1/decide 零 token 决策（FastAPI + SSE）。
- 本地部署：GGUF 导出 → llama.cpp / Ollama；多设备：vLLM `--tp` / sglang TP。

## 依赖管理

- uv + `pyproject.toml`，`requires-python >=3.12`（3.14 已验证）。
- 核心依赖最小化；vllm / sglang / unsloth / megatron / webui / eval 均为 optional extra，懒导入。
