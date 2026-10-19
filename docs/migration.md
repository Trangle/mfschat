# 从 model-fs-chat（旧）迁移到 mfschat（新）

旧仓库：`aifor/model-fs-chat`（FastChat fork，`fschat` 包，2025-03 后停滞）
新：`mfschat` 包，uv 管理，Python >=3.12。

## 入口对照

| 旧 | 新 |
|---|---|
| `python fastchat/train/train.py` / `train_sft.py` / `train_lora.py`（5+ 重复入口） | `mfschat train --config examples/sft_lora.yaml`（统一入口） |
| `fastchat/train/rlft/dpo/train_dpo.py`（自研 DPO） | `mfschat train --config examples/dpo.yaml`（TRL DPOTrainer + SyncRefModelCallback 保留旧思想） |
| `fastchat/train/rlft/rm/train_reward.py` | stage `rm`（TRL RewardTrainer） |
| `fastchat/train/rlft/{ppo,ppov2,kto,rloo}/`（空桩） | stage `grpo`（TRL GRPOTrainer，新增）/ `kto`（TRL，新增） |
| `fastchat/serve/openai_api_server.py` + controller/worker | `mfschat serve --backend {huggingface,vllm,sglang}`（引擎门面 + FastAPI） |
| `fastchat/serve/gradio_web_server.py`（聊天 UI） | `mfschat webui`（训练/评测/推理/导出四 tab） |
| `scripts/train_lora.sh` 等散脚本 | `examples/*.yaml` + `mfschat train` |
| `tools/merge_lora_weight` | `mfschat export merge-lora` |
| `config/.env`（⚠️ 真实密钥曾入库） | `.env.example`；`.env` 永不入库 |

## 数据层对照（新增四层分区）

| 旧 | 新 |
|---|---|
| `fastchat/train/dataloader/*`（sft/pt/rlft 各写一套） | `data/formats`（格式注册/转换） + `data/pipelines`（text/vision/audio/video） |
| 无 | `data/samples`（去重/混合/采样/manifest） |
| 无 | `data/rewards`（规则/RM/verifier/远端，trainer 解耦） |

## 并行对照

| 旧 | 新 |
|---|---|
| `fastchat/train/config/*.json`（十几套 ZeRO json） | `train/parallel/deepspeed.py::build_ds_config`（按 ParallelArgs 生成） |
| FSDP（`train_mem.py`） | `train/parallel/fsdp2.py` |
| 无序列并行 | `train/parallel/ulysses.py`（Ulysses SP） |
| 无 Megatron | `train/parallel/megatron.py`（参数直通桥接） |

## 依赖对照

| 旧（requirements.txt 未 pin） | 新（uv，最新版） |
|---|---|
| `torch` 未 pin | `torch>=2.8`（3.14 验证可用） |
| `transformers/peft/trl/accelerate` 未 pin | 全部 `>=` 最新，uv.lock 锁定 |
| bitsandbytes/deepspeed/xformers 被注释 | 补回（qlora extra / 核心） |
| 6 个空 submodule | 删除 |
