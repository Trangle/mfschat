# GPU 运行手册（runbook）

本机无 GPU，所有命令在 GPU 机器上执行。代码侧接口已对真实包验过：
vLLM 0.30 / DeepSpeed 0.19.7 / Megatron-LM(main) / unsloth(2026.10) /
autoawq 0.2.9 / gptqmodel 7.6.0 / lighteval 0.13。

## 0. 环境

```bash
pip install 'mfschat[train]'          # torch/transformers/trl/peft/accelerate/deepspeed
pip install 'mfschat[vllm]'           # 推理加速
pip install 'mfschat[unsloth]'        # LoRA 2x 加速（需 GPU）
pip install 'mfschat[lighteval]'      # 标准评测
nvidia-smi  # 确认 CUDA 可见
```

## 1. vLLM 本地部署

```bash
# 单卡
mfschat serve -m Qwen/Qwen2.5-7B-Instruct --backend vllm
# 多卡张量并行
mfschat serve -m Qwen/Qwen2.5-7B-Instruct --backend vllm --tp 4
# OpenAI 兼容 API（默认 :8000）：/v1/chat/completions /v1/completions
```

Python 内调用：

```python
from mfschat.serve.engines import get_engine
eng = get_engine("vllm", "Qwen/Qwen2.5-7B-Instruct", tensor_parallel_size=4)
print(eng.chat([{"role": "user", "content": "你好"}]))
```

## 2. DeepSpeed ZeRO 训练

`parallel.backend=deepspeed`（默认）。ds config 由代码生成，
`examples/deepspeed_zero3.yaml` 是等价手写模板（建议用代码生成）。

```yaml
# examples/sft_lora.yaml 片段
parallel:
  backend: deepspeed
  zero_stage: 2          # 1/2/3；3=全分片，配 cpu_offload 可训 70B 级 LoRA
  cpu_offload: false
  zeropp: false          # 多机时开（仅 stage=3）
train:
  resume: auto           # 断点续训：auto=最新 checkpoint-*
```

启动：

```bash
# 单机 8 卡
torchrun --nproc_per_node=8 -m mfschat.cli train --config examples/sft_lora.yaml
# 或 deepspeed 命令行
deepspeed --num_gpus=8 -m mfschat.cli train --config examples/sft_lora.yaml
```

多机：在各节点配好 `hostfile`，`deepspeed --hostfile hostfile ...`。
ZeRO++（降跨机通信）：`parallel.zeropp: true`（仅 stage=3）。

## 3. FSDP2

```yaml
parallel:
  backend: fsdp2
  zero_stage: 3              # 3=full_shard / 2=shard_grad_op / 1=no_shard
  cpu_offload: false
  transformer_layer_cls: LlamaDecoderLayer  # 可选；不填用 size-based wrap
```

```bash
torchrun --nproc_per_node=8 -m mfschat.cli train --config <yaml>
```

## 4. Ulysses 序列并行（长上下文）

```yaml
parallel:
  backend: deepspeed
  zero_stage: 2
  ulysses_sp_size: 4   # 需整除 attention head 数与 GPU 总数
```

`build_training_args` 自动往 ds config 写 `sequence_parallel_size`，
`load_causal_lm` 在模型加载前调 `register_ulysses_attention`。
与 ZeRO-2/3 可叠加。

## 5. Megatron-LM（4D/5D）

```yaml
parallel:
  backend: megatron
  tp_size: 4
  pp_size: 2
  cp_size: 1   # >1 时 --context-parallel-size（5D）
```

`megatron_extra_args()` 生成 `--tensor-model-parallel-size/--pipeline-model-parallel-size/
--sequence-parallel/--context-parallel-size`（对 Megatron-LM main 分支实测 flag 名）。

权重转换（HF ⇄ Megatron TP 分片，不依赖 megatron-lm 本体）：

```python
from mfschat.train.args import ParallelArgs
from mfschat.train.parallel.megatron import hf_to_megatron, megatron_to_hf

par = ParallelArgs(backend="megatron", tp_size=4)
hf_to_megatron("path/to/hf_ckpt", "path/to/mg_ckpt", par, model_family="llama")
megatron_to_hf("path/to/mg_ckpt", "path/to/hf_out", par, model_family="llama")
```

支持 llama/qwen2/qwen3 系（MHA 往返已做单元测试；GQA 逆向待补）。
megatron-lm 本体需手动 git 安装（不在 PyPI）：`pip install 'mfschat[megatron]'`
见 pyproject 注释。

## 6. unsloth 加速 LoRA

```yaml
lora:
  finetuning_type: lora
  use_unsloth: true     # Triton kernel 约 2x；需 GPU
  lora_rank: 16
```

等价 Python：`mfschat.train.lora.load_unsloth_model(model_args, lora_args)`。
接口对 unsloth 2026.10 实测（`FastLanguageModel.from_pretrained/get_peft_model`）。

## 7. GRPO / RLOO（vLLM 加速采样）

```yaml
rl:
  use_vllm: true
  vllm_mode: colocate            # colocate / server
  vllm_gpu_memory_utilization: 0.3
  vllm_tensor_parallel_size: 1
```

`rl.loss_type`：grpo / bnpo / dapo / dr_grpo / gspo / cispo / sapo / luspo / vespo
（TRL 1.15 实测支持列表；另有本仓包装 grpo_lambda、igrpo，见 grpo stage 注释）。

## 8. 评测与飞轮

```bash
mfschat evaluate -m outputs/sft-lora -d data/qa.jsonl -o outputs/eval.jsonl
mfschat data flywheel --eval outputs/eval.jsonl --output data/badcase.jsonl --threshold 1.0
```

## 9. 导出

```bash
mfschat export merge-lora --base <base> --adapter <lora> --output <dir>
mfschat export quant --method awq -m <dir> -o <awq_dir>     # autoawq
mfschat export quant --method gptq -m <dir> -o <gptq_dir>   # gptqmodel
mfschat export quant --method bnb-4bit -m <dir> -o <bnb_dir>
mfschat export gguf -m <dir> -o model.gguf --quant q8_0
```

AWQ/GPTQ 接口对 autoawq 0.2.9 / gptqmodel 7.6.0 实测修正过
（quantize 第一个参数是 tokenizer；gptqmodel 用 calibration= 而非 dataset=）。

## 10. 真机验证记录（2026-10-27，Colab T4 / SM7.5）

环境：torch 2.11~2.13、transformers 5.19/5.20、trl 1.16、deepspeed 0.19.8、vllm 0.32。

已真机验通：vLLM 引擎对话（serve 门面）、Qwen2-VL 多模态 forward、
unsloth LoRA 加载、fa-auto 在 Turing 上正确降级 sdpa、安装与 CLI 子进程导入。

真机挖出的两个 bug（已修）：
- tf32 此前只按 CUDA 是否可用开启，Turing（SM<8）上被 TrainingArguments
  拒绝（SFT/DeepSpeed/FSDP/GRPO 同因失败）；现按 SM>=8 门控（_tf32_supported）。
- megatron_to_hf 只写权重不带 config，裸目录 from_pretrained 会按默认大
  配置加载导致 OOM；现可传 config_source 拷入 config.json。

环境注意：
- Colab 预装 torchao 0.10 与 peft（要求 >0.16）冲突，导入 peft 即炸；
  先 `pip install -U torchao`。
- 在脚本里直接构造 VllmBackend 时，脚本主体须放在
  `if __name__ == "__main__":` 下（vLLM 0.32 引擎子进程用 spawn 启动）。
- TRL 1.16 声明支持 vLLM ≤0.31；0.32 的 colocate 兼容性待 tf32 修复后复验。
- SFT 的 tokenize 在 transformers 5.x 下踩到 apply_chat_template 返回
  BatchEncoding：直接切片会把 Encoding 本体塞进样本、Dataset.from_list
  OverflowError；现经 _chat_template_ids 归一成 list[int]（SFT/DS/FSDP
  三线共用此路径）。慢 tokenizer 返回 list 不受影响，故 CPU 冒烟此前未暴露。
- 复验（同日 v4）：megatron 往返 max_abs_diff=0.0、async VllmBackend 分段
  生成（8 token、logp 对齐）、GRPO+vLLM colocate 全程训练并保存，均 PASS。
- 2026-10-29 v5 补跑（限额恢复后）：SFT、DeepSpeed ZeRO-2 单卡、FSDP2
  单卡 PASS（总账 13/14）。AWQ 导出失败并挖出第三个真 bug：LoraArgs 的
  finetuning_type 默认值为 "lora"，yaml 不写 lora 段时会静默挂 adapter，
  训练产物只有 adapter 文件、无 config.json/权重，autoawq 读不到
  model_type 直接拒绝（此前的 SFT/DS/FSDP 真机跑实际都是 LoRA 形态，
  训练链本身验通不变）。已改默认值为 "full"（LoRA 须显式指定，与全部
  examples 的写法一致），并加回归测试；本地全参 SFT 产物已含 config.json
  （model_type=qwen2）且 AutoConfig 可读。AWQ 待修复推送后单独复验。
- 2026-10-29 AWQ 复验三轮（修复已推 72254624 / f7244965）：第一轮全参
  SFT 暴露 fp16 权重 + AMP GradScaler 冲突（unscale FP16 gradients）——
  LoRA 时代被 fp32 的 adapter 梯度掩盖；已修：纯 Trainer 路径关 AMP fp16
  （_amp_flags，DS/FSDP2 自有精度管理不变）。第二轮 SFT 跑通但 AWQ 在
  量化第一层触发 NaN 断言。第三轮隔离复验定性：基座 Qwen2.5-0.5B 的
  AWQ 导出 24/24 PASS（导出路径验通，14/14 齐）；而 SFT 产物权重扫描
  nan_total=494,032,768（embed/layernorm/MLP 整张量皆 NaN）——纯 fp16
  无 loss scaling 的全参 AdamW 已发散，train_loss 4.062 只是日志假象，
  此前两轮的 SFT "PASS"（仅查 rc 与目录）为空心通过。已修：train_precision
  配方——全参 + fp16 + 纯 Trainer 时权重按 fp32 加载 + AMP fp16（sft/pt
  两 stage 接入），回归测试与本地冒烟（产物 NaN=0）通过，待 Colab 复验
  （以权重扫描 NaN=0 为通过线）。
- Softmax 数值强化（2026-10-29，arXiv:2610.31642 Barron et al.）：标准
  softmax/CE 有 Softmax Collapse（目标 logit 领先 >~17 时 loss 与目标
  梯度舍入为 0、梯度和不为零）与 Softmax Cancellation（蒸馏时学生=教师
  梯度仍不为零）两 bug；实测 torch 2.14 仍未修（论文 fp32 例子精确复现）。
  已按论文公式实现 train/stable_losses.py（stable_log_softmax /
  stable_cross_entropy / stable_soft_target_cross_entropy），接入 SFT/PT
  （make_stable_ce_trainer）、chunked CE 与 embed 的 InfoNCE；OPD 走 TRL
  的 log 空间 JSD、RLCD readout 为奖励值不回传，均未动。性质测试覆盖
  collapse 例（loss=3.046e-8、梯度和=0）、软目标等值零梯度与中等 logit
  下与标准 CE 的梯度等价。
- 2026-10-29 终验 v8（5/5 PASS）：AMP 配方日志确认生效，SFT train_loss
  6.486，产物权重扫描 nan_total=0 / inf_total=0（硬门），其 AWQ 导出
  PASS——SFT→AWQ 全链闭环。至此 14 项真机验证全部以真实产物口径通过。
- 2026-10-30 依赖升级回归（5/5 PASS，单会话 640s）：pyproject 新下限
  （c676f9f0）后重跑 v8 全套；Colab 实际解析 transformers 5.20.2 /
  trl 1.17.0 / peft 0.21.2 / datasets 4.8.5 / torch 2.11.0+cu130（notebook
  以 --no-deps 装 mfschat，版本号为 Colab 环境解析值、个别低于新下限，
  本地 _mmverify 已在 5.21/5.1 组合验证过）；SFT train_loss 6.486、
  权重扫描 nan_total=0、AWQ 导出 PASS。
- 2026-10-30 v9 全 stage 真机冒烟（26 项，单 T4 会话 85 分钟）：首轮
  8/26 PASS（env、install、stage_pt、stage_treeopsd、stage_embed、
  stage_async_grpo、deepspeed_full_ft 与 fsdp2_full_ft——后两者全参
  形态 NaN=0，至此 DS/FSDP 全参闭环）。本地预验先挖出 3 个真 bug 并
  已修：pt/rsft 的变长 labels 喂 DataCollatorForLanguageModeling 在
  transformers 5.x 炸（新增 causal_lm_collator 按字段语义 pad，
  labels 补 -100、不重建监督）；rm 把因果 LM 交 TRL RewardTrainer
  被 num_labels=2 拒（改 SequenceClassification num_labels=1，与
  critic 同口径）。首轮失败 18 项归因四簇并已全部修复（本地 251
  项测试通过）：(1) 12 项 FP16 GradScaler unscale——train_precision
  提升原先只接 sft/pt，已中央化：resolve_load_torch_dtype 统一判定
  「加载 dtype × AMP 标志」，21 处加载调用补传 cfg，rm/critic/opd
  老师/embed 两塔一并收口；(2) dtype 不一致 3 项——_resolve_dtype
  加 SM 能力门（SM<8 时 bf16 降 fp16）、PPO value head 按骨干
  dtype 构造、embed_mm 两塔与投影头构造边界统一；(3) rlcd/rlcd2
  概率张量 inf/nan——纯 fp16 前向在 T4 吐 NaN/+inf logits，新增
  sanitize_logits + 采样 LogitsProcessor，读出链改 fp32+log 空间
  （stable_*），顺带堵奖励被 NaN 静默毒化；(4) sglang 安装失败
  （outlines_core 现编 wheel）——安装加 0.4.9 回退 pin。复跑
  （v9b，失败 18 项）当晚因 Colab 免费额度耗尽未开跑，待额度恢复
  续跑后补记结果。
- 2026-10-31 v9b 复跑（失败 18 项，单 T4 会话约 80 分钟）：15/20
  PASS——dpo/orpo/simpo/kto/rm/cpo/critic/rloo/opd/mopd/rsft/
  embed_mm/decision 全过（精度中央化与 dtype 修复真机确认）。失败
  5 项：ppo/rlcd/rlcd2 均 rc=137（主机 RAM 被杀）；grpo_lambda
  2400s 超时；sglang 导入期 triton 不兼容。诊断定论：自有循环
  stage 模型全程在 CPU RAM，一份 fp32 训练拷贝稳态约 7.9GB
  （权重+梯度+Adam），ppo 双训练拷贝在免费档 12.7GB 结构性超限；
  train_precision 提升误伤冻结拷贝（anchor/ref/老师只做推理也被
  提升 fp32）。grpo_lambda 超时的孤儿进程（harness 超时只杀
  shell）占 10GB 显存毒死 igrpo/groupwise（次生 CUDA OOM）。
  已修：load_causal_lm/load_vlm 加 frozen=True 跳过提升、deepcopy
  型 ref 回铸 fp16（match_frozen_dtype）、rlcd/rlcd2 循环内内存
  卫生、ppo critic 骨干补吃 LoRA 配置（与 policy 同口径）。
- 2026-11-01 v9c 微复跑（5 项，35 分钟）：ppo（LoRA 形态）PASS、
  rlcd PASS（读出校准 ECE 0.049→0.000）、grpo 三变体全 PASS
  （lambda 正常跑完，坐实 v9b 超时为孤儿进程次生问题；harness
  已改超时杀进程组+训完清产物）。rlcd2 全参形态仍 rc=137（每条
  trace 的 (L,V) log_softmax 计算图保留至 backward，峰值压线）。
  2026-11-01 v9d 单项复跑：rlcd2 LoRA 形态 PASS（2074s；该 stage
  自有循环模型驻留 CPU，耗时与 GPU 空转均属此设计），至此 v9 系列
  26 项全部有着落：25 项真机 PASS + sglang 1 项环境受限。sglang 三路
  皆败定性为环境限制：最新版 outlines_core 需 Rust 现编 wheel、
  0.4.9 配新 triton 导入失败、配 triton 3.2 又与 torch 2.11
  本体冲突——免费 Colab 版本矩阵无解，非 mfschat 代码问题，
  待其他栈（如 Kaggle 解锁）再验。
- 2026-11-03 v10 代码后续批真机（7/7 PASS，单 T4 会话约 6 分钟）：
  设备放置（resolve_train_device 统一口径，ppo/rlcd/rlcd2/treeopsd
  全部拷贝加载后放置）与 deepcopy 回铸收尾（treeopsd behavior、
  async_grpo rollout_model，全仓 4 处拷贝点清零 + AST 守卫）真机
  确认。耗时对比即证据：rlcd2 全参形态 47.6s（v9d LoRA 形态纯
  CPU 为 2074s）、rlcd 全参 55.3s、ppo LoRA 50.6s（v9c 纯 CPU
  1115.8s）、treeopsd 24.4s、async_grpo hf 后端 115.4s 全过。
  至此 rlcd/rlcd2 全参形态补验完成；PPO 双全参形态（约 15.8GB
  显存）仍超 T4 上限，未验部分只剩它与 FA3/FA4（需 Hopper/
  Blackwell）、sglang（环境矩阵，待其他栈）。
