# 训练-推理不一致（TIM）审计与对策

> 参考：Marek & Ryabinin, *Score Centering Stabilizes Off-policy
> Reinforcement Learning*（arXiv:2609.20807，官方代码
> martin-marek/score-centering）。本文是 mfschat 全训练路径的
> TIM 审计结论与已落地修复。

## 1. 问题框架：训练分布 ≠ 应用分布

后训练的系统性偏差都可归为一类：**训练时构造的分布与推理/应用时
实际遇到的分布不一致**（违反 IID 假设）。来源分三层：

**数值层（引擎不一致）**：采样器（vLLM 等推理引擎）与训练器
（transformers/Trainer）精度、内核、归约顺序不同；采样器被量化
（FP8/INT8/KV cache 量化）而训练器是 bf16；MoE 在两侧的专家路由
不一致；投机解码改变了轨迹的生成路径。

**时间层（陈旧）**：异步 RL 中 rollout 来自旧权重（甚至一条轨迹的
不同片段来自不同 checkpoint）；离线数据（DPO/RM）来自行为策略，
与当前策略的分布差距随训练放大。

**上下文层（场景构造不一致）**：训练样本没有还原应用时的真实
上下文。例如 agent 场景中上下文会被压缩/截断，执行到下一步时
上下文已经变化，但训练样本却用了压缩前的完整历史（信息泄露到
"未来不可见"的内容）；packing 把多个样本拼进一条序列，后样本能
attend 到前样本，而推理时永远只有单样本上下文；对话数据的
system prompt/模板与线上服务模板不一致。

## 2. 为什么 RL 特别敏感：drift

论文的核心结论：策略梯度在 q（采样器）≠ p（训练器）时分解为

    E_q[R·s] = E_q[R]·s̄ + Cov_q(R, s)     （s̄ = E_q[∇log p]）

第二项是真正的学习信号；第一项 **drift** 不含"哪条轨迹更好"的
信息，只是把训练器往采样器方向蒸馏。采样器是训练器的有偏副本
且每步同步回写，drift 在反馈环中逐步累积——轻微 TIM 也能在足够
多步后压垮训练。组中心化（GRPO 组内减均值）只缩小 drift 不消除
（drift 逐前缀存在）。SFT 对分布外数据稳定，是因为它没有这个
反馈环；但离线 + 负梯度（如离线 RL 的负优势）有自己的不稳定
机制（logprob 无下界），不要把在线结论搬到离线。

对策两条路线，可复合：
- **重要性采样校正**（IS/TIS/MIS/PPO clip 等）：乘性校正，
  精确但增方差，实践中 clip/mask 又会带回 drift。
- **Score Centering**（加性校正）：score 换成 s − s̄，drift 被
  精确抵消；q==p 时严格 no-op。实现只需采样器的 top-k logprobs
  （k=128 足够），尾部用训练器分布按质量比建模。本仓库实现：
  `mfschat.train.score_centering.score_centering_loss`
  （含 tis_weight / mis_weight 复合权重），性质测试见
  `tests/test_train_infra.py`（恒定奖励下精确枚举期望梯度：
  普通 PG 的 drift 范数显著非零，SC 全词表抵消至 <1e-4）。

## 3. mfschat 逐路径审计

| 路径 | 不一致点 | 状态 |
|---|---|---|
| GRPO / RLOO（vLLM 采样） | 采样器与训练器精度/内核差异；TRL 的 vLLM IS 校正此前未在配置中暴露，用户无从调整 | **已修复**：`rl.vllm_is_correction / vllm_is_mode / vllm_is_clip_max / vllm_is_clip_min` 已接入（默认 correction=true、mode=sequence_mask）。量化采样建议 mode=token_truncate 并设 clip |
| GRPO / RLOO（HF 采样） | 同进程同权重，TIM 仅来自 generate 的 KV-cache 路径与采样参数；TRL 以 old logprob 比率处理 | 可接受；采样参数（temperature/top_p/top_k）即策略定义的一部分，`rl.*` 中显式配置，不要与线上服务参数混用而不自知 |
| 异步 GRPO（async_grpo） | 时间层陈旧的极端形态：rollout 与 trainer 解耦，partial rollout 下一条轨迹分段生成、段间权重可能已更新 | **框架已落地 + 逻辑收紧（2026-10-24）**：每段带 policy 版本戳 + 逐 token 行为 logp；trainer 取批时按最旧段版本 staleness 过滤（`async.max_staleness`，**默认 1**，显式传 2 仍可用）；轨迹续跑跨版本由 `async.trajectory_version_mode` 门控（默认 strict 钉死单版本，另有 sync/allow，见下方小节）；损失用行为 logp 做 IS 校正（`async.is_mode/is_clip_*`，TIS/MIS/序列级谱系），IS 两因子已拆分命名/计量接口（`split_is_log_ratio`）；未完成轨迹存 TrajectoryStore 跨 step 复用。vLLM/SGLang rollout 后端已按 TRL/verl/slime 与两引擎官方 RL 文档的设计实现（token 续写、行为 logp 提取、finish 映射、权重同步钩子），引擎边界以 fake 对象单测覆盖；仍未真机验证（本机无 GPU），当前以 mock/hf 后端在 CPU 冒烟，真机吞吐与权重同步策略不在结论内 |
| OPD / MOPD（蒸馏） | 学生 rollout 在训练器内生成，无引擎间 TIM；教师/学生在不同 dtype 时有分布差异 | 注意 `model.dtype` 两侧一致即可 |
| DPO / RM / KTO（离线） | 行为策略与当前策略的分布差距；负梯度无界问题 | 用 beta 约束 + 参考模型（已有）；数据越旧、偏离越大时优先刷新数据（RLCD/飞轮生成新对）而非加大 epoch |
| SFT packing | 旧实现把多样本拼成一条序列且 attention_mask 全 1，后样本 attend 前样本（上下文层不一致） | **已修复**：定长块打包 `pack_to_blocks`——样本整体装入 max_length 定长块（填满显存、步长可预测），position_ids 按样本重置，FA2/FA3 按 position_ids 生成 cu_seqlens 走 varlen（注意力 block-diagonal 分组隔离）；样本内多轮 labels 锯齿（非 assistant 段 -100）保留，样本首 token label 置 -100 切断跨界 loss；非 FA 仅 position 隔离并打印告警。PT 的流式 packing 是语料流语义，保留原实现 |
| 决策（decision/Decider） | 校准温度在训练集内拟合，部署查询分布漂移时 ECE 会退化 | 已知限制：生产中用线上回流样本重拟合 `calibration.json`（飞轮） |
| embed / embed_mm | 训练用批内负例，服务是全库检索——负例分布不一致 | 已有难负例通道缓解；评测用全库口径（`mfschat embed` 检索评测）而非批内口径 |
| 量化导出后服务 | INT8/FP8 服务的生成分布与 bf16 训练分布不同，后续若再拿服务日志做训练数据即引入 TIM | 用 tim-probe 先量漂移；回流数据标注生成配置 |
| MoE 模型 | 采样/训练两侧专家路由不一致（论文 30B 实验同样未做路由重放） | 无现成解；TIM 敏感场景优先 IS 校正 + 更频繁同步 |
| 投机解码 | 验证式投机解码在数学上保持目标分布 | 无需处理；但草稿/目标任一侧量化仍属数值层 TIM |

### 3.1 异步 GRPO 收紧批（2026-10-24，仅逻辑层，GPU 真机未验证）

依据两篇新证据收紧 async_grpo 的默认值与接口，不改变已验证的
数值路径：

- **staleness 默认 2 → 1**（`async.max_staleness`）：纯 IS 校正下
  默认保守；显式传 2 仍可用（向后兼容）。
- **跨版本续跑三档门控**（`async.trajectory_version_mode`，默认
  strict）：strict 轨迹钉死单权重版本、版本变了整条丢弃（计数
  `n_strict_dropped`）；sync 续跑前先过同步门控（有 `sync_from`
  的后端调其已有同步入口，Mock 等无真实权重的后端走可测计数
  钩子 `sync_for_resume`，不冒充真同步）；allow 保持旧行为，
  跨版本续跑靠逐段 IS 兜底。
- **IS 比语义拆分**（*Missing Old Logits in Asynchronous Agentic
  RL*，arXiv:2605.12070）：总 IS 应拆"训练-推理分布差"项与
  "策略过期"项，两项需要 trainer 侧 old logits 才能分开。
  `split_is_log_ratio` 已做拆分/命名，段上预留
  `train_token_logps` 字段；带齐该字段的样本在 loss stats 里
  分开报告 `mean_abs_is_discrepancy` / `mean_abs_is_staleness`，
  缺失时不报告（两因子纠缠，不做近似发明）。
- TODO 路线：放宽 staleness 上限（≥2）需引入 GAC 类梯度对齐
  稳定器（*GAC: Stabilizing Asynchronous RL Training for LLMs
  via Gradient Alignment Control*，arXiv:2603.01501），只调大
  默认值不算数；稳定器尚未实现。

## 4. 测量先行：TIM 探针

换精度/量化/引擎前先量漂移：

```bash
mfschat tim-probe -m <model> --texts prompts.txt \
  --trainer-dtype bfloat16 --sampler-dtype float16 --sampler-quant int8
# -> mean_abs_dlogp / max_abs_dlogp / mean_kl_per_token（逐 token）
```

经验法则：mean|Δlogp| 每 token 约 1e-4（fp16 级）通常可被 IS
校正吸收；到 1e-2 量级（激进量化）时按论文结论应叠加 score
centering 类加性校正并缩短同步间隔。

## 5. 数据构造守则（上下文层）

- 训练样本的上下文必须是**应用时真正会看到的上下文**：agent
  轨迹要按执行时的实际状态记录（压缩后、截断后），禁止把更早的
  完整上下文、未来信息或标注者视角信息泄进样本。
- 多轮数据同理：每一轮的输入应与线上该轮的真实输入一致
  （含 system prompt、工具返回的截断方式）。
- 采样参数、模板、特殊 token 都是策略定义的一部分，训练与
  服务两侧用同一份配置渲染（本仓库 USP 的 prompt 渲染在训练与
  IntentParser 间共享同一函数，即为此设）。
