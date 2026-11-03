"""TreeOPSD stage：树感知后验自蒸馏（arXiv:2610.23181）。

TreeOPSD（清华，Tree-Aware Posterior Distillation）面向长程 agent
RL：行为策略从共享前缀分叉出 rollout 树，终局验证奖励回溯成
逐轮信用 V_i（节点子树终局奖励均值 − 全组均值），每个信用定义一个
冻结的 Bernoulli 教师 q_i = 1/2 + V_i/τ；学生后验
p_θ,i = σ(s_θ,i)，s 是该轮相对冻结行为策略的逐 token 平均
log 似然比（几何平均比）。目标 = 前向 KL(q‖p)（Bernoulli）——
在行为策略处切线恢复树策略梯度，且 p 越过 q 时梯度反号（有界目标，
序贯 mini-batch 更新不 overshoot）。无 critic、无外部教师。

mfschat 落地（离线轨迹版）：数据是多轮轨迹样本（sharegpt 格式），
以首个 user 消息为 prompt 分组、同组内按 assistant 轮文本建前缀树；
终局奖励取样本 meta["reward"]（缺失时用 treeopsd.reward_name 注册
reward 对整条轨迹文本打分）。行为策略 = 训练开始时的模型快照。
"""

from __future__ import annotations

from ._common import (
    load_causal_lm,
    load_samples,
    load_tokenizer,
    match_frozen_dtype,
    maybe_apply_lora,
    resolve_train_device,
    section,
)
from .base import StageConfig, register_stage


def build_turn_nodes(trajectories, tau: float = 1.0):
    """单组（同 prompt）轨迹 -> 轮级节点（含回溯信用与教师）。

    trajectories: [(turns: list[str], reward: float)]，turns 是该轨迹
    的 assistant 轮文本序列。节点按轮文本前缀标识；V = 子树终局奖励
    均值 − 全组均值；q = clip(1/2 + V/τ)。纯函数，供单测。
    """
    if not trajectories:
        return []
    group_mean = sum(r for _, r in trajectories) / len(trajectories)
    # 前缀 -> [子树奖励和, 计数, 该轮在原轨迹中的消息定位由调用方另行处理]
    agg: dict[tuple, list] = {}
    for turns, reward in trajectories:
        prefix: tuple = ()
        for turn in turns:
            prefix = prefix + (turn,)
            slot = agg.setdefault(prefix, [0.0, 0])
            slot[0] += reward
            slot[1] += 1
    nodes = []
    for prefix, (rsum, cnt) in agg.items():
        v = rsum / cnt - group_mean
        q = min(0.99, max(0.01, 0.5 + v / tau))
        nodes.append({"prefix": prefix, "turn": prefix[-1], "credit": v, "q": q, "count": cnt})
    return nodes


def _trajectory_of(sample):
    """Sample -> (prompt_key, turns, context_turns) 或 None。

    turns = assistant 轮文本；context_turns[i] = 第 i 个 assistant 轮
    之前的完整消息文本渲染（供训练时拼 context）。
    """
    msgs = sample.messages or []
    turns, contexts = [], []
    rendered: list[str] = []
    prompt_key = None
    for m in msgs:
        text = m.text_only()
        role = m.role.value
        if role == "user" and prompt_key is None:
            prompt_key = text
        if role == "assistant":
            contexts.append("\n".join(rendered))
            turns.append(text)
        rendered.append(f"{role}: {text}")
    if prompt_key is None or not turns:
        return None
    return prompt_key, turns, contexts


@register_stage("treeopsd")
def run(cfg: StageConfig) -> None:
    import torch
    import torch.nn.functional as F

    tc = section(cfg, "treeopsd")
    model_cfg = section(cfg, "model")
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 1e-5)
    train_cfg.setdefault("epochs", 2)  # 论文的序贯 mini-batch 轮数 E
    tau = float(tc.get("tau", 1.0))
    reward_name = tc.get("reward_name")

    samples = load_samples(cfg)
    groups: dict[str, list] = {}
    reward_fn = None
    for s in samples:
        traj = _trajectory_of(s)
        if traj is None:
            continue
        key, turns, contexts = traj
        reward = (s.meta or {}).get("reward")
        if reward is None and reward_name:
            if reward_fn is None:
                from mfschat.data.rewards import combine_scores, get_reward

                reward_fn = get_reward(reward_name)
            full_text = "\n".join(f"{m.role.value}: {m.text_only()}" for m in s.messages)
            reward = combine_scores(reward_fn([key], [full_text]))
        if reward is None:
            continue
        groups.setdefault(key, []).append((turns, contexts, float(reward)))

    # 展开节点：(context_text, turn_text, q)
    items = []
    for key, trajs in groups.items():
        if len(trajs) < 2:
            continue  # 单轨迹组无分叉，信用恒 0，无信号
        nodes = build_turn_nodes([(t, r) for t, _, r in trajs], tau=tau)
        ctx_by_prefix: dict[tuple, str] = {}
        for turns, contexts, _ in trajs:
            prefix: tuple = ()
            for i, turn in enumerate(turns):
                prefix = prefix + (turn,)
                ctx_by_prefix.setdefault(prefix, contexts[i])
        for nd in nodes:
            items.append((ctx_by_prefix[nd["prefix"]], nd["turn"], nd["q"]))
    if not items:
        raise ValueError(
            "无有效 TreeOPSD 节点（需同 prompt ≥2 条多轮轨迹且带 meta.reward 或 reward_name）"
        )
    print(f"[mfschat][treeopsd] 分组 {len(groups)}，轮级节点 {len(items)}，τ={tau}")

    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_causal_lm(
        cfg.model_name_or_path, model_cfg, section(cfg, "parallel"), cfg=cfg, train_cfg=train_cfg
    )
    model = maybe_apply_lora(model, cfg)
    # 设备放置：手写循环不走 Trainer，此前从未 .to()、模型全程驻留
    # CPU（GPU 空转）；behavior 由下方 deepcopy 继承设备，
    # match_frozen_dtype 只改 dtype 不动设备
    device = resolve_train_device(cfg)
    model = model.to(device)

    import copy

    behavior = copy.deepcopy(model).eval()
    for p in behavior.parameters():
        p.requires_grad_(False)
    # behavior 是从已提升的训练模型 deepcopy 来的冻结快照：回铸到冻结
    # dtype（fp16），免占一份 fp32 主权重的主机内存（同 ppo ref 口径，
    # v9b rc=137 的同形态潜伏项）；它只在 no_grad 下算 s_old，
    # _turn_stats 的 logp 出口已 .float()，数值不变
    behavior = match_frozen_dtype(behavior, cfg, train_cfg)

    def _turn_stats(mdl, ctx_ids, turn_ids):
        """该轮逐 token 平均 logp（在 context+turn 上）。"""
        ids = torch.tensor([ctx_ids + turn_ids], dtype=torch.long, device=device)
        with torch.no_grad() if mdl is behavior else torch.enable_grad():
            logits = mdl(input_ids=ids).logits[0]
        logp = F.log_softmax(logits.float(), dim=-1)
        start = len(ctx_ids)
        vals = [logp[start + j - 1, turn_ids[j]] for j in range(len(turn_ids))]
        return torch.stack(vals).mean()

    encoded = []
    for ctx, turn, q in items:
        ctx_ids = tokenizer(ctx, add_special_tokens=True)["input_ids"] if ctx else []
        turn_ids = tokenizer(turn, add_special_tokens=False)["input_ids"]
        if turn_ids:
            encoded.append((ctx_ids, turn_ids, q))
    print(f"[mfschat][treeopsd] 可训练节点 {len(encoded)}")

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=float(train_cfg["lr"]))
    epochs = int(train_cfg["epochs"])
    for ep in range(epochs):
        total = 0.0
        for ctx_ids, turn_ids, q in encoded:
            s_cur = _turn_stats(model, ctx_ids, turn_ids)
            with torch.no_grad():
                s_old = _turn_stats(behavior, ctx_ids, turn_ids)
            p_post = torch.sigmoid(s_cur - s_old)
            qt = torch.tensor(q, dtype=torch.float32, device=device)
            # Bernoulli 前向 KL(q‖p)（常数项 q log q 省略不影响梯度，保留全式便于监控）
            loss = qt * torch.log(qt / p_post.clamp(1e-6, 1 - 1e-6)) + (1 - qt) * torch.log(
                (1 - qt) / (1 - p_post).clamp(1e-6, 1 - 1e-6)
            )
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += float(loss.detach())
        print(
            f"[mfschat][treeopsd] epoch {ep + 1}/{epochs} "
            f"bernoulli-kl {total / len(encoded):.4f}"
        )

    model.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"[mfschat][treeopsd] 完成，模型已保存到 {cfg.output_dir}")
