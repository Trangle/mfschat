"""PPO stage（手写）：policy + critic + GAE + clip surrogate，含 VAPO 变体。

TRL 1.x 已移除 PPOTrainer，本 stage 按经典 PPO 自实现：
- rollout：当前 policy 采样 completion，冻结行为 logp；
- token 级奖励：r_t = −β·KL_t（对 ref 的 k1 估计），末 token 加
  序列奖励（rl.reward_names 注册表，与 GRPO 同口径）；
- critic：独立骨干 + 标量 value head（逐 token V），GAE(λ) 算优势；
- 更新：clip surrogate（可分开 clip 高低界 = Clip-Higher）多 epoch，
  value MSE + 可选熵奖励。

VAPO（arXiv:2504.05118，Value Augmented PPO）变体开关 ppo.vapo：
- 解耦 GAE：critic 目标用 λ_critic（默认 1.0，近 MC 低偏），
  policy 优势用长度自适应 λ_policy = clip(1 − 1/(α·l), 0, 1)；
- value 预训练：每步 policy 更新前先做若干步 critic-only 拟合；
- token 级 policy loss（本实现默认即 token 级）+ Clip-Higher。
"""

from __future__ import annotations

from ._common import (
    grpo_rows,
    load_causal_lm,
    load_samples,
    load_tokenizer,
    make_reward_adapters,
    match_frozen_dtype,
    maybe_apply_lora,
    resolve_train_device,
    section,
)
from .base import StageConfig, register_stage


def gae(rewards, values, gamma: float = 1.0, lam: float = 0.95):
    """单序列 GAE：rewards/values 等长（逐 token），末端 bootstrap=0。

    返回 (advantages, returns)，纯函数（list 进 list 出），供单测。
    δ_t = r_t + γ·V_{t+1} − V_t（V_T = 0）；A_t = Σ_l (γλ)^l δ_{t+l}。
    """
    T = len(rewards)
    adv = [0.0] * T
    acc = 0.0
    for t in range(T - 1, -1, -1):
        v_next = values[t + 1] if t + 1 < T else 0.0
        delta = rewards[t] + gamma * v_next - values[t]
        acc = delta + gamma * lam * acc
        adv[t] = acc
    returns = [a + v for a, v in zip(adv, values, strict=True)]
    return adv, returns


def token_entropies(logits):
    """逐位置 token 熵 H = -Σ_v p_v · log p_v，logits (..., V) → (...,)。

    log p 用 stable_log_softmax（最大值项不进 LSE 求和），避免大 margin 下
    softmax 塌缩把小概率项的熵贡献/梯度舍入掉（arXiv:2610.31642）。
    纯函数（张量进张量出），供单测。
    """
    from ..stable_losses import stable_log_softmax

    logp = stable_log_softmax(logits.float(), dim=-1)
    return -(logp.exp() * logp).sum(dim=-1)


def entropy_bonus(entropies, entropy_coef: float):
    """熵奖励加到 policy loss 上的项：-coef · mean(H)（对 response token 平均）。

    coef=0 时恒为 0；run() 在 coef=0 时更不会去算熵，路径与无熵奖励完全一致。
    """
    return -float(entropy_coef) * entropies.mean()


def build_value_head(hidden: int, dtype):
    """构造 critic 的标量 value head，dtype 与 critic 骨干参数一致。

    在构造这一边界对齐：骨干按 model.dtype 加载（可为 fp16），head 若
    保持 nn.Linear 默认 fp32，第一次前向即 Half/Float 相撞
    （2026-10-30 Colab v9 实测，rollout 的 _values 处）。
    """
    import torch

    return torch.nn.Linear(hidden, 1, dtype=dtype)


def values_from_hidden(hidden, value_head):
    """hidden (L, H) -> 逐位置 value (L,)，出口统一 float32。

    value 的消费方（GAE 列表化、与 fp32 target 的 MSE）都在 fp32 口径
    下工作；在此单点 cast，各调用点不再各自处理 dtype。
    """
    return value_head(hidden).squeeze(-1).float()


@register_stage("ppo")
def run(cfg: StageConfig) -> None:
    import copy

    import torch
    import torch.nn.functional as F

    pc = section(cfg, "ppo")
    rl_cfg = section(cfg, "rl")
    model_cfg = section(cfg, "model")
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 1e-5)
    train_cfg.setdefault("epochs", 1)
    train_cfg.setdefault("batch_size", 4)

    beta = float(pc.get("beta", rl_cfg.get("beta", 0.0)))
    gamma = float(pc.get("gamma", 1.0))
    lam = float(pc.get("lam", 0.95))
    clip_low = float(pc.get("clip_epsilon", rl_cfg.get("epsilon", 0.2)))
    clip_high = float(pc.get("clip_epsilon_high", clip_low))
    ppo_epochs = int(pc.get("ppo_epochs", 1))
    vf_coef = float(pc.get("vf_coef", 0.5))
    entropy_coef = float(pc.get("entropy_coef", 0.0))
    vapo = bool(pc.get("vapo", False))
    lam_critic = float(pc.get("vapo_lambda_critic", 1.0))
    vapo_alpha = float(pc.get("vapo_alpha", 0.05))
    value_pretrain = int(pc.get("value_pretrain_steps", 2 if vapo else 0))
    max_len = int(pc.get("max_completion_length", rl_cfg.get("max_completion_length", 512)))
    temperature = float(rl_cfg.get("temperature", 1.0)) or 1.0

    samples = load_samples(cfg)
    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = grpo_rows(samples, tokenizer)
    if not rows:
        raise ValueError("无有效 PPO prompt（需 prompt 样本）")

    reward_names = rl_cfg.get("reward_names", ["math_accuracy"])
    adapters = make_reward_adapters(reward_names, rl_cfg.get("reward_kwargs", {}) or {})
    weights_cfg = rl_cfg.get("reward_weights")
    if isinstance(weights_cfg, dict):
        rweights = [float(weights_cfg.get(n, 1.0)) for n in reward_names]
    elif weights_cfg:
        rweights = [float(x) for x in weights_cfg]
    else:
        rweights = [1.0] * len(adapters)

    policy = load_causal_lm(
        cfg.model_name_or_path, model_cfg, section(cfg, "parallel"), cfg=cfg, train_cfg=train_cfg
    )
    policy = maybe_apply_lora(policy, cfg)
    # 设备放置：手写循环不走 Trainer，此前从未 .to()、模型全程驻留
    # CPU（GPU 空转）；统一经 resolve_train_device 定设备后搬 policy，
    # ref 由 deepcopy 继承设备，critic/value_head 在下方 .to(device)
    device = resolve_train_device(cfg)
    policy = policy.to(device)
    ref = copy.deepcopy(policy).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    # ref 是从已提升的 policy deepcopy 来的：回铸到冻结 dtype（fp16），
    # 免占一份 fp32 主权重的主机内存（v9b OOM：policy+ref+critic 三份
    # fp32 拷贝是 rc=137 的构成之一）；ref 只算 logp，.float() 出口不变
    ref = match_frozen_dtype(ref, cfg, train_cfg)

    critic_path = pc.get("critic_model") or cfg.model_name_or_path
    critic_base = load_causal_lm(
        critic_path, model_cfg, section(cfg, "parallel"), cfg=cfg, train_cfg=train_cfg
    )
    # critic 骨干与 policy 同口径吃 lora 配置：LoRA 时只训 adapter + value head，
    # 否则双训练拷贝在小内存机上结构性超限（v9b ppo rc=137 的构成之一）
    critic_base = maybe_apply_lora(critic_base, cfg)
    hidden = int(critic_base.config.hidden_size)
    critic_dtype = next(critic_base.parameters()).dtype
    value_head = build_value_head(hidden, critic_dtype).to(device)
    critic_base = critic_base.to(device)

    def _per_token_logp(mdl, ids, plen):
        logits = mdl(input_ids=ids.unsqueeze(0)).logits[0]
        logp = F.log_softmax(logits.float(), dim=-1)
        toks = ids[plen:]
        return torch.stack([logp[plen + j - 1, toks[j]] for j in range(len(toks))])

    def _per_token_entropy(mdl, ids, plen):
        logits = mdl(input_ids=ids.unsqueeze(0)).logits[0]
        ent = token_entropies(logits)  # (L,)
        return ent[plen - 1 : -1]  # 与 completion token 对齐（预测位置，同 _values）

    def _values(ids, plen):
        out = critic_base(input_ids=ids.unsqueeze(0), output_hidden_states=True)
        h = out.hidden_states[-1][0]  # (L, H)
        v = values_from_hidden(h, value_head)  # 位置 t 的值 ~ 预测 token t 前的状态
        return v[plen - 1 : -1]  # 与 completion token 对齐（预测位置）

    pol_params = [p for p in policy.parameters() if p.requires_grad]
    opt_pol = torch.optim.AdamW(pol_params, lr=float(train_cfg["lr"]))
    opt_critic = torch.optim.AdamW(
        list(critic_base.parameters()) + list(value_head.parameters()),
        lr=float(pc.get("critic_lr", train_cfg["lr"])),
    )

    print(
        f"[mfschat][ppo] prompts {len(rows)}，β={beta}，clip=[{clip_low},{clip_high}]，"
        f"VAPO={'on' if vapo else 'off'}"
    )
    step = 0
    for epoch in range(int(train_cfg["epochs"])):
        for start in range(0, len(rows), int(train_cfg["batch_size"])):
            batch = rows[start : start + int(train_cfg["batch_size"])]
            step += 1
            # ---------- rollout（行为策略 = 当前 policy，冻结快照 logp） ----------
            seqs = []
            policy.eval()
            for r in batch:
                prompt = r["prompt"]
                pids = tokenizer(prompt, return_tensors="pt")["input_ids"][0].to(device)
                with torch.no_grad():
                    out = policy.generate(
                        input_ids=pids.unsqueeze(0),
                        max_new_tokens=max_len,
                        do_sample=True,
                        temperature=temperature,
                        top_p=float(rl_cfg.get("top_p", 1.0)),
                        pad_token_id=tokenizer.pad_token_id,
                    )
                ids = out[0]
                if len(ids) <= len(pids):
                    continue
                comp_text = tokenizer.decode(ids[len(pids) :], skip_special_tokens=True)
                with torch.no_grad():
                    old_logp = _per_token_logp(policy, ids, len(pids)).detach()
                    ref_logp = _per_token_logp(ref, ids, len(pids)).detach()
                    vals = _values(ids, len(pids)).detach()
                seqs.append(
                    {
                        "prompt": prompt,
                        "text": comp_text,
                        "ids": ids,
                        "plen": len(pids),
                        "old_logp": old_logp,
                        "ref_logp": ref_logp,
                        "values": vals,
                    }
                )
            if not seqs:
                continue
            # ---------- 序列奖励 + token 级奖励 ----------
            tot_r = [0.0] * len(seqs)
            for ad, w in zip(adapters, rweights, strict=True):
                vals_r = ad([s["prompt"] for s in seqs], [s["text"] for s in seqs])
                tot_r = [a + w * float(b) for a, b in zip(tot_r, vals_r, strict=True)]
            for s, r_seq in zip(seqs, tot_r, strict=True):
                kl = s["old_logp"] - s["ref_logp"]
                tok_r = (-beta * kl).tolist()
                tok_r[-1] += r_seq
                s["tok_rewards"] = tok_r
                s["seq_reward"] = r_seq
                # GAE（VAPO：policy/critic 解耦 λ）
                v_list = s["values"].tolist()
                if vapo:
                    lam_p = min(1.0, max(0.0, 1.0 - 1.0 / (vapo_alpha * max(len(tok_r), 1))))
                    adv_p, _ = gae(tok_r, v_list, gamma, lam_p)
                    _, ret_c = gae(tok_r, v_list, gamma, lam_critic)
                    s["advantages"], s["returns"] = adv_p, ret_c
                else:
                    adv, ret = gae(tok_r, v_list, gamma, lam)
                    s["advantages"], s["returns"] = adv, ret

            # ---------- VAPO value 预训练（critic-only） ----------
            for _ in range(value_pretrain):
                vloss = 0.0
                for s in seqs:
                    v = _values(s["ids"], s["plen"])
                    tgt = torch.tensor(s["returns"], dtype=torch.float32, device=device)
                    vloss = vloss + F.mse_loss(v, tgt)
                opt_critic.zero_grad()
                (vloss / len(seqs)).backward()
                opt_critic.step()

            # ---------- PPO 更新（多 epoch） ----------
            policy.train()
            critic_base.train()
            for _ in range(ppo_epochs):
                ploss_sum, vloss_sum, ent_sum = 0.0, 0.0, 0.0
                for s in seqs:
                    logp = _per_token_logp(policy, s["ids"], s["plen"])
                    ratio = torch.exp(logp - s["old_logp"])
                    adv_t = torch.tensor(s["advantages"], dtype=torch.float32, device=device)
                    clipped = torch.clamp(ratio, 1 - clip_low, 1 + clip_high)
                    ploss = -torch.min(ratio * adv_t, clipped * adv_t).mean()
                    v = _values(s["ids"], s["plen"])
                    tgt = torch.tensor(s["returns"], dtype=torch.float32, device=device)
                    vloss = F.mse_loss(v, tgt)
                    total = ploss + vf_coef * vloss
                    if entropy_coef:
                        # 熵奖励：当前 policy 在 completion 位置的分布熵，
                        # 按 response token 平均后从 loss 中减去（鼓励探索）
                        ent = _per_token_entropy(policy, s["ids"], s["plen"])
                        total = total + entropy_bonus(ent, entropy_coef)
                        ent_sum += float(ent.mean().detach())
                    opt_pol.zero_grad()
                    opt_critic.zero_grad()
                    total.backward()
                    opt_pol.step()
                    opt_critic.step()
                    ploss_sum += float(ploss.detach())
                    vloss_sum += float(vloss.detach())
                n = len(seqs)
            mean_r = sum(tot_r) / len(tot_r)
            msg = (
                f"[mfschat][ppo] epoch {epoch + 1} step {step}: reward {mean_r:.3f}，"
                f"policy_loss {ploss_sum / n:.4f}，value_loss {vloss_sum / n:.4f}"
            )
            if entropy_coef:
                msg += f"，entropy {ent_sum / n:.4f}（coef={entropy_coef}，熵奖励生效）"
            print(msg)

    policy.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    import os

    critic_dir = os.path.join(cfg.output_dir, "critic")
    critic_base.save_pretrained(critic_dir)
    torch.save(value_head.state_dict(), os.path.join(critic_dir, "value_head.pt"))
    print(f"[mfschat][ppo] 完成，policy 已保存到 {cfg.output_dir}（critic 在 critic/ 子目录）")
