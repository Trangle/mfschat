"""RLCD stage：calibrate, then reinforce（OpenJev-RLCD 实现）。

出处：Gao & Wang, "OpenJev-RLCD: A Working RLCD Implementation"
（arXiv:2609.38850）。RLCD = Reinforcement Learning from Calibrated
Decisions（TypeSafe Jev 的方法线）：推理模型先采样 rationale，在
标记 "Answer:" 之后读出它承诺的答案分布 u(r)（选项 token 上的
分布，不采样答案），每条 rationale 用严格真值评分规则打分。

与 decision stage 的关系：decision 是本文 §3.1 的空 rationale
特例（直接读出器）；本 stage 是完整 Algorithm 1：

- stage 1（calibrate）：L = -mean J(u_i, Y)，只有 pathwise 梯度
  （经读出分布），rationale 在线采样但不被强化。
- stage 2（reinforce）：从 stage-1 模型出发，同一评分作奖励：
  A_i = R_i - β·(logπ_θ(r_i) - logπ_anchor(r_i)) - 组内 LOO 均值，
  L = -mean J - c·mean(sg(A_i)·logπ_θ(r_i))；论文值 β=0.04、c=0.3。
  KL 锚防 System-One 塌缩（rationale 变空），PG 项降权是因为其
  梯度比读出项大 7-12 倍、会淹没校准信号。

评分用 per-rationale 目标（非混合分布）：混合目标会按方差恒等式
额外奖励 rationale 之间互相disagree，退化推理（论文 Prop. 1/2）。

cfg.extra 参数（-> 默认值）：
    rlcd.stage: 1 | 2 -> 1（stage 2 需 rlcd.anchor_model 指 stage1 产物）
    rlcd.anchor_model: str（stage 2 必填）
    rlcd.rule: brier | log -> brier
    rlcd.num_rationales: int -> 4（每题采样条数 M）
    rlcd.beta: float -> 0.04 ; rlcd.pg_weight: float -> 0.3
    rlcd.temperature: float -> 1.0（rationale 采样温度）
    rlcd.max_rationale_length: int -> 256
    rlcd.marker: str -> "Answer:"
    rlcd.calibrate: bool -> True（训后拟合温度写 calibration.json）
    train.lr -> 2e-6（论文值）
数据：decision 格式（state + questions），复用 decision_items。
"""

from __future__ import annotations

import string

from ._common import (
    load_causal_lm,
    load_samples,
    load_tokenizer,
    make_sampling_processor,
    maybe_apply_lora,
    resolve_train_device,
    sanitize_logits,
    section,
)
from .base import StageConfig, register_stage

_LETTERS = string.ascii_uppercase


def rlcd_prompt(context: str, options: list[str]) -> str:
    lines = [context.rstrip(), "Options:"]
    for i, opt in enumerate(options):
        lines.append(f"{_LETTERS[i]}. {opt}")
    lines.append("Think step by step, then finish with the answer marker.")
    return "\n".join(lines) + "\n"


def loo_advantages(rewards: list[float], kl_terms: list[float]) -> list[float]:
    """组内 leave-one-out 基线优势：A_i = R_i - KL_i - mean_{j≠i} R_j。"""
    m = len(rewards)
    if m == 1:
        return [rewards[0] - kl_terms[0]]
    total = sum(rewards)
    return [r - kl - (total - r) / (m - 1) for r, kl in zip(rewards, kl_terms, strict=True)]


def _option_token_ids(tokenizer, k: int) -> list[int]:
    ids = []
    for letter in _LETTERS[:k]:
        for cand in (letter, f" {letter}"):
            enc = tokenizer.encode(cand, add_special_tokens=False)
            if len(enc) == 1:
                ids.append(enc[0])
                break
        else:
            raise ValueError(f"tokenizer 中选项字母 {letter} 不是单 token，无法做 RLCD 读出")
    return ids


@register_stage("rlcd")
def run(cfg: StageConfig) -> None:
    import gc

    import torch
    import torch.nn.functional as F

    from mfschat.train.scoring_rules import fit_temperature
    from mfschat.train.stable_losses import stable_log_softmax, stable_softmax

    from .decision import decision_items

    rlcd_cfg = section(cfg, "rlcd")
    model_cfg = section(cfg, "model")
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 2e-6)
    train_cfg.setdefault("epochs", 1)
    stage_no = int(rlcd_cfg.get("stage", 1))
    rule = str(rlcd_cfg.get("rule", "brier"))
    if rule not in ("brier", "log"):
        raise ValueError(f"rlcd.rule 只支持 brier/log（论文两种），收到 {rule}")
    m_rat = int(rlcd_cfg.get("num_rationales", 4))
    beta = float(rlcd_cfg.get("beta", 0.04))
    pg_w = float(rlcd_cfg.get("pg_weight", 0.3))
    temp = float(rlcd_cfg.get("temperature", 1.0))
    max_rat = int(rlcd_cfg.get("max_rationale_length", 256))
    marker = str(rlcd_cfg.get("marker", "Answer:"))

    samples = load_samples(cfg)
    items = [it for it in decision_items(samples) if 2 <= len(it["options"]) <= 26]
    if not items:
        raise ValueError("无有效 RLCD 题目（需 decision 格式：state + questions）")
    print(f"[mfschat][rlcd] stage {stage_no}，题目 {len(items)}，M={m_rat}，rule={rule}")

    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_causal_lm(
        cfg.model_name_or_path, model_cfg, section(cfg, "parallel"), cfg=cfg, train_cfg=train_cfg
    )
    model = maybe_apply_lora(model, cfg)
    # 设备放置：手写循环不走 Trainer，此前从未 .to()、模型全程驻留
    # CPU（GPU 空转）；anchor 在下方加载后同样 .to(device)
    device = resolve_train_device(cfg)
    model = model.to(device)

    anchor = None
    if stage_no == 2:
        anchor_path = rlcd_cfg.get("anchor_model")
        if not anchor_path:
            raise ValueError("rlcd.stage=2 需 rlcd.anchor_model 指向 stage 1 的产物（KL 锚）")
        anchor = load_causal_lm(
            str(anchor_path),
            model_cfg,
            section(cfg, "parallel"),
            cfg=cfg,
            train_cfg=train_cfg,
            frozen=True,  # KL 锚只做推理：跳过 fp32 提升，省一份主权重的主机内存（v9b OOM）
        )
        anchor = anchor.to(device)
        anchor.eval()
        for p in anchor.parameters():
            p.requires_grad_(False)
        print(f"[mfschat][rlcd] KL 锚（stage1 模型）: {anchor_path}")

    opt_ids_cache: dict[int, list[int]] = {}

    def option_ids(k: int) -> list[int]:
        if k not in opt_ids_cache:
            opt_ids_cache[k] = _option_token_ids(tokenizer, k)
        return opt_ids_cache[k]

    def sample_rationales(prompt: str) -> list[str]:
        ids = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **ids,
                max_new_tokens=max_rat,
                do_sample=True,
                temperature=temp,
                num_return_sequences=m_rat,
                pad_token_id=tokenizer.pad_token_id,
                logits_processor=[make_sampling_processor()],
            )
        texts = []
        for row in out:
            gen = tokenizer.decode(row[ids["input_ids"].shape[1] :], skip_special_tokens=True)
            if marker in gen:  # rationale 以标记收尾（标记由读出侧统一拼）
                gen = gen.split(marker)[0]
            texts.append(gen.strip())
        return texts

    def readout_logits(prompt: str, rationale: str, k: int) -> torch.Tensor:
        """prompt+rationale+marker 的末位 logits 中选项 token 的 (K,) 向量。"""
        text = prompt + rationale + ("\n" if rationale else "") + marker
        ids = tokenizer(text, return_tensors="pt").to(device)
        logits = model(**ids).logits[0, -1]
        return sanitize_logits(logits[option_ids(k)], tag="rlcd-readout")

    def rationale_logp(prompt: str, rationale: str, mdl) -> torch.Tensor:
        """log π_mdl(r | prompt)：rationale token 的 logprob 和（可微/不可微由 mdl 决定）。"""
        p_ids = tokenizer(prompt, return_tensors="pt")["input_ids"][0]
        r_ids = tokenizer(rationale, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        if len(r_ids) == 0:
            return torch.zeros((), device=device)
        full = torch.cat([p_ids, r_ids]).unsqueeze(0).to(device)
        logits = mdl(input_ids=full).logits[0]
        lp = stable_log_softmax(
            sanitize_logits(logits[len(p_ids) - 1 : -1], tag="rlcd-logp"), dim=-1
        )
        return lp.gather(-1, r_ids.to(device).unsqueeze(-1)).sum()

    def rule_reward(lg: torch.Tensor, target: int) -> torch.Tensor:
        """严格真值评分（输入为读出 logits，fp32 + log 空间计算）。"""
        if rule == "brier":  # J = 1 - ||u - e_y||^2
            u = stable_softmax(lg, dim=-1)
            onehot = F.one_hot(torch.tensor(target, device=u.device), num_classes=len(u)).float()
            return 1.0 - ((u - onehot) ** 2).sum()
        return stable_log_softmax(lg, dim=-1)[target]  # log score（log 空间精确值）

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=float(train_cfg["lr"]))
    epochs = int(train_cfg["epochs"])
    for ep in range(epochs):
        model.train()
        tot_reward, tot_acc, n_empty, n_all = 0.0, 0.0, 0, 0
        for it in items:
            prompt = rlcd_prompt(it["context"], it["options"])
            k = len(it["options"])
            rationales = sample_rationales(prompt)
            readouts, rewards = [], []
            for r in rationales:
                lg = readout_logits(prompt, r, k)
                u = stable_softmax(lg, dim=-1)
                readouts.append(lg)
                with torch.no_grad():
                    rewards.append(float(rule_reward(lg, it["target"])))
                    tot_acc += float(u.argmax().item() == it["target"])
                n_empty += int(not r)
                n_all += 1
            tot_reward += sum(rewards)
            # pathwise 损失：-mean J（梯度只经读出）
            losses = [-rule_reward(lg, it["target"]) for lg in readouts]
            loss = torch.stack(losses).mean()
            if stage_no == 2:
                kl_terms, logps = [], []
                for r in rationales:
                    lp_cur = rationale_logp(prompt, r, model)
                    with torch.no_grad():
                        lp_anc = rationale_logp(prompt, r, anchor)
                    logps.append(lp_cur)
                    kl_terms.append(beta * float((lp_cur - lp_anc).detach()))
                advs = loo_advantages(rewards, kl_terms)
                pg = torch.stack([a * lp for a, lp in zip(advs, logps, strict=True)]).mean()
                loss = loss - pg_w * pg
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            # 内存卫生：本題 M 份读出前向图在 backward 后只剩引用，及时
            # 释放，避免跨题残留把主机 RAM 峰值推过上限（v9b rc=137）
            del loss, readouts, losses
            gc.collect()
        n_q = max(n_all, 1)
        print(
            f"[mfschat][rlcd] epoch {ep + 1}/{epochs} 平均{rule}奖励 "
            f"{tot_reward / n_q:.4f}，读出准确率 {tot_acc / n_q:.3f}，"
            f"空 rationale 率 {n_empty / n_q:.3f}（塌缩监控）"
        )

    model.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"[mfschat][rlcd] 完成，模型已保存到 {cfg.output_dir}")

    if rlcd_cfg.get("calibrate", True):
        model.eval()
        lps, tgts = [], []
        with torch.no_grad():
            for it in items:
                prompt = rlcd_prompt(it["context"], it["options"])
                r = sample_rationales(prompt)[0]
                lg = readout_logits(prompt, r, len(it["options"]))
                lps.append(stable_log_softmax(lg, dim=-1).tolist())
                tgts.append(it["target"])
        t_fit, ece_b, ece_a = fit_temperature(lps, tgts)
        import json as _json
        import os as _os

        cal = {
            "temperature": t_fit,
            "ece_before": ece_b,
            "ece_after": ece_a,
            "method": "rlcd readout temperature (train items)",
        }
        with open(_os.path.join(cfg.output_dir, "calibration.json"), "w", encoding="utf-8") as f:
            _json.dump(cal, f, ensure_ascii=False, indent=2)
        print(f"[mfschat][rlcd] 校准：T={t_fit:.3f}，ECE {ece_b:.4f} -> {ece_a:.4f}")
