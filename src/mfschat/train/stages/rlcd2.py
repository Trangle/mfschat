"""RLCD2 stage：Δ 评分奖励的组相对 trace 级 RL（本项目内部命名）。

配方（盘点定稿 2026-10-22，非已发表论文名，勿当论文引用）：
冻结参考模型双读出 + 思考增益奖励 + 组相对优势 + k3 KL 正则。
与 rlcd stage（OpenJev-RLCD Algorithm 1：pathwise 读出梯度 + LOO +
PG 降权）的区别：本 stage 不走读出梯度，只强化 trace 本身——奖励
来自"思考前/后同一冻结模型的读出评分差"，是决策模型学"何时思考、
如何思考"的 RL 闭环；推理侧对应 serve.decide 的 Read-or-Think 门控。

流程（每题）：
1. 冻结参考模型算 p0（直接读出，build_option_sequences 续写打分，
   与 serve Decider 同口径）；max p0 >= gate 的题跳过（训练门限与
   推理门控 g 同一配置，默认 0.9，见 data.rewards.rlcd2）。
2. policy 采样 G 条 trace（rlcd_prompt 渲染，与 rsft/serve 一致）；
   冻结模型对每条 trace 做 Think 读出（marker 后字母分布）得 p1。
3. 奖励 r = S(p1,t) - S(p0,t) - λ·max(0, |τ|-B)（data.rewards.rlcd2
   .rlcd2_reward；B=3072、λ=1e-4、trace<=8 token 置零）。
4. 优势：组内中心化、截断 ±5、不除 std；损失 =
   -mean_i A_i · logπ(τ_i) + kl_coef · mean_t k3(π_ref, π_θ)，
   k3 在 trace token 上逐 token 算（data.rewards.rlcd2.kl_k3 的
   张量同式），锚住冻结参考模型防 trace 塌缩/漂移。

前提：policy 与参考模型应是 rsft 产物（会产 trace、会读出）；
冷启动（基座）跑本 stage，p1 读出无意义。

cfg.extra 参数（-> 默认值）：
    rlcd2.ref_model: str -> 同 model_name_or_path（冻结副本）
    rlcd2.rule: str|dict -> "brier"（scoring_rules 任一规则/复合）
    rlcd2.num_traces: int -> 4
    rlcd2.gate: float -> 0.9 ; rlcd2.budget: int -> 3072
    rlcd2.lam: float -> 1e-4 ; rlcd2.min_trace_tokens: int -> 8
    rlcd2.adv_clip: float -> 5.0 ; rlcd2.kl_coef: float -> 0.04
    rlcd2.temperature: float -> 1.0（trace 采样温度）
    rlcd2.max_trace_length: int -> 1024（生成上限；奖励预算 B 独立）
    rlcd2.marker: str -> "Answer:"
    rlcd2.calibrate: bool -> True（训后以 p1 读出拟合温度，连同
        gate_threshold 写 calibration.json，serve 自动加载）
    train.lr -> 1e-6 ; train.epochs -> 1
数据：decision 格式（state + questions），复用 decision_items。
"""

from __future__ import annotations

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
from .rlcd import _option_token_ids, rlcd_prompt


def _direct_probs(model, tokenizer, context: str, options: list[str], device):
    """冻结/任意模型的直接分布 p0：选项续写 logprob softmax（Decider 同口径）。"""
    import torch

    from mfschat.serve.decide import build_option_sequences
    from mfschat.train.stable_losses import stable_log_softmax, stable_softmax

    built = build_option_sequences(tokenizer, context, options)
    seqs = [b[0] for b in built]
    opt_lens = [b[1] for b in built]
    maxlen = max(len(s) for s in seqs)
    pad_id = tokenizer.pad_token_id
    input_ids = torch.tensor(
        [[pad_id] * (maxlen - len(s)) + s for s in seqs], dtype=torch.long, device=device
    )
    attn = torch.tensor(
        [[0] * (maxlen - len(s)) + [1] * len(s) for s in seqs], dtype=torch.long, device=device
    )
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attn).logits
    logp = stable_log_softmax(sanitize_logits(logits, tag="rlcd2-direct"), dim=-1)
    out = []
    for i, s in enumerate(seqs):
        start = maxlen - len(s)
        total = 0.0
        for j in range(len(s) - opt_lens[i], len(s)):
            total += float(logp[i, start + j - 1, s[j]])
        out.append(total)
    scores = sanitize_logits(torch.tensor(out), tag="rlcd2-direct")
    return stable_softmax(scores, dim=-1).tolist()


def _readout_probs(model, tokenizer, prompt: str, trace: str, opt_ids, device, marker: str):
    """Think 读出 p1：prompt+trace+marker 末位 logits 的选项分布（无梯度）。"""
    import torch

    from mfschat.train.stable_losses import stable_softmax

    text = prompt + trace + ("\n" if trace else "") + marker
    ids = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**ids).logits[0, -1]
    probs = stable_softmax(sanitize_logits(logits[opt_ids], tag="rlcd2-readout"), dim=-1)
    return probs.tolist()


def _trace_token_logps(model, tokenizer, prompt: str, trace: str, device):
    """trace 逐 token 的 log π_model（张量，梯度由 model 决定）。"""
    import torch

    from mfschat.train.stable_losses import stable_log_softmax

    p_ids = tokenizer(prompt, return_tensors="pt")["input_ids"][0]
    r_ids = tokenizer(trace, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    if len(r_ids) == 0:
        return torch.zeros(0, device=device)
    full = torch.cat([p_ids, r_ids]).unsqueeze(0).to(device)
    logits = model(input_ids=full).logits[0]
    lp = stable_log_softmax(sanitize_logits(logits[len(p_ids) - 1 : -1], tag="rlcd2-logp"), dim=-1)
    return lp.gather(-1, r_ids.to(device).unsqueeze(-1)).squeeze(-1)


@register_stage("rlcd2")
def run(cfg: StageConfig) -> None:
    import gc

    import torch

    from mfschat.data.rewards.rlcd2 import (
        RLCD2_ADV_CLIP,
        RLCD2_BUDGET_TOKENS,
        RLCD2_GATE_THRESHOLD,
        RLCD2_LENGTH_PENALTY,
        RLCD2_MIN_TRACE_TOKENS,
        group_advantages,
        passes_gate,
        rlcd2_reward,
        trace_token_count,
    )
    from mfschat.train.scoring_rules import fit_temperature

    from .decision import decision_items

    rc = section(cfg, "rlcd2")
    model_cfg = section(cfg, "model")
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 1e-6)
    train_cfg.setdefault("epochs", 1)
    rule = rc.get("rule", "brier")
    g_traces = int(rc.get("num_traces", 4))
    gate = float(rc.get("gate", RLCD2_GATE_THRESHOLD))
    budget = int(rc.get("budget", RLCD2_BUDGET_TOKENS))
    lam = float(rc.get("lam", RLCD2_LENGTH_PENALTY))
    min_tt = int(rc.get("min_trace_tokens", RLCD2_MIN_TRACE_TOKENS))
    adv_clip = float(rc.get("adv_clip", RLCD2_ADV_CLIP))
    kl_coef = float(rc.get("kl_coef", 0.04))
    temp = float(rc.get("temperature", 1.0))
    max_trace = int(rc.get("max_trace_length", 1024))
    marker = str(rc.get("marker", "Answer:"))

    samples = load_samples(cfg)
    items = [it for it in decision_items(samples) if 2 <= len(it["options"]) <= 26]
    if not items:
        raise ValueError("无有效 RLCD2 题目（需 decision 格式：state + questions）")
    print(f"[mfschat][rlcd2] 题目 {len(items)}，G={g_traces}，rule={rule}，gate={gate}")

    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_causal_lm(
        cfg.model_name_or_path, model_cfg, section(cfg, "parallel"), cfg=cfg, train_cfg=train_cfg
    )
    model = maybe_apply_lora(model, cfg)
    # 设备放置：手写循环不走 Trainer，此前从未 .to()、模型全程驻留
    # CPU（2026-11-01 Colab v9d 实测纯 CPU 跑 2074s）；ref 在下方
    # 加载后同样 .to(device)
    device = resolve_train_device(cfg)
    model = model.to(device)

    ref_path = str(rc.get("ref_model") or cfg.model_name_or_path)
    ref = load_causal_lm(
        ref_path,
        model_cfg,
        section(cfg, "parallel"),
        cfg=cfg,
        train_cfg=train_cfg,
        frozen=True,  # 冻结参考只做读出推理：跳过 fp32 提升，省一份主权重的主机内存（v9b OOM）
    )
    ref = ref.to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    print(f"[mfschat][rlcd2] 冻结参考模型: {ref_path}")

    opt_ids_cache: dict[int, list[int]] = {}

    def option_ids(k: int):
        if k not in opt_ids_cache:
            opt_ids_cache[k] = _option_token_ids(tokenizer, k)
        return torch.tensor(opt_ids_cache[k], device=device)

    def sample_traces(prompt: str) -> list[str]:
        ids = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **ids,
                max_new_tokens=max_trace,
                do_sample=True,
                temperature=temp,
                num_return_sequences=g_traces,
                pad_token_id=tokenizer.pad_token_id,
                logits_processor=[make_sampling_processor()],
            )
        texts = []
        for row in out:
            gen = tokenizer.decode(row[ids["input_ids"].shape[1] :], skip_special_tokens=True)
            if marker in gen:
                gen = gen.split(marker)[0]
            texts.append(gen.strip())
        return texts

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=float(train_cfg["lr"]))
    epochs = int(train_cfg["epochs"])
    cal_lps: list[list[float]] = []
    cal_tgts: list[int] = []
    for ep in range(epochs):
        model.train()
        tot_r, tot_acc, n_tr, n_skip, n_empty = 0.0, 0.0, 0, 0, 0
        for it in items:
            prompt = rlcd_prompt(it["context"], it["options"])
            k = len(it["options"])
            p0 = _direct_probs(ref, tokenizer, it["context"], it["options"], device)
            if not passes_gate(p0, gate):
                n_skip += 1
                continue
            traces = sample_traces(prompt)
            rewards: list[float] = []
            p1s: list[list[float]] = []
            for tr in traces:
                p1 = _readout_probs(ref, tokenizer, prompt, tr, option_ids(k), device, marker)
                p1s.append(p1)
                ntok = trace_token_count(tr, tokenizer)
                rewards.append(
                    rlcd2_reward(
                        p0,
                        p1,
                        it["target"],
                        ntok,
                        rule=rule,
                        budget=budget,
                        lam=lam,
                        min_trace_tokens=min_tt,
                    )
                )
                tot_acc += float(max(range(k), key=lambda i: p1[i]) == it["target"])
                n_empty += int(not tr)
                n_tr += 1
            tot_r += sum(rewards)
            if p1s:
                import math as _math

                cal_lps.append([_math.log(max(v, 1e-9)) for v in p1s[0]])
                cal_tgts.append(it["target"])
            advs = group_advantages(rewards, adv_clip)
            # 损失：-mean A_i·logπ(τ_i) + kl_coef · mean_t k3（trace token 上）
            pg_terms, kl_terms = [], []
            for tr, adv in zip(traces, advs, strict=True):
                lp_cur = _trace_token_logps(model, tokenizer, prompt, tr, device)
                if lp_cur.numel() == 0:
                    continue
                pg_terms.append(adv * lp_cur.sum())
                with torch.no_grad():
                    lp_ref = _trace_token_logps(ref, tokenizer, prompt, tr, device)
                log_r = lp_ref - lp_cur
                kl_terms.append((torch.exp(log_r.clamp_max(30.0)) - log_r - 1.0).mean())
            if not pg_terms:
                continue
            loss = -torch.stack(pg_terms).mean()
            if kl_terms:
                loss = loss + kl_coef * torch.stack(kl_terms).mean()
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            # 内存卫生：本題 G 条 trace 的 logp 图及时释放，避免跨题
            # 残留把主机 RAM 峰值推过上限（v9b rc=137）
            del loss, pg_terms, kl_terms
            gc.collect()
        n = max(n_tr, 1)
        print(
            f"[mfschat][rlcd2] epoch {ep + 1}/{epochs} 平均奖励 {tot_r / n:.4f}，"
            f"Think 读出准确率 {tot_acc / n:.3f}，门限跳过 {n_skip} 题，"
            f"空 trace 率 {n_empty / n:.3f}（塌缩监控）"
        )

    model.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"[mfschat][rlcd2] 完成，模型已保存到 {cfg.output_dir}")

    if rc.get("calibrate", True) and cal_lps:
        t_fit, ece_b, ece_a = fit_temperature(cal_lps, cal_tgts)
        import json as _json
        import os as _os

        cal = {
            "temperature": t_fit,
            "ece_before": ece_b,
            "ece_after": ece_a,
            "gate_threshold": gate,
            "method": "rlcd2 p1 readout temperature (train items) + gate",
        }
        with open(_os.path.join(cfg.output_dir, "calibration.json"), "w", encoding="utf-8") as f:
            _json.dump(cal, f, ensure_ascii=False, indent=2)
        print(f"[mfschat][rlcd2] 校准：T={t_fit:.3f}，ECE {ece_b:.4f} -> {ece_a:.4f}，gate={gate}")


__all__ = ["run"]
