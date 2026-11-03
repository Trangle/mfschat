"""异步 GRPO stage：完全异步 rollout/training 解耦 + partial rollout。

参考 MiMo-v2.6 技术报告的异步 GRPO 形态，结合本仓 TIM 治理
（docs/train_inference_mismatch.md）：

- **解耦**：RolloutProducer（train/async_rollout.py）在后台持续
  采样：轨迹按段生成、完成打分入 RolloutBuffer；trainer 按组
  消费完整组（同 prompt 的 G 条），两侧只通过缓冲与权重同步点
  耦合。生成后端可插拔（mock / hf / vllm / sglang）。
- **partial rollout**：一条轨迹分多段生成，段间未完成的轨迹存
  samples 层 TrajectoryStore，跨 trainer step 复用、不丢弃；
  每段带 policy 版本戳。轨迹续跑能否跨权重版本由
  async.trajectory_version_mode 门控（默认 strict：钉死单版本，
  版本变了整条丢弃；sync：续跑前先同步；allow：旧行为，跨版本
  续跑靠逐段 IS 兜底）——IS 修得了梯度、修不了状态分布，故
  默认保守。
- **staleness 校正**：每段生成时记录行为 logp；trainer 用当前
  policy logp 与行为 logp 的逐 token 比率做重要性采样校正
  （async.is_mode / is_clip_min / is_clip_max，命名与 grpo 的
  vllm_is_* 对齐，语义同 TIS/MIS 谱系）；样本最旧段版本落后
  当前版本超过 async.max_staleness（默认 1）的整组在取批时
  丢弃（计数可见，见 RolloutBuffer.stats）。
- **IS 因子拆分**（接口已留，arXiv:2605.12070）：总 log 比率
  log p_cur − log p_beh 应拆为两项——训练-推理分布差
  （log p_train@beh版本 − log p_beh，同版本、异引擎）与策略
  过期（log p_cur − log p_train@beh版本，同引擎、异版本）。
  split_is_log_ratio 做此拆分；段上 train_token_logps（trainer
  侧 old logits）缺失时两项纠缠、不可分（missing old logits），
  样本带齐该字段时 loss stats 分开报告两项的 |log ratio|。
- **GAC 梯度对齐稳定器**（放宽 staleness 的路线，最小实现，
  async.gac.* 开关，默认关）：大 staleness（≥2）下只调大
  async.max_staleness 默认值不够——陈旧段的行为分布已漂移，
  其 PG 梯度方向与当前策略系统性失配。这里的 GAC 是按段级
  对齐度量做梯度缩放的最小可用版（题意源自 arXiv:2603.01501，
  全文算法未在此复刻，近似点见 gac_weight docstring）：用段内
  已记录的 log-ratio（当前 logp − 行为 logp）算离散度
  d = mean|lr| + std(lr)，段权重 w = floor + (1−floor)·
  exp(−kappa·d)，仅对版本落后 ≥ async.gac.min_staleness
  （默认 2）的段生效，与 IS 权重相乘后作用于 PG 项；权重为
  detached 标量，即纯梯度缩放，不改变 IS 的无偏校正目标，
  也同样修不了状态分布漂移（与 IS 同界）。开启后可把
  max_staleness 显式放宽到 2+ 再配合监控 mean_gac_weight。

为何新 stage 而非扩展 grpo：同步 grpo 走 TRL GRPOTrainer（生成
与训练在同一调用内串行），异步管线需要自有 producer/trainer
双循环与缓冲状态机，与 TRL 的 _generate_and_score_completions
契约不兼容；手写 stage 与 ppo/rlcd2 同构。奖励仍走 rewards 层
注册表（rl.reward_names），优势为组相对（中心化 + 可选 std
缩放），可选 k3 KL 锚冻结参考模型（async.beta）。

**验证边界**：本机无 GPU。CPU 已验证：mock/hf 后端下异步产消、
partial 分段与跨版本恢复、staleness 过滤与 IS 校正数值（单测）。
vLLM/SGLang 后端已按成熟项目设计实现（设计来源见
async_rollout 中 VllmBackend/SglangBackend 类注释），引擎边界
以 fake 对象单测覆盖，但未真机验证；真机吞吐/权重同步策略
不在本 stage 结论内。

cfg.extra 参数（-> 默认值）：
    async.backend: mock | hf | vllm | sglang -> hf（vllm/sglang 需 GPU，未真机验证）
    async.segment_tokens: int -> 64（partial rollout 段长）
    async.max_total_tokens: int -> rl.max_completion_length 或 512
    async.prompts_per_step: int -> train.batch_size 或 4（每步消费的组数）
    async.max_steps: int -> 按 epochs × ceil(组数/prompts_per_step)
    async.sync_interval: int -> 1（每 N 步把 policy 权重同步给 rollout 后端并递增版本）
    async.max_staleness: int -> 1（最旧段版本落后上限，超限整组丢弃；
        None 不限；显式传 2 仍可用）
    async.trajectory_version_mode: strict | sync | allow -> strict
        （轨迹续跑跨版本门控，语义见上文 partial rollout 条目）
    async.wait_timeout: float -> 30.0（每步等完整组的超时秒数）
    async.max_idle_rounds: int -> 3（连续等不到完整组的最大轮数，防死等）
    async.is_mode: none | token_clip | token_truncate | token_mask | sequence -> token_truncate
    async.is_clip_max / is_clip_min: float -> 依 mode（truncate 2.0；
        mask [0.5, 5.0]；clip [0.0, 10.0]）
    async.beta: float -> 0.0（k3 KL 系数，>0 时加载冻结参考模型）
    async.gac.enabled: bool -> False（GAC 稳定器开关，开启打印生效日志）
    async.gac.min_staleness: int -> 2（段版本落后达此值才被 GAC 缩放）
    async.gac.floor: float -> 0.1（GAC 权重下限，取值 [0, 1)）
    async.gac.kappa: float -> 1.0（GAC 离散度衰减系数，>= 0）
    async.scale_rewards: bool -> True（组优势除以组内 std，GRPO 口径）
    async.store_snapshot: str | None -> None（退出时把未完成轨迹快照
        写到该 json 路径，下次同路径自动恢复）
    rl.num_generations / temperature / top_p: 同 grpo
    rl.reward_names / reward_weights / reward_kwargs: 同 grpo（rewards 层注册表）
    train.lr -> 1e-6；train.epochs -> 1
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
    section,
)
from .base import StageConfig, register_stage

IS_MODES = ("none", "token_clip", "token_truncate", "token_mask", "sequence")

#: async.max_staleness 缺省值：最旧段版本落后当前版本的上限（保守口径）。
DEFAULT_MAX_STALENESS = 1

#: GAC 稳定器缺省参数（async.gac.* 可覆盖）。
GAC_DEFAULT_MIN_STALENESS = 2
GAC_DEFAULT_FLOOR = 0.1
GAC_DEFAULT_KAPPA = 1.0


def compute_advantages(
    samples, *, scale_rewards: bool = True, adv_clip: float | None = None
) -> list[float]:
    """组相对优势：按 group_id 分组，组内中心化（+可选 std 缩放/截断）。

    与输入 samples 一一对齐返回。组的 reward 缺失（None）按 0 计；
    单元素组优势恒 0（无组内对比信号）。
    """
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(samples):
        groups.setdefault(s.group_id, []).append(i)
    out = [0.0] * len(samples)
    for idxs in groups.values():
        rs = [float(samples[i].reward or 0.0) for i in idxs]
        mean = sum(rs) / len(rs)
        advs = [r - mean for r in rs]
        if scale_rewards and len(rs) > 1:
            var = sum(a * a for a in advs) / len(rs)
            std = var**0.5
            if std > 1e-8:
                advs = [a / (std + 1e-4) for a in advs]
        if adv_clip is not None:
            advs = [max(-adv_clip, min(adv_clip, a)) for a in advs]
        for i, a in zip(idxs, advs, strict=True):
            out[i] = a
    return out


def split_is_log_ratio(cur_logps, beh_logps, train_beh_logps=None):
    """把总 IS log 比率拆成两个语义因子（arXiv:2605.12070）。

    总比率 log p_cur − log p_beh 恒等拆为：
    - discrepancy（训练-推理分布差）= log p_train@beh版本 − log p_beh：
      同一行为版本下，trainer 侧重算的 old logp 与推理引擎产出的
      行为 logp 之差，度量数值层 TIM；
    - staleness（策略过期）= log p_cur − log p_train@beh版本：
      同一 trainer 侧，当前 policy 与行为版本之差。

    train_beh_logps（段上的 train_token_logps）缺失时返回
    (total, None, None)：两个因子纠缠、不可分开计量——这正是
    论文的 missing old logits 问题，此处只命名/留接口，不发明
    近似算法。返回值均为 detached 张量（或 None）。
    """
    total = (cur_logps - beh_logps).detach()
    if train_beh_logps is None:
        return total, None, None
    discrepancy = (train_beh_logps - beh_logps).detach()
    staleness = (cur_logps - train_beh_logps).detach()
    return total, discrepancy, staleness


def segment_divergence(log_ratio) -> float:
    """段级对齐离散度：d = mean(|lr|) + std(lr)（总体 std，detached）。

    log_ratio 为一段内逐 token 的 log p_cur − log p_beh。d = 0 当且
    仅当当前策略与行为策略在该段逐 token 完全一致（on-policy）；
    均值项度量系统性漂移、std 项度量段内抖动，两者任一变大都说明
    该段梯度与当前策略失配。空段 d = 0。
    """
    import torch

    lr = torch.as_tensor(log_ratio, dtype=torch.float64).detach().reshape(-1)
    if lr.numel() == 0:
        return 0.0
    return float(lr.abs().mean() + lr.std(unbiased=False))


def gac_weight(
    divergence: float,
    *,
    floor: float = GAC_DEFAULT_FLOOR,
    kappa: float = GAC_DEFAULT_KAPPA,
) -> float:
    """GAC 段权重：w = floor + (1 − floor) · exp(−kappa · d)。

    口径与近似点（本仓最小实现，非论文全文复刻）：TODO 注释
    （arXiv:2603.01501）只点题"GAC 类梯度对齐稳定器"，未给公式；
    这里取可落地的段级形式——对齐度量只用段上已记录的量
    （行为 logp 与当前 logp 的 log-ratio，见 segment_divergence），
    权重是 detached 标量、乘在 IS 校正后的 PG 项上，即对该段的
    梯度贡献做纯缩放：d = 0（版本差 0 且同分布）时 w = 1、无
    影响；d 越大 w 单调衰减并以 floor 为下限（不归零，保留最弱
    信号、避免整段梯度消失）。它不修正 IS 的估计目标，也不处理
    状态分布漂移（那是 trajectory_version_mode 的职责）。
    """
    import math

    if not 0.0 <= floor < 1.0:
        raise ValueError(f"gac floor 须在 [0, 1)，got {floor}")
    if kappa < 0.0:
        raise ValueError(f"gac kappa 须 >= 0，got {kappa}")
    d = max(0.0, float(divergence))
    return float(floor + (1.0 - floor) * math.exp(-kappa * d))


def gac_token_weights(
    cur_logps,
    beh_logps,
    segments,
    current_version: int | None,
    *,
    min_staleness: int = GAC_DEFAULT_MIN_STALENESS,
    floor: float = GAC_DEFAULT_FLOOR,
    kappa: float = GAC_DEFAULT_KAPPA,
):
    """逐 token GAC 权重（detached，与 cur_logps 同形状）+ 诊断。

    segments 为样本的 RolloutSegment 列表（段长/版本戳来源）。
    逐段门控：current_version − seg.policy_version >= min_staleness
    的段按其离散度缩放，其余段权重 1；current_version 为 None
    （无版本上下文）时全 1——不知陈旧度就不臆测缩放。段长与
    logps 总长对不齐时回退为整样本一段（版本取最旧段）。
    返回 (weights, {"mean": float, "n_scaled_segments": int})。
    """
    import torch

    total = cur_logps.numel()
    ones = torch.ones_like(cur_logps)
    if current_version is None or total == 0 or not segments:
        return ones, {"mean": 1.0, "n_scaled_segments": 0}
    spans = [(len(s.token_ids), int(s.policy_version)) for s in segments]
    if sum(n for n, _ in spans) != total:
        spans = [(total, min(v for _, v in spans))]
    log_ratio = (cur_logps - beh_logps).detach()
    out = ones.clone()
    n_scaled = 0
    weighted = 0.0
    pos = 0
    for n, ver in spans:
        if n > 0 and current_version - ver >= min_staleness:
            w = gac_weight(
                segment_divergence(log_ratio[pos : pos + n]), floor=floor, kappa=kappa
            )
            out[pos : pos + n] = w
            weighted += w * n
            if w < 1.0:
                n_scaled += 1
        else:
            weighted += float(n)
        pos += n
    return out, {"mean": weighted / total, "n_scaled_segments": n_scaled}


def parse_gac_config(raw) -> dict:
    """async.gac 子 dict -> 规范化 dict（enabled/min_staleness/floor/kappa）。

    raw 为 None/缺失即全默认（关闭）。floor/kappa 的取值域在这里
    提前校验（复用 gac_weight 的校验），避免训练中途才炸。
    """
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"async.gac 须为映射，got {type(raw).__name__}")
    cfg = {
        "enabled": bool(raw.get("enabled", False)),
        "min_staleness": int(raw.get("min_staleness", GAC_DEFAULT_MIN_STALENESS)),
        "floor": float(raw.get("floor", GAC_DEFAULT_FLOOR)),
        "kappa": float(raw.get("kappa", GAC_DEFAULT_KAPPA)),
    }
    gac_weight(0.0, floor=cfg["floor"], kappa=cfg["kappa"])  # 取值域校验
    return cfg


def is_weights(
    cur_logps, beh_logps, mode: str, clip_min=None, clip_max=None, train_beh_logps=None
):
    """重要性采样权重（返回 detached 张量，与 logps 同形状）。

    cur/beh 为当前 policy 与行为 policy 的逐 token logp。
    train_beh_logps 可选（trainer 侧 old logp）：传入时总比率经
    split_is_log_ratio 拆分后重组，数值与不拆分严格一致——拆分
    只为分开计量两因子，不改变权重。mode：
    - none：全 1（不校正，on-policy 同步采样时与普通 PG 等价）；
    - token_clip：比率 clamp 到 [clip_min or 0, clip_max or +inf]；
    - token_truncate（TIS）：比率截断到 clip_max（默认 2.0）；
    - token_mask（MIS）：比率落在 [clip_min or 0.5, clip_max or 5.0]
      外的 token 权重为 0；
    - sequence：序列级比率（几何平均）clamp 后整序共用（GSPO 式），
      返回标量张量（0 维），由 loss 组装时广播。
    """
    import torch

    if mode not in IS_MODES:
        raise ValueError(f"unknown is_mode {mode!r}, choose from {IS_MODES}")
    if mode == "none":
        return torch.ones_like(cur_logps)
    log_ratio, _, _ = split_is_log_ratio(cur_logps, beh_logps, train_beh_logps)
    if mode == "sequence":
        ratio = log_ratio.mean().exp()
        lo = 0.0 if clip_min is None else float(clip_min)
        hi = float("inf") if clip_max is None else float(clip_max)
        return ratio.clamp(lo, hi)
    ratio = log_ratio.exp()
    if mode == "token_clip":
        lo = 0.0 if clip_min is None else float(clip_min)
        hi = float("inf") if clip_max is None else float(clip_max)
        return ratio.clamp(lo, hi)
    if mode == "token_truncate":
        hi = 2.0 if clip_max is None else float(clip_max)
        return ratio.clamp_max(hi)
    # token_mask
    lo = 0.5 if clip_min is None else float(clip_min)
    hi = 5.0 if clip_max is None else float(clip_max)
    return torch.where((ratio >= lo) & (ratio <= hi), ratio, torch.zeros_like(ratio))


def token_logps(model, prompt_ids: list[int], token_ids: list[int], device):
    """当前 policy 对已生成 token 的逐 token logp（带梯度）。"""
    import torch
    import torch.nn.functional as F

    if not token_ids:
        return torch.zeros(0, device=device)
    p = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    r = torch.tensor(token_ids, dtype=torch.long, device=device)
    full = torch.cat([p, r]).unsqueeze(0)
    logits = model(input_ids=full).logits[0]
    lp = F.log_softmax(logits[len(prompt_ids) - 1 : -1].float(), dim=-1)
    return lp.gather(-1, r.unsqueeze(-1)).squeeze(-1)


def async_grpo_loss(
    model,
    samples,
    advantages: list[float],
    *,
    device,
    ref_model=None,
    beta: float = 0.0,
    is_mode: str = "token_truncate",
    is_clip_min=None,
    is_clip_max=None,
    gac: dict | None = None,
    current_version: int | None = None,
):
    """组装一个 batch 的异步 GRPO 损失，返回 (loss, stats)。

    每条样本：loss_i = -mean_t( w_t · A_i · logp_t )（sequence 模式
    w 为整序标量）；可选 KL：+ beta · mean_t k3(ref, cur)（需 ref_model）。
    stats 含 mean_is_weight / frac_masked / mean_abs_log_ratio，供
    监控校正强度与陈旧漂移；样本带齐 train_token_logps 时另含
    mean_abs_is_discrepancy / mean_abs_is_staleness（IS 两因子
    分开计量，见 split_is_log_ratio），缺失时不报告这两项。
    gac 为 async.gac 配置 dict（parse_gac_config 规范化或原始
    子 dict 均可）：enabled 时陈旧段的 IS 权重再乘 GAC 段权重
    （见 gac_token_weights，需同时给 current_version），stats
    另含 mean_gac_weight / n_gac_scaled_samples；未启用时本函数
    行为与无 GAC 时逐数值一致。
    """
    import torch

    if len(samples) != len(advantages):
        raise ValueError("samples 与 advantages 长度不一致")
    gac_cfg = parse_gac_config(gac) if gac is not None else {"enabled": False}
    pg_terms, kl_terms = [], []
    w_all, lr_all = [], []
    disc_all, stale_all = [], []  # IS 两因子（仅带 train logp 的样本）
    gac_means: list[float] = []
    n_gac_scaled = 0
    for s, adv in zip(samples, advantages, strict=True):
        cur = token_logps(model, s.prompt_ids, s.token_ids, device)
        if cur.numel() == 0:
            continue
        beh = torch.tensor(s.token_logps, dtype=torch.float32, device=device)
        train_beh_vals = getattr(s, "train_token_logps", None)
        train_beh = (
            None
            if train_beh_vals is None
            else torch.tensor(train_beh_vals, dtype=torch.float32, device=device)
        )
        w = is_weights(cur, beh, is_mode, is_clip_min, is_clip_max, train_beh)
        if gac_cfg["enabled"]:
            gw, gac_info = gac_token_weights(
                cur,
                beh,
                getattr(s, "segments", None) or [],
                current_version,
                min_staleness=gac_cfg["min_staleness"],
                floor=gac_cfg["floor"],
                kappa=gac_cfg["kappa"],
            )
            # sequence 模式 w 为整序标量：乘样本级 GAC 均值（token 加权）
            w = w * (gac_info["mean"] if w.dim() == 0 else gw)
            gac_means.append(gac_info["mean"])
            if gac_info["n_scaled_segments"]:
                n_gac_scaled += 1
        if w.dim() == 0:  # sequence 模式：标量权重作用于整序
            pg_terms.append(-(w * adv * cur).mean())
            w_all.append(w.detach().reshape(1))
        else:
            pg_terms.append(-(w * float(adv) * cur).mean())
            w_all.append(w.detach())
        total_lr, disc_lr, stale_lr = split_is_log_ratio(cur, beh, train_beh)
        lr_all.append(total_lr.abs())
        if disc_lr is not None and stale_lr is not None:
            disc_all.append(disc_lr.abs())
            stale_all.append(stale_lr.abs())
        if beta > 0.0 and ref_model is not None:
            with torch.no_grad():
                lp_ref = token_logps(ref_model, s.prompt_ids, s.token_ids, device)
            log_r = lp_ref - cur
            kl_terms.append((torch.exp(log_r.clamp_max(30.0)) - log_r - 1.0).mean())
    if not pg_terms:
        raise ValueError("batch 内无可训练 token（样本全为空生成）")
    loss = torch.stack(pg_terms).mean()
    if kl_terms:
        loss = loss + float(beta) * torch.stack(kl_terms).mean()
    w_cat = torch.cat(w_all) if w_all else torch.zeros(1)
    lr_cat = torch.cat(lr_all) if lr_all else torch.zeros(1)
    stats = {
        "mean_is_weight": float(w_cat.mean()),
        "frac_zero_weight": float((w_cat == 0).float().mean()),
        "mean_abs_log_ratio": float(lr_cat.mean()),
        "n_samples": len(pg_terms),
    }
    if disc_all and stale_all:
        stats["mean_abs_is_discrepancy"] = float(torch.cat(disc_all).mean())
        stats["mean_abs_is_staleness"] = float(torch.cat(stale_all).mean())
    if gac_cfg["enabled"]:
        stats["mean_gac_weight"] = (
            sum(gac_means) / len(gac_means) if gac_means else 1.0
        )
        stats["n_gac_scaled_samples"] = n_gac_scaled
    return loss, stats


def _make_scorer(rl_cfg: dict):
    """registry reward 名 -> producer scorer（(prompt, completion) -> float）。

    与 grpo stage 同口径：多个 reward 适配器按 reward_weights 加权和
    （配置为 dict 时按名取权，缺省等权）。
    """
    reward_names = rl_cfg.get("reward_names", ["math_accuracy"])
    adapters = make_reward_adapters(reward_names, rl_cfg.get("reward_kwargs", {}) or {})
    weights_cfg = rl_cfg.get("reward_weights")
    if isinstance(weights_cfg, dict):
        weights = [float(weights_cfg.get(n, 1.0)) for n in reward_names]
    elif weights_cfg:
        weights = [float(x) for x in weights_cfg]
    else:
        weights = [1.0] * len(adapters)

    def scorer(prompt_text: str, completion_text: str) -> float:
        total = 0.0
        for ad, w in zip(adapters, weights, strict=True):
            total += w * float(ad([prompt_text], [completion_text])[0])
        return total

    return scorer


@register_stage("async_grpo")
def run(cfg: StageConfig) -> None:
    import copy
    import json as _json
    import math as _math
    import os as _os

    import torch

    from mfschat.data.samples.rollout_buffer import RolloutBuffer, TrajectoryStore
    from mfschat.train.async_rollout import (
        TRAJECTORY_VERSION_MODES,
        HFBackend,
        MockBackend,
        RolloutProducer,
        SglangBackend,
        VllmBackend,
    )

    ac = section(cfg, "async")
    rl_cfg = section(cfg, "rl")
    model_cfg = section(cfg, "model")
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 1e-6)
    train_cfg.setdefault("epochs", 1)

    backend_name = str(ac.get("backend", "hf"))
    group_size = int(rl_cfg.get("num_generations", 8))
    segment_tokens = int(ac.get("segment_tokens", 64))
    max_total = int(ac.get("max_total_tokens", rl_cfg.get("max_completion_length", 512)))
    prompts_per_step = int(ac.get("prompts_per_step", train_cfg.get("batch_size", 4)))
    sync_interval = max(1, int(ac.get("sync_interval", 1)))
    max_staleness = ac.get("max_staleness", DEFAULT_MAX_STALENESS)
    max_staleness = None if max_staleness is None else int(max_staleness)
    version_mode = str(ac.get("trajectory_version_mode", "strict"))
    if version_mode not in TRAJECTORY_VERSION_MODES:
        raise ValueError(
            f"async.trajectory_version_mode 非法: {version_mode!r}, "
            f"choose from {TRAJECTORY_VERSION_MODES}"
        )
    wait_timeout = float(ac.get("wait_timeout", 30.0))
    max_idle = int(ac.get("max_idle_rounds", 3))
    is_mode = str(ac.get("is_mode", "token_truncate"))
    if is_mode not in IS_MODES:
        raise ValueError(f"async.is_mode 非法: {is_mode!r}, choose from {IS_MODES}")
    gac_cfg = parse_gac_config(ac.get("gac"))
    if gac_cfg["enabled"]:
        print(
            "[mfschat][async_grpo] GAC 梯度对齐稳定器已启用: "
            f"min_staleness={gac_cfg['min_staleness']}, floor={gac_cfg['floor']}, "
            f"kappa={gac_cfg['kappa']}（陈旧段按 log-ratio 离散度缩放梯度）"
        )
    beta = float(ac.get("beta", 0.0))
    snapshot_path = ac.get("store_snapshot")

    samples = load_samples(cfg)
    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = grpo_rows(samples, tokenizer)
    if not rows:
        raise ValueError("无有效 GRPO prompt（async_grpo 需 prompt 样本）")
    prompts = []
    for i, r in enumerate(rows):
        prompts.append(
            {
                "prompt_id": f"p{i}",
                "group_id": f"g{i}",
                "text": r["prompt"],
                "prompt_ids": tokenizer(r["prompt"])["input_ids"],
            }
        )
    print(
        f"[mfschat][async_grpo] prompt 组数: {len(prompts)}，"
        f"G={group_size}，backend={backend_name}"
    )

    policy = load_causal_lm(
        cfg.model_name_or_path, model_cfg, section(cfg, "parallel"), cfg=cfg, train_cfg=train_cfg
    )
    policy = maybe_apply_lora(policy, cfg)
    device = next(policy.parameters()).device

    ref = None
    if beta > 0.0:
        ref = copy.deepcopy(policy).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        # 冻结拷贝回铸到冻结 dtype，避免多占一份 fp32 主权重（见 _common）
        ref = match_frozen_dtype(ref, cfg, train_cfg)
        print("[mfschat][async_grpo] KL 参考模型已加载（冻结）")

    # ---- 生成后端：rollout 用独立权重副本，与 trainer 阶段性同步
    if backend_name == "mock":
        backend = MockBackend(
            vocab_size=len(tokenizer),
            eos_id=int(tokenizer.eos_token_id or 2),
            seed=int(ac.get("mock_seed", 0)),
            min_len=int(ac.get("mock_min_len", 8)),
            max_len=int(ac.get("mock_max_len", max_total)),
        )
    elif backend_name == "hf":
        rollout_model = copy.deepcopy(policy)
        # rollout 副本只做生成（HFBackend 全程 no_grad、logp 出口
        # .float()），权重由 sync_from 周期性从 policy 同步
        # （load_state_dict 跨 dtype 拷贝，回铸不影响同步）：回铸到
        # 冻结 dtype（fp16），免占一份 fp32 主权重的主机内存
        # （同 KL ref 口径，v9b rc=137 的同形态潜伏项）
        rollout_model = match_frozen_dtype(rollout_model, cfg, train_cfg)
        backend = HFBackend(rollout_model, tokenizer)
    elif backend_name == "vllm":
        backend = VllmBackend(cfg.model_name_or_path)  # 已实现，未真机验证（需 GPU）
    elif backend_name == "sglang":
        backend = SglangBackend(cfg.model_name_or_path)  # 已实现，未真机验证（需 GPU）
    else:
        raise ValueError(
            f"async.backend 非法: {backend_name!r}, choose from mock/hf/vllm/sglang"
        )

    scorer = _make_scorer(rl_cfg)

    # sync 模式的续跑前同步钩子：有 sync_from 的后端（hf/vllm/
    # sglang）调其已有权重同步入口把当前 policy 同步进 rollout
    # 侧；mock 无真实权重、无 sync_from，退化为后端计数钩子，
    # 只证明门控被触发，不假装真同步（见 sync_for_resume 注记）。
    def _resume_sync_hook(traj) -> None:
        sync_from = getattr(backend, "sync_from", None)
        if callable(sync_from):
            sync_from(policy)
            return
        hook = getattr(backend, "sync_for_resume", None)
        if callable(hook):
            hook(traj)

    buffer = RolloutBuffer(capacity=int(ac.get("buffer_capacity", 8192)))
    store = TrajectoryStore()
    if snapshot_path and _os.path.exists(snapshot_path):
        n_rec = store.restore(_json.loads(open(snapshot_path, encoding="utf-8").read()))
        print(f"[mfschat][async_grpo] 从快照恢复未完成轨迹 {n_rec} 条: {snapshot_path}")

    producer = RolloutProducer(
        backend,
        buffer,
        store,
        prompts,
        group_size=group_size,
        segment_tokens=segment_tokens,
        max_total_tokens=max_total,
        scorer=scorer,
        tokenizer=tokenizer,
        temperature=float(rl_cfg.get("temperature", 1.0)) or 1.0,
        top_p=float(rl_cfg.get("top_p", 1.0)),
        max_epochs=None,  # 持续采样，由 trainer 步数决定何时停
        trajectory_version_mode=version_mode,
        resume_sync_hook=_resume_sync_hook if version_mode == "sync" else None,
    )

    epochs = int(train_cfg["epochs"])
    default_steps = epochs * _math.ceil(len(prompts) / max(1, prompts_per_step))
    max_steps = int(ac.get("max_steps", default_steps))
    params = [p for p in policy.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=float(train_cfg["lr"]))

    version = 0
    backend.set_policy_version(version)
    producer.start()
    print(
        f"[mfschat][async_grpo] producer 已启动，max_steps={max_steps}，"
        f"sync_interval={sync_interval}，max_staleness={max_staleness}，"
        f"trajectory_version_mode={version_mode}"
    )
    idle = 0
    try:
        for step in range(1, max_steps + 1):
            batch = buffer.wait_groups(
                prompts_per_step,
                group_size,
                timeout=wait_timeout,
                current_version=version,
                max_staleness=max_staleness,
            )
            if not batch:
                idle += 1
                print(
                    f"[mfschat][async_grpo] step {step}: 等不到完整组 "
                    f"(idle {idle}/{max_idle})，buffer={buffer.stats()}"
                )
                if idle >= max_idle:
                    print("[mfschat][async_grpo] 连续空转达上限，提前结束")
                    break
                continue
            idle = 0
            advs = compute_advantages(
                batch, scale_rewards=bool(ac.get("scale_rewards", True))
            )
            loss, stats = async_grpo_loss(
                policy,
                batch,
                advs,
                device=device,
                ref_model=ref,
                beta=beta,
                is_mode=is_mode,
                is_clip_min=ac.get("is_clip_min"),
                is_clip_max=ac.get("is_clip_max"),
                gac=gac_cfg,
                current_version=version,
            )
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            mean_r = sum(float(s.reward or 0.0) for s in batch) / len(batch)
            mean_stale = sum(s.staleness(version) for s in batch) / len(batch)
            gac_note = (
                f" gac_w={stats['mean_gac_weight']:.3f}"
                f"(scaled {stats['n_gac_scaled_samples']})"
                if gac_cfg["enabled"]
                else ""
            )
            print(
                f"[mfschat][async_grpo] step {step}/{max_steps} loss={float(loss.detach()):.4f} "
                f"reward={mean_r:.4f} stale={mean_stale:.2f} "
                f"is_w={stats['mean_is_weight']:.3f} |logr|={stats['mean_abs_log_ratio']:.4f}"
                f"{gac_note} "
                f"buffer={buffer.stats()}"
            )
            if step % sync_interval == 0:
                version += 1
                # 有 sync_from 的后端（hf 拷副本 / vllm / sglang 推进
                # 引擎）把新权重同步给 rollout 侧；mock 无真实权重，
                # 只递增版本戳
                sync_from = getattr(backend, "sync_from", None)
                if callable(sync_from):
                    sync_from(policy)
                backend.set_policy_version(version)
    finally:
        producer.stop()
        if snapshot_path:
            snaps = store.snapshot()
            with open(snapshot_path, "w", encoding="utf-8") as f:
                _json.dump(snaps, f, ensure_ascii=False)
            print(f"[mfschat][async_grpo] 未完成轨迹快照 {len(snaps)} 条 -> {snapshot_path}")

    policy.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"[mfschat][async_grpo] 完成，最终 policy 版本 {version}，模型已保存到 {cfg.output_dir}")


__all__ = [
    "DEFAULT_MAX_STALENESS",
    "GAC_DEFAULT_FLOOR",
    "GAC_DEFAULT_KAPPA",
    "GAC_DEFAULT_MIN_STALENESS",
    "IS_MODES",
    "async_grpo_loss",
    "compute_advantages",
    "gac_token_weights",
    "gac_weight",
    "is_weights",
    "parse_gac_config",
    "run",
    "segment_divergence",
    "split_is_log_ratio",
    "token_logps",
]
