"""CPO stage：对比偏好优化（DPO 式偏好损失 + chosen NLL 锚）。

论文：Contrastive Preference Optimization（arXiv 2401.08417）。
loss = -log σ(β·((lp_c - lp_ref_c) - (lp_r - lp_ref_r)))
       + nll_coef · (-lp_c / len_c)
其中 lp 为 response 段的 sum logp（DPO 同口径）；NLL 项即论文的 BC
正则，把策略锚在 chosen 分布上，防止偏好优化把 chosen 概率也压低。

参考模型可选：
- cpo.ref_model 给出路径时，加载一份冻结副本作 ref（标准 DPO 式参考；
  设为与 model.model_name_or_path 相同即以 SFT 权重为参考）；
- 不给则 lp_ref 恒为 0，退化为仅相对 logp 差 + NLL 的无参考形式。

配置段 cpo: {beta: 0.1, nll_coef: 1.0, ref_model: null}
数据：dpo_pairwise（prompt/chosen/rejected），与 dpo/orpo/simpo 共用 dpo_rows。
"""

from __future__ import annotations

from ._common import (
    build_training_args,
    dpo_rows,
    load_causal_lm,
    load_samples,
    load_tokenizer,
    maybe_apply_lora,
    maybe_muon_optimizers,
    section,
    train_with_resume,
)
from ._pref import pref_collator, tokenize_pref_pair
from .base import StageConfig, register_stage


def _sum_logps(logits, labels):
    """logits [B,T,V], labels [B,T]（-100 mask）-> (每条 response 的 sum logp, token 数)。"""
    import torch.nn.functional as F

    logp = F.log_softmax(logits.float(), dim=-1)
    token_logp = logp.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    mask = (labels != -100).float()
    return (token_logp * mask).sum(dim=-1), mask.sum(dim=-1)


def cpo_loss(
    sum_logp_c,
    sum_logp_r,
    len_c,
    *,
    beta: float = 0.1,
    nll_coef: float = 1.0,
    sum_ref_logp_c=None,
    sum_ref_logp_r=None,
):
    """CPO 总损失 -> (total, pref, nll)，均为 batch mean 后的标量。

    sum_logp_* 为 response 段 sum logp [B]；len_c 为 chosen 的 token 数 [B]。
    ref 两项同传或同缺：缺失时 lp_ref = 0（无参考退化形式）。
    """
    import torch.nn.functional as F

    if sum_ref_logp_c is None:
        logits = sum_logp_c - sum_logp_r
    else:
        logits = (sum_logp_c - sum_ref_logp_c) - (sum_logp_r - sum_ref_logp_r)
    pref = -F.logsigmoid(beta * logits).mean()
    nll = -(sum_logp_c / len_c.clamp(min=1)).mean()
    return pref + nll_coef * nll, pref, nll


@register_stage("cpo")
def run(cfg: StageConfig) -> None:
    import torch
    from torch.utils.data import Dataset as TorchDataset
    from transformers import Trainer

    data_cfg = section(cfg, "data")
    model_cfg = section(cfg, "model")
    cpo_cfg = section(cfg, "cpo")
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 8e-6)  # 偏好优化常用小 lr（与 orpo/simpo 一致）
    train_cfg.setdefault("epochs", 1)

    beta: float = float(cpo_cfg.get("beta", 0.1))
    nll_coef: float = float(cpo_cfg.get("nll_coef", 1.0))
    ref_path = cpo_cfg.get("ref_model") or None
    max_length: int = int(data_cfg.get("max_length", 4096))

    samples = load_samples(cfg)
    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    rows = dpo_rows(samples, tokenizer)
    if not rows:
        raise ValueError("无有效 CPO 样本（需要 chosen/rejected 对）")
    print(
        f"[mfschat][cpo] 样本数: {len(rows)}，beta={beta} nll_coef={nll_coef} "
        f"ref_model={ref_path or '无（退化形式）'}"
    )

    feats = [
        tokenize_pref_pair(
            tokenizer, r["prompt"], r["chosen"], r["rejected"], max_length=max_length
        )
        for r in rows
    ]

    model = load_causal_lm(
        cfg.model_name_or_path, model_cfg, section(cfg, "parallel"), cfg=cfg, train_cfg=train_cfg
    )
    model = maybe_apply_lora(model, cfg)

    ref_model = None
    if ref_path:
        ref_model = load_causal_lm(
            ref_path,
            model_cfg,
            section(cfg, "parallel"),
            cfg=cfg,
            train_cfg=train_cfg,
            frozen=True,  # 参考模型只做推理：跳过 fp32 提升，省主机内存（v9b OOM 口径）
        )
        ref_model.requires_grad_(False)
        ref_model.eval()

    args = build_training_args(cfg, train_cfg)
    args.remove_unused_columns = False

    class _ListDataset(TorchDataset):
        def __init__(self, feats):
            self.feats = feats

        def __len__(self):
            return len(self.feats)

        def __getitem__(self, i):
            return self.feats[i]

    class CPOTrainer(Trainer):
        def __init__(self, *a, ref_model=None, **kw):
            super().__init__(*a, **kw)
            self._ref = ref_model

        def _seq_logps(self, model, inputs, prefix):
            out = model(
                input_ids=inputs[f"{prefix}_input_ids"],
                attention_mask=inputs[f"{prefix}_attention_mask"],
            )
            return _sum_logps(out.logits, inputs[f"{prefix}_labels"])

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            lp_c, len_c = self._seq_logps(model, inputs, "chosen")
            lp_r, _ = self._seq_logps(model, inputs, "rejected")
            ref_c = ref_r = None
            if self._ref is not None:
                dev = inputs["chosen_input_ids"].device
                if next(self._ref.parameters()).device != dev:
                    self._ref.to(dev)
                with torch.no_grad():
                    ref_c, _ = self._seq_logps(self._ref, inputs, "chosen")
                    ref_r, _ = self._seq_logps(self._ref, inputs, "rejected")
            loss, pref, nll = cpo_loss(
                lp_c,
                lp_r,
                len_c,
                beta=beta,
                nll_coef=nll_coef,
                sum_ref_logp_c=ref_c,
                sum_ref_logp_r=ref_r,
            )
            margin = lp_c - lp_r
            if ref_c is not None:
                margin = margin - (ref_c - ref_r)
            self._last_metrics = {
                "pref": pref.detach(),
                "nll": nll.detach(),
                "acc": (margin > 0).float().mean().detach(),
                "margin": margin.mean().detach(),
            }
            return (loss, None) if return_outputs else loss

        def log(self, logs, *a, **kw):
            if getattr(self, "_last_metrics", None):
                logs.update({f"cpo_{k}": v.item() for k, v in self._last_metrics.items()})
            return super().log(logs, *a, **kw)

    trainer = CPOTrainer(
        model=model,
        args=args,
        train_dataset=_ListDataset(feats),
        data_collator=pref_collator,
        ref_model=ref_model,
        **maybe_muon_optimizers(model, train_cfg),
    )
    train_with_resume(trainer, cfg, train_cfg)
    trainer.save_model(cfg.output_dir)
    print(f"[mfschat][cpo] 完成，模型已保存到 {cfg.output_dir}")
