"""MOPD stage：Multi-teacher On-Policy Distillation.

"先分专家、再统一"：每个领域一个 RL/SFT 专家老师，按 prompt 的
domain 路由到对应老师，在学生自己的 rollout 上做 OPD 蒸馏
（MiMo-V2-Flash / DeepSeek-V4 / GLM-5 的能力整合范式）。

MOPD² 对齐（MiMo-V2.6, arXiv:2610.11959, §5.6）：除上面的
Standard MOPD（学生自主完整 rollout）外，支持 prefix-conditioned
模式——mopd.prefix_expand=true 时，先用
data.samples.prefixes.expand_turn_prefixes 把多轮轨迹展开为逐轮
历史前缀（prefix_source=teacher 为 Teacher-Prefix OPD，=sft 为
SFT-Prefix OPD），学生从每个前缀只生成一轮、由领域老师在同一
历史上做 token 级监督。

实现要点（TRL DistillationTrainer 之上）：
- 数据集行带 "domain" 列（取 sample.meta["domain"]，缺省 default_domain）；
- 自定义 batch sampler 保证每个 generation batch domain-pure；
- _generate_and_score_completions 透传 "domain"（TRL 的 shuffle/split
  对 list 列保持对齐，见 trl.trainer.utils）；
- _prepare_inputs 按 batch 的 domain 切换 self.teacher_model。

cfg.extra 参数（-> 默认值）：
    mopd.teachers: {domain: 模型路径/HF id}（必填，至少一个）
    mopd.default_domain: str -> "default"（无 domain 样本的归属；也作为
        trainer 初始化时的主 teacher）
    mopd.prefix_expand: bool -> False（MOPD² 前缀模式）
    mopd.prefix_source: teacher | sft -> sft（前缀来源标注）
    mopd.prefix_max_completion_length: int -> 缺省沿用 max_completion_length
        （前缀模式下学生只生成一轮，通常应更短）
    mopd.beta / temperature / max_completion_length / top_p / top_k /
        min_p / repetition_penalty / use_vllm：同 opd stage
    model.* / data.* / lora.* / train.* / parallel.*：同 opd stage
"""

from __future__ import annotations

from collections import Counter

from ._common import (
    base_args_dict,
    build_config,
    build_training_args,
    load_causal_lm,
    load_samples,
    load_tokenizer,
    maybe_apply_lora,
    maybe_muon_optimizers,
    msgs_to_dicts,
    render_chat,
    section,
    train_with_resume,
)
from .base import StageConfig, register_stage


class DomainBatchSampler:
    """产生 domain-pure 的 batch index 序列（纯 Python，无 torch 依赖）.

    每个 generation batch 内全部样本同属一个 domain；每个 batch 连续重复
    `repeat` 次（对应 TRL 的 grad_accum 复用已生成 completion 的逻辑）。
    """

    def __init__(
        self,
        domains: list[str],
        batch_size: int,
        repeat: int = 1,
        seed: int = 42,
        shuffle: bool = True,
    ):
        self.domains = list(domains)
        self.batch_size = max(1, int(batch_size))
        self.repeat = max(1, int(repeat))
        self.seed = seed
        self.shuffle = shuffle

    def _batches(self) -> list[list[int]]:
        import random

        rng = random.Random(self.seed)
        by_domain: dict[str, list[int]] = {}
        for i, d in enumerate(self.domains):
            by_domain.setdefault(d, []).append(i)
        batches: list[list[int]] = []
        for idxs in by_domain.values():
            if self.shuffle:
                rng.shuffle(idxs)
            for s in range(0, len(idxs), self.batch_size):
                chunk = idxs[s : s + self.batch_size]
                if chunk:
                    batches.append(chunk)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        for b in self._batches():
            for _ in range(self.repeat):
                yield b

    def __len__(self):
        return (
            sum(
                (len(v) + self.batch_size - 1) // self.batch_size
                for v in _group_indices(self.domains).values()
            )
            * self.repeat
        )


def _group_indices(domains: list[str]) -> dict[str, list[int]]:
    by_domain: dict[str, list[int]] = {}
    for i, d in enumerate(domains):
        by_domain.setdefault(d, []).append(i)
    return by_domain


def _mopd_rows(samples, tokenizer, default_domain: str) -> list[dict]:
    rows = []
    for s in samples:
        prompt = s.prompt or render_chat(msgs_to_dicts(s.messages), tokenizer, True)
        if not prompt.strip():
            continue
        domain = (s.meta or {}).get("domain", default_domain) or default_domain
        rows.append({"prompt": prompt, "domain": str(domain)})
    return rows


@register_stage("mopd")
def run(cfg: StageConfig) -> None:
    from datasets import Dataset
    from trl import DistillationConfig, DistillationTrainer
    from trl.models import prepare_deepspeed

    data_cfg = section(cfg, "data")
    model_cfg = section(cfg, "model")
    mopd_cfg = section(cfg, "mopd")
    opd_cfg = section(cfg, "opd")  # 允许复用 opd.* 超参
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 1e-6)
    train_cfg.setdefault("epochs", 3)

    teachers: dict[str, str] = dict(mopd_cfg.get("teachers") or {})
    if not teachers:
        raise ValueError("mopd.teachers 必填：{domain: 模型路径/HF id}")
    default_domain = str(mopd_cfg.get("default_domain", "default"))
    if default_domain not in teachers:
        # 默认 domain 取第一个老师
        default_domain = next(iter(teachers))
        print(f"[mfschat][mopd] default_domain 缺省，用第一个老师: {default_domain}")

    def _get(key, default=None):
        return mopd_cfg.get(key, opd_cfg.get(key, default))

    samples = load_samples(cfg)
    prefix_expand = bool(mopd_cfg.get("prefix_expand"))
    if prefix_expand:
        from mfschat.data.samples.prefixes import expand_turn_prefixes

        prefix_source = str(mopd_cfg.get("prefix_source", "sft"))
        samples = expand_turn_prefixes(samples, prefix_source)
        print(f"[mfschat][mopd] MOPD² 前缀展开（{prefix_source}）: {len(samples)} 条前缀样本")
    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    rows = _mopd_rows(samples, tokenizer, default_domain)
    if not rows:
        raise ValueError("无有效 MOPD prompt")
    max_plen = data_cfg.get("max_length", 2048)
    for r in rows:
        ids = tokenizer(r["prompt"], truncation=True, max_length=max_plen)["input_ids"]
        r["prompt"] = tokenizer.decode(ids, skip_special_tokens=False)
    known = set(teachers)
    n_routed = sum(1 for r in rows if r["domain"] in known)
    print(
        f"[mfschat][mopd] prompt 数: {len(rows)}（{n_routed} 条命中老师 domain,"
        f" 其余走 {default_domain}），老师: {list(teachers)}"
    )

    model = load_causal_lm(
        cfg.model_name_or_path, model_cfg, section(cfg, "parallel"), cfg=cfg, train_cfg=train_cfg
    )
    model = maybe_apply_lora(model, cfg)

    # 老师模型全部在 stage 侧加载（冻结拷贝：frozen=True 跳过 fp32
    # 提升、经 _resolve_dtype 能力门解析，省主机内存——见 _common 的
    # v9b OOM 注记）
    teacher_models = {}
    for domain, path in teachers.items():
        print(f"[mfschat][mopd] 加载老师 [{domain}]: {path}")
        teacher_models[domain] = load_causal_lm(
            path,
            model_cfg,
            section(cfg, "parallel"),
            cfg=cfg,
            train_cfg=train_cfg,
            frozen=True,
        )

    base_args = build_training_args(cfg, train_cfg)
    distill_kwargs = dict(
        **base_args_dict(base_args),
        beta=float(_get("beta", 0.5)),
        temperature=float(_get("temperature", 1.0)),
        max_completion_length=int(
            mopd_cfg.get("prefix_max_completion_length", _get("max_completion_length", 512))
            if prefix_expand
            else _get("max_completion_length", 512)
        ),
        top_p=_get("top_p", 1.0),
        top_k=_get("top_k", 0),
        min_p=_get("min_p"),
        repetition_penalty=float(_get("repetition_penalty", 1.0)),
        use_vllm=bool(_get("use_vllm", False)),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
    )
    args = build_config(DistillationConfig, distill_kwargs, "mopd")

    class MOPDDistillationTrainer(DistillationTrainer):
        """按 batch domain 切换 teacher 的 OPD 训练器."""

        def __init__(self, *a, domain_teacher_models: dict, default_domain: str, **kw):
            self._mopd_default_domain = default_domain
            self._mopd_extra_paths = {}  # 占位，实际模型由 stage 传入
            super().__init__(*a, teacher_model=domain_teacher_models[default_domain], **kw)
            # 主老师已被基类 prepare；其余老师同样处理
            self._domain_teachers = {default_domain: self.teacher_model}
            try:
                main_device = next(self.teacher_model.parameters()).device
            except StopIteration:
                main_device = None
            for domain, tm in domain_teacher_models.items():
                if domain == default_domain:
                    continue
                if self.is_deepspeed_enabled:
                    tm = prepare_deepspeed(tm, self.accelerator)
                elif main_device is not None:
                    tm = tm.to(main_device)
                self._domain_teachers[domain] = tm
            self._mopd_warned_mixed = False

        def _generate_and_score_completions(self, inputs):
            out = super()._generate_and_score_completions(inputs)
            # inputs 是 list[dict]；domain 透传，后续 shuffle/split 保持对齐
            out["domain"] = [x.get("domain", self._mopd_default_domain) for x in inputs]
            return out

        def _prepare_inputs(self, generation_batch):
            inputs = super()._prepare_inputs(generation_batch)
            domains = inputs.get("domain") or []
            if domains:
                top, _ = Counter(domains).most_common(1)[0]
                if not self._mopd_warned_mixed and any(d != top for d in domains):
                    print(
                        "[mfschat][mopd] 警告：batch 内 domain 不纯，"
                        f"按众数 {top} 选择老师（{Counter(domains)})"
                    )
                    self._mopd_warned_mixed = True
                teacher = self._domain_teachers.get(top)
                if teacher is None:
                    teacher = self._domain_teachers[self._mopd_default_domain]
                self.teacher_model = teacher
            return inputs

        def get_train_dataloader(self):
            from torch.utils.data import DataLoader

            domains = list(self.train_dataset["domain"])
            gen_batch_size = (
                self.args.per_device_train_batch_size
                * self.accelerator.num_processes
                * self.args.gradient_accumulation_steps
            )
            sampler = DomainBatchSampler(
                domains,
                batch_size=gen_batch_size,
                repeat=self.args.gradient_accumulation_steps,
                seed=self.args.seed,
                shuffle=True,
            )
            return DataLoader(
                self.train_dataset,
                batch_sampler=sampler,
                collate_fn=lambda x: x,  # 与 TRL identity collator 等价
                num_workers=0,
                pin_memory=False,
            )

    trainer = MOPDDistillationTrainer(
        model=model,
        domain_teacher_models=teacher_models,
        default_domain=default_domain,
        args=args,
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
        **maybe_muon_optimizers(model, train_cfg),
    )
    train_with_resume(trainer, cfg, train_cfg)
    trainer.save_model(cfg.output_dir)
    print(f"[mfschat][mopd] 完成，模型已保存到 {cfg.output_dir}")
