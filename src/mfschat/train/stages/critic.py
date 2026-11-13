"""critic stage：独立价值模型（value model / critic）训练。

给 PPO 等 actor-critic 算法提供独立 critic（rm stage 训的是偏好 RM，
本 stage 训的是回归轨迹回报的 V(x, y)，两者不要混用）：
输入 prompt+response，输出标量价值估计，以样本的 return 为目标做回归。

数据约定（重要）：
- 每条样本 = 对话/补全 + 顶层标量字段 ``return``（折扣回报、GAE 目标
  等）。sharegpt / openai_messages 记录里多余的顶层键会被
  samples_from_records 并入 Sample.meta，故数据文件每行写
  ``{"messages": [...], "return": 1.23}`` 即可（字段名兼容 ``returns``）；
  stage 从 meta["return"] 取目标，缺失的样本被跳过。
- prompt/completion 取法：Sample.completion 优先；否则取 messages 的
  最后一条 assistant 消息为 completion，其余消息渲染为 prompt。

模型形态：AutoModelForSequenceClassification(num_labels=1)。
理由：价值模型只需要序列级标量输出，SequenceClassification 自带池化
+ score 头（池化取最后非 pad token 的隐状态），是 RM / PPO critic 的
通行形态；保存与加载走标准 config（num_labels=1），推理侧 AutoModel
直接可用，零自研 head 代码。代价是 score 头不与 LM head 共享、从
causal LM 权重初始化时该头随机初始化——只训价值时无妨。备选方案
（causal LM + 手写 value head）需自维护 head 与产物格式，收益不抵
复杂度，故不选。

loss：pred 与 return 的 MSE；critic.loss_type=huber 时用 Huber
（critic.huber_delta 默认 1.0），对回报离群值更稳。

配置段 critic: {loss_type: mse, huber_delta: 1.0}
"""

from __future__ import annotations

from typing import Any

from mfschat.data.schema import Role, Sample

from ._common import (
    ListDataset,
    build_training_args,
    load_samples,
    load_tokenizer,
    maybe_apply_lora,
    maybe_muon_optimizers,
    msgs_to_dicts,
    promoted_model_cfg,
    render_chat,
    section,
    train_with_resume,
)
from .base import StageConfig, register_stage


def critic_rows(samples: list[Sample], tokenizer) -> list[dict]:
    """Sample -> {prompt, completion, return}；无 return / 无 completion 的跳过。"""
    rows: list[dict] = []
    for s in samples:
        ret = s.meta.get("return", s.meta.get("returns"))
        if ret is None:
            continue
        completion = (s.completion or "").strip()
        if completion:
            prompt = s.prompt or render_chat(msgs_to_dicts(s.messages), tokenizer, True)
        elif s.messages and s.messages[-1].role == Role.ASSISTANT:
            completion = s.messages[-1].text_only().strip()
            prompt = render_chat(msgs_to_dicts(s.messages[:-1]), tokenizer, True)
        else:
            continue
        if not completion:
            continue
        rows.append({"prompt": prompt, "completion": completion, "return": float(ret)})
    return rows


def critic_loss(pred, target, loss_type: str = "mse", huber_delta: float = 1.0):
    """价值回归损失：pred/target 同形 [B] -> 标量。"""
    import torch.nn.functional as F

    if loss_type == "huber":
        return F.huber_loss(pred, target, delta=huber_delta)
    if loss_type != "mse":
        raise ValueError(f"critic.loss_type 只支持 mse|huber，got {loss_type!r}")
    return F.mse_loss(pred, target)


def _tokenize_value(
    tokenizer, prompt: str, completion: str, max_length: int
) -> dict[str, list[int]]:
    """prompt+completion 拼一条序列（价值模型不分段打标，整序池化）。"""
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    ids = (
        bos
        + tokenizer(prompt, add_special_tokens=False).input_ids
        + tokenizer(completion, add_special_tokens=False).input_ids
        + eos
    )[:max_length]
    return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class _ValueCollator:
    """_value_collator 的可 pickle 实现（理由同 _common.CausalLmCollator：
    只持有 pad_id，顶层类可被 DataLoader worker pickle）。"""

    def __init__(self, pad_id: int) -> None:
        self.pad_id = pad_id

    def __call__(self, features: list[dict[str, Any]]):
        import torch

        pad_id = self.pad_id
        maxlen = max(len(f["input_ids"]) for f in features)
        batch = {
            "input_ids": torch.tensor(
                [f["input_ids"] + [pad_id] * (maxlen - len(f["input_ids"])) for f in features],
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                [f["attention_mask"] + [0] * (maxlen - len(f["attention_mask"])) for f in features],
                dtype=torch.long,
            ),
            "returns": torch.tensor([f["return"] for f in features], dtype=torch.float32),
        }
        return batch


def _value_collator(pad_id: int) -> _ValueCollator:
    return _ValueCollator(pad_id)


def _load_value_model(
    model_id: str,
    model_cfg: dict,
    pad_token_id: int | None,
    cfg=None,
    train_cfg: dict | None = None,
):
    """加载 num_labels=1 的序列分类模型作价值网络（见模块 docstring 的选型理由）。

    dtype 先走 _common 的统一提升口径（promoted_model_cfg），理由同 rm：
    与 build_training_args 的 AMP 配方成对，避免 fp16 权重撞 GradScaler。
    """
    import torch
    from transformers import AutoModelForSequenceClassification

    model_cfg = promoted_model_cfg(model_cfg, cfg, train_cfg)
    dtype_map = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    dtype = dtype_map.get(str(model_cfg.get("dtype", "bfloat16")).lower(), torch.bfloat16)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=1,
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    if getattr(model.config, "pad_token_id", None) is None and pad_token_id is not None:
        # 池化靠 pad_token_id 定位最后非 pad token，缺失时必须补
        model.config.pad_token_id = pad_token_id
    return model


@register_stage("critic")
def run(cfg: StageConfig) -> None:
    from transformers import Trainer

    data_cfg = section(cfg, "data")
    model_cfg = section(cfg, "model")
    critic_cfg = section(cfg, "critic")
    train_cfg = dict(section(cfg, "train"))
    train_cfg.setdefault("lr", 1e-5)
    train_cfg.setdefault("epochs", 1)

    loss_type: str = str(critic_cfg.get("loss_type", "mse"))
    if loss_type not in ("mse", "huber"):
        raise ValueError(f"critic.loss_type 只支持 mse|huber，got {loss_type!r}")
    huber_delta: float = float(critic_cfg.get("huber_delta", 1.0))
    max_length: int = int(data_cfg.get("max_length", 2048))

    samples = load_samples(cfg)
    tokenizer = load_tokenizer(cfg.model_name_or_path, model_cfg)
    rows = critic_rows(samples, tokenizer)
    if not rows:
        raise ValueError('无有效 critic 样本（需要 completion 且 meta 含 "return"）')
    print(f"[mfschat][critic] 样本数: {len(rows)}，loss_type={loss_type}")

    feats = [
        {
            **_tokenize_value(tokenizer, r["prompt"], r["completion"], max_length),
            "return": r["return"],
        }
        for r in rows
    ]

    model = _load_value_model(
        cfg.model_name_or_path,
        model_cfg,
        getattr(tokenizer, "pad_token_id", None),
        cfg=cfg,
        train_cfg=train_cfg,
    )
    model = maybe_apply_lora(model, cfg)

    args = build_training_args(cfg, train_cfg)
    args.remove_unused_columns = False

    class CriticTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            returns = inputs.pop("returns")
            out = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            pred = out.logits.squeeze(-1).float()
            loss = critic_loss(pred, returns.float(), loss_type, huber_delta)
            self._last_metrics = {
                "pred_mean": pred.mean().detach(),
                "target_mean": returns.float().mean().detach(),
            }
            return (loss, out) if return_outputs else loss

        def log(self, logs, *a, **kw):
            if getattr(self, "_last_metrics", None):
                logs.update({f"critic_{k}": v.item() for k, v in self._last_metrics.items()})
            return super().log(logs, *a, **kw)

    trainer = CriticTrainer(
        model=model,
        args=args,
        train_dataset=ListDataset(feats),
        data_collator=_value_collator(tokenizer.pad_token_id or 0),
        **maybe_muon_optimizers(model, train_cfg),
    )
    train_with_resume(trainer, cfg, train_cfg)
    trainer.save_model(cfg.output_dir)
    print(f"[mfschat][critic] 完成，价值模型已保存到 {cfg.output_dir}")
