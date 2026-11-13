"""train/stages 共享小工具（私有模块，不对外导出）.

约定：
- heavy 依赖（torch / transformers / trl / datasets）全部函数内懒导入；
  本模块顶层只允许标准库 + mfschat.data。
- cfg.extra 的 YAML 结构（见 examples/*.yaml）：
    model:    {dtype, attn_implementation, trust_remote_code}
    data:     {format, max_length, packing}
    lora:     {finetuning_type, lora_rank, lora_alpha, lora_dropout, lora_target, use_unsloth}
    train:    {lr, epochs, batch_size, grad_accum, warmup_ratio, logging_steps,
               save_steps, save_total_limit, seed, report_to, gradient_checkpointing}
    parallel: {backend, zero_stage, cpu_offload}
"""

from __future__ import annotations

import inspect
import json
import os
from typing import Any

from torch.utils.data import Dataset as _TorchDataset

from mfschat.data.schema import Message, Sample

__all__ = [
    "build_config",
    "build_ds_config",
    "build_training_args",
    "cfg_get",
    "dpo_rows",
    "filtered_kwargs",
    "grpo_rows",
    "kto_rows",
    "load_causal_lm",
    "load_processor",
    "load_tokenizer",
    "load_vlm",
    "make_reward_adapters",
    "maybe_apply_lora",
    "maybe_muon_optimizers",
    "msgs_to_dicts",
    "promoted_model_cfg",
    "resolve_load_torch_dtype",
    "resolve_train_device",
    "sample_has_images",
    "make_groupwise_adapter",
    "causal_lm_collator",
    "pack_to_blocks",
    "resolve_attn_implementation",
    "pack_tokenized",
    "read_records",
    "render_chat",
    "require_cuda",
    "resolve_resume_checkpoint",
    "rm_rows",
    "samples_from_records",
    "section",
    "tokenize_sft_example",
    "train_with_resume",
]


# ---------------------------------------------------------------- 配置
def section(cfg, name: str) -> dict:
    """取配置段为 dict。

    build_stage_config 把已知段（model/data/lora/train/rl/parallel）存为
    Args dataclass 实例，stage 私有段（dpo/grpo/...）存为原生 dict；
    这里统一转 dict（dataclass -> asdict）。
    """
    import dataclasses

    v = cfg.extra.get(name, {}) or {}
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return dataclasses.asdict(v)
    return dict(v)


def cfg_get(cfg, sec: str, key: str, default: Any = None) -> Any:
    return section(cfg, sec).get(key, default)


def require_cuda(what: str) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"{what} 需要 NVIDIA GPU（CUDA），当前环境无可用 GPU。请在 GPU 机器上运行。"
        )


# ---------------------------------------------------------------- 数据读取
def read_records(data_files: list[str]) -> list[dict]:
    """读取 jsonl / json 数据文件为 record 列表.

    每条 dict record 打上保留键 "__source_file__"（来源文件路径），
    供 samples_from_records 给转换器提供 base_dir（解析记录内的相对
    外部引用，如 usp_intent 的 schema_path）；该键在 _META_EXCLUDE
    中，不会漏进 Sample.meta。
    """
    records: list[dict] = []
    for path in data_files:
        if not os.path.exists(path):
            raise FileNotFoundError(f"数据文件不存在: {path}")
        file_records: list = []
        with open(path, encoding="utf-8") as f:
            if path.endswith(".jsonl"):
                for ln, line in enumerate(f, 1):
                    line = line.strip()
                    if line:
                        try:
                            file_records.append(json.loads(line))
                        except json.JSONDecodeError as e:
                            raise ValueError(f"{path}:{ln} JSON 解析失败: {e}") from e
            else:
                data = json.load(f)
                if isinstance(data, dict) and "data" in data:
                    data = data["data"]
                file_records = list(data)
        for r in file_records:
            if isinstance(r, dict):
                r.setdefault("__source_file__", path)
            records.append(r)
    if not records:
        raise ValueError("数据文件为空，未读到任何样本")
    return records


_META_EXCLUDE = {
    "conversations",
    "messages",
    "instruction",
    "input",
    "output",
    "text",
    "prompt",
    "chosen",
    "rejected",
    "completion",
    "label",
    "__source_file__",  # read_records 的来源标记，只用于 base_dir 解析
}


def samples_from_records(records: list[dict], format_hint: str = "auto") -> list[Sample]:
    """record -> Sample IR：统一走 data/formats 注册表（唯一格式实现）。

    本函数只负责两件事：auto 时的格式判别（需区分 kto/rm/dpo 的细粒度
    规则），以及把 record 的额外键并入 Sample.meta（answer/domain 等
    业务字段，转换器自带 meta 优先）。
    format_hint: auto/sharegpt/alpaca/openai_messages/pretrain_text/
    dpo_pairwise/rm_pairwise/kto/grpo_prompts/embedding_triplet/mm_pair/decision
    """
    from mfschat.data.formats import call_converter, get_format

    if format_hint == "auto":
        keys = set(records[0].keys())
        if "conversations" in keys:
            format_hint = "sharegpt"
        elif "instruction" in keys:
            format_hint = "alpaca"
        elif {"prompt", "chosen", "rejected"} <= keys:
            format_hint = "dpo_pairwise"
        elif {"prompt", "completion", "label"} <= keys:
            format_hint = "kto"
        elif {"chosen", "rejected"} <= keys:
            format_hint = "rm_pairwise"
        elif {"query", "positive"} <= keys:
            format_hint = "embedding_triplet"
        elif ("image" in keys or "audio" in keys) and "text" in keys:
            format_hint = "mm_pair"
        elif {"state", "questions"} <= keys:
            format_hint = "decision"
        elif ("schema" in keys or "schema_path" in keys) and (
            "category" in keys or "results" in keys or ("output" in keys and "dialogs" in keys)
        ):
            format_hint = "usp_intent"
        elif "text" in keys:
            format_hint = "pretrain_text"
        elif "messages" in keys:
            format_hint = "openai_messages"
        else:
            raise ValueError(f"无法自动识别数据格式，record keys={sorted(keys)}")

    conv = get_format(format_hint)
    samples: list[Sample] = []
    for r in records:
        extra_meta = {k: v for k, v in r.items() if k not in _META_EXCLUDE}
        src = r.get("__source_file__") if isinstance(r, dict) else None
        base_dir = os.path.dirname(os.path.abspath(src)) if src else None
        for s in call_converter(conv, r, base_dir=base_dir):
            merged = dict(s.meta)
            for k, v in extra_meta.items():
                merged.setdefault(k, v)
            s.meta = merged
            samples.append(s)
    return samples


def load_samples(cfg) -> list[Sample]:
    """统一数据加载入口（全部 stage 共用）。

    read_records + samples_from_records，再按 data 段做 samples 层后处理：
    - dedup: true        按 Sample.fingerprint 去重（SampleStore）
    - shuffle_seed: int  固定种子打乱
    - max_samples: int   截断上限
    """
    import random as _random

    data_cfg = section(cfg, "data")
    records = read_records(cfg.data_files)
    samples = samples_from_records(records, data_cfg.get("format"))
    if data_cfg.get("dedup"):
        from mfschat.data.samples.store import SampleStore

        store = SampleStore("train")
        store.ingest(samples)
        removed = store.dedup()
        samples = list(store)
        if removed:
            print(f"[mfschat] dedup 移除 {removed} 条重复样本，余 {len(samples)}")
    seed = data_cfg.get("shuffle_seed")
    if seed is not None and int(seed) >= 0:
        _random.Random(int(seed)).shuffle(samples)
    max_samples = data_cfg.get("max_samples")
    if max_samples:
        samples = samples[: int(max_samples)]
    return samples


def msgs_to_dicts(messages: list[Message]) -> list[dict]:
    return [{"role": m.role.value, "content": m.text_only()} for m in messages]


def render_chat(msg_dicts: list[dict], tokenizer=None, add_generation_prompt: bool = False) -> str:
    """用 tokenizer chat template 渲染；无模板时降级为简单拼接."""
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                msg_dicts, tokenize=False, add_generation_prompt=add_generation_prompt
            )
        except Exception:
            pass
    lines = [f"<{m['role']}>: {m['content']}" for m in msg_dicts]
    if add_generation_prompt:
        lines.append("<assistant>:")
    return "\n".join(lines)


# ---------------------------------------------------------------- SFT tokenize（含 labels mask）
def _chat_template_ids(tokenizer, msg_dicts: list[dict]) -> list[int]:
    """apply_chat_template(tokenize=True) 归一化成 list[int]。

    transformers 5.x 返回 BatchEncoding（dict 形，["input_ids"] 才是
    list[int]）；直接当序列切片会把 tokenizers.Encoding 本体塞进样本，
    Dataset.from_list 时 Arrow 转换 OverflowError（2026-10-27 Colab
    真机实测：SFT/DeepSpeed/FSDP 三线同因失败）。旧版返回 list[int] 原样通过。
    """
    out = tokenizer.apply_chat_template(msg_dicts, tokenize=True, add_generation_prompt=False)
    if isinstance(out, dict):
        out = out["input_ids"]
    if hasattr(out, "ids"):  # tokenizers.Encoding 本体
        out = out.ids
    if out and hasattr(out[0], "ids"):  # list[Encoding]
        out = out[0].ids
    return [int(x) for x in out]


def tokenize_sft_example(msg_dicts: list[dict], tokenizer, max_length: int) -> dict | None:
    """tokenize 单条多轮对话；非 assistant token 的 labels 置 -100.

    精确切分法：逐轮累积渲染，cur[len(prev):] 即本轮新增 token，
    与模板实现无关。
    """
    input_ids: list[int] = []
    labels: list[int] = []
    try:
        for i, m in enumerate(msg_dicts):
            cur = _chat_template_ids(tokenizer, msg_dicts[: i + 1])
            prev = _chat_template_ids(tokenizer, msg_dicts[:i]) if i else []
            chunk = cur[len(prev) :]
            if not chunk:
                continue
            input_ids.extend(chunk)
            labels.extend([-100] * len(chunk) if m["role"] != "assistant" else chunk)
    except Exception:
        # 无 chat template 的降级：整体按 assistant 处理
        text = render_chat(msg_dicts, None)
        input_ids = tokenizer(text, truncation=True, max_length=max_length)["input_ids"]
        labels = list(input_ids)
        return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}
    if not input_ids:
        return None
    if len(input_ids) > max_length:  # 截尾
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def pack_tokenized(examples: list[dict], max_length: int) -> list[dict]:
    """朴素 packing：把 token 流拼接到 max_length 块（块间加 eos 由调用方保证）.

    注意：块内跨样本注意力不隔离——仅适用于 PT 的连续语料流语义；
    SFT 的离散样本 packing 已改走 DataCollatorWithFlattening
    （见 docs/train_inference_mismatch.md）。
    """
    packed, cur_ids, cur_labels = [], [], []
    for ex in examples:
        ids, lbs = ex["input_ids"], ex["labels"]
        if len(cur_ids) + len(ids) > max_length and cur_ids:
            packed.append(
                {"input_ids": cur_ids, "attention_mask": [1] * len(cur_ids), "labels": cur_labels}
            )
            cur_ids, cur_labels = [], []
        cur_ids.extend(ids)
        cur_labels.extend(lbs if lbs else [-100] * len(ids))
    if cur_ids:
        packed.append(
            {"input_ids": cur_ids, "attention_mask": [1] * len(cur_ids), "labels": cur_labels}
        )
    return packed


def pack_to_blocks(examples: list[dict], max_length: int, pad_id: int) -> list[dict]:
    """定长块 packing（SFT 离散样本版）：样本整体装箱，块间分组隔离。

    理念（与推理上下文一致 + 填满显存 + loss 无污染）：
    - 样本不拆分：贪心装入 max_length 定长块，装不下开新块；每步
      显存可预测、块长恒定填满。
    - 分组 mask：position_ids 在每个样本处重置（0 起）；FA2/FA3 下
      框架按 position_ids 生成 cu_seqlens 走 varlen，注意力
      block-diagonal、样本间互不可见。
    - 锯齿 labels：样本内多轮的 -100/有效交替（tokenize 阶段已生成）
      原样保留；每个样本的首 token label 强制 -100，切断"用上一样
      本末 token 预测本样本首 token"的跨样本 loss。
    - 尾部 pad 自成一段（position 从 0 起）、label -100，不被真实
      token attend（因果序在后），也不产生 loss。
    """
    blocks: list[dict] = []
    cur_ids: list[int] = []
    cur_labels: list[int] = []
    cur_pos: list[int] = []

    def flush():
        if not cur_ids:
            return
        n_pad = max_length - len(cur_ids)
        # 不带 attention_mask：因果序保证真实 token 不 attend 尾部 pad；
        # FA2 需靠 position_ids 做 varlen 分组，带 mask 反而会合并分组
        blocks.append(
            {
                "input_ids": cur_ids + [pad_id] * n_pad,
                "labels": cur_labels + [-100] * n_pad,
                "position_ids": cur_pos + list(range(n_pad)),
            }
        )

    for ex in examples:
        ids = ex["input_ids"]
        lbs = list(ex["labels"]) if ex.get("labels") else list(ids)
        if len(ids) > max_length:  # 单样本超长：截断独占一块
            ids, lbs = ids[:max_length], lbs[:max_length]
        if len(cur_ids) + len(ids) > max_length and cur_ids:
            flush()
            cur_ids, cur_labels, cur_pos = [], [], []
        start = len(cur_ids)
        cur_ids.extend(ids)
        lbs[0] = -100  # 样本首 token 不产生跨界 loss
        cur_labels.extend(lbs)
        cur_pos.extend(range(len(ids)))
        assert len(cur_ids) == start + len(ids)
    flush()
    return blocks


def causal_lm_collator(tokenizer):
    """文本 causal LM 的变长 batch collator（保留数据集预置 labels）。

    transformers 5.x 的 DataCollatorForLanguageModeling 会先让
    tokenizer.pad 对整批 feature 的全部键做张量化；labels 是变长列表
    时会在该步因长度不一致失败。更重要的是，它在 mlm=False 时还会
    用 input_ids 克隆并覆写 labels，因而不能用于 PT 的 packing labels
    或 SFT/RSFT 的 -100 mask labels。

    本 collator 只按字段语义做右侧 padding：input 用 pad token、
    labels 用 -100、attention_mask 用 0；position_ids 的补尾按独立段
    从 0 重新计数（与 pack_to_blocks 的尾部 pad 语义一致）。已有 labels
    的内容和顺序不做任何改写，因此训练目标与逐样本 tokenize 的结果
    完全一致。
    """
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        pad_id = 0
    return CausalLmCollator(pad_id)


class ListDataset(_TorchDataset):
    """持有已编码样本列表的顶层 Dataset（可 pickle）。

    各 stage 此前在 run() 里各定义一个本地 Dataset 子类闭包 feats；
    Python 3.14 forkserver 下与 collator 同理不可 pickle（worker 要
    序列化整个 dataset）。统一收口到这里：显式持有 feats、顶层类。
    """

    def __init__(self, feats: list) -> None:
        self.feats = feats

    def __len__(self) -> int:
        return len(self.feats)

    def __getitem__(self, i: int):
        return self.feats[i]


class CausalLmCollator:
    """causal_lm_collator 的可 pickle 实现：只持有 pad_id（int）。

    Python 3.14 起 Linux 的 multiprocessing 默认启动方式改为
    forkserver，DataLoader worker 要求 collator 可 pickle——工厂
    闭包不行，顶层类可以。此类与原闭包行为逐行一致。
    """

    def __init__(self, pad_id: int) -> None:
        self.pad_id = pad_id

    def __call__(self, features: list[dict]) -> dict:
        pad_id = self.pad_id
        import torch

        if not features:
            raise ValueError("causal_lm_collator 收到空 batch")
        max_len = max(len(f["input_ids"]) for f in features)
        pad_values = {
            "input_ids": pad_id,
            "decoder_input_ids": pad_id,
            "labels": -100,
            "attention_mask": 0,
            "token_type_ids": 0,
            "position_ids": 0,
        }
        keys: list[str] = []
        for feature in features:
            for key in feature:
                if key not in keys:
                    keys.append(key)

        batch: dict[str, Any] = {}
        for key in keys:
            values = [f.get(key) for f in features]
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
                batch[key] = torch.tensor(values)
                continue
            if not all(isinstance(v, (list, tuple)) for v in values):
                raise TypeError(f"causal_lm_collator 不支持字段 {key!r} 的值类型")
            pad_value = pad_values.get(key, 0)
            padded = []
            for value in values:
                seq = [int(x) for x in value]
                n_pad = max_len - len(seq)
                if key == "position_ids":
                    # 尾部 pad 自成一段，位置从 0 起；不要续接上一段的位置。
                    padded.append(seq + list(range(n_pad)))
                else:
                    padded.append(seq + [pad_value] * n_pad)
            batch[key] = torch.tensor(padded, dtype=torch.long)
        return batch



# ------------------------------------------------------------ 注意力实现选择
# FA 代际与 GPU 架构绑定：FA2 通用（Ampere 起）、FA3 仅 Hopper
# （SM90：H100/H200）、FA4 仅 Blackwell（SM100+：B200/GB200）。
# 配置可写自适应值，由 resolve_attn_implementation 按卡代号解析：
#   fa-auto        按当前设备 compute capability 选最优可用 FA
#   fa:<代号>      按目标卡代号选（hopper/blackwell/ampere，或卡名
#                  h100/b200/a100/4090...），适合配置先行、机器在后
#   fa2/fa3/fa4    简写；flash_attention_2/3/4、sdpa、eager 原样透传
_FA_CHAIN: dict[str, list[str]] = {
    "blackwell": ["flash_attention_4", "flash_attention_2"],
    "hopper": ["flash_attention_3", "flash_attention_2"],
    "ampere": ["flash_attention_2"],
    "legacy": [],
}
_CARD_ALIAS: dict[str, str] = {
    "b200": "blackwell",
    "gb200": "blackwell",
    "b300": "blackwell",
    "gb300": "blackwell",
    "blackwell": "blackwell",
    "sm100": "blackwell",
    "h100": "hopper",
    "h200": "hopper",
    "gh200": "hopper",
    "h800": "hopper",
    "hopper": "hopper",
    "sm90": "hopper",
    "a100": "ampere",
    "a800": "ampere",
    "a40": "ampere",
    "a10": "ampere",
    "3090": "ampere",
    "4090": "ampere",
    "4080": "ampere",
    "l40": "ampere",
    "l4": "ampere",
    "ampere": "ampere",
    "ada": "ampere",
    "sm80": "ampere",
    "sm89": "ampere",  # noqa: E501
}


def _tf32_supported(_capability=None) -> bool:
    """TF32 matmul 需要 Ampere+（SM>=8）；Turing（T4）等老卡上开启会被
    TrainingArguments 拒绝。_capability 供测试注入（major, minor）。"""
    import torch

    if _capability is None:
        if not torch.cuda.is_available():
            return False
        try:
            _capability = torch.cuda.get_device_capability(0)
        except Exception:
            return False
    return int(_capability[0]) >= 8


def _bf16_supported(_capability=None) -> bool:
    """bf16 matmul 需要 Ampere+（SM>=8）；Turing（T4）上 bf16 张量进
    gemm 会被 CUDA 拒绝。_capability 供测试注入（major, minor）。"""
    import torch

    if _capability is None:
        if not torch.cuda.is_available():
            return False
        try:
            _capability = torch.cuda.get_device_capability(0)
        except Exception:
            return False
    return int(_capability[0]) >= 8


def _arch_from_capability(major: int) -> str:
    if major >= 10:
        return "blackwell"
    if major == 9:
        return "hopper"
    if major == 8:
        return "ampere"
    return "legacy"


def _fa_available() -> dict[str, bool]:
    try:
        from transformers.utils import (
            is_flash_attn_2_available,
            is_flash_attn_3_available,
            is_flash_attn_4_available,
        )

        return {
            "flash_attention_2": bool(is_flash_attn_2_available()),
            "flash_attention_3": bool(is_flash_attn_3_available()),
            "flash_attention_4": bool(is_flash_attn_4_available()),
        }
    except Exception:  # noqa: BLE001
        return {}


def resolve_attn_implementation(value, _capability=None, _available=None) -> str | None:
    """把 attn 配置解析为 transformers 的 attn_implementation 值。

    非自适应值（None/auto/sdpa/eager/flash_attention_*）原样返回
    （auto -> None，沿用加载器原语义）；fa2/fa3/fa4 简写展开；
    fa-auto / fa:<代号> 按架构链选第一个已安装的 FA 包，链空或都
    没装时：fa-auto 回落 sdpa，fa:<代号>（显式指定目标机）返回链首，
    交加载器的降级链兜底。_capability/_available 仅供测试注入。
    """
    if value is None:
        return None
    v = str(value).strip().lower()
    if v == "auto":
        return None
    if v in ("sdpa", "eager", "flash_attention_2", "flash_attention_3", "flash_attention_4"):
        return v
    if v in ("fa2", "fa3", "fa4"):
        return f"flash_attention_{v[-1]}"
    forced = v.startswith("fa:")
    if v == "fa-auto" or forced:
        if forced:
            arch = _CARD_ALIAS.get(v[3:].strip())
            if arch is None:
                raise ValueError(f"未知卡代号: {value}（支持 hopper/blackwell/ampere 或卡名）")
        else:
            if _capability is None:
                try:
                    import torch

                    _capability = (
                        torch.cuda.get_device_capability() if torch.cuda.is_available() else None
                    )
                except Exception:  # noqa: BLE001
                    _capability = None
            arch = _arch_from_capability(_capability[0]) if _capability else "legacy"
        chain = _FA_CHAIN.get(arch, [])
        avail = _available if _available is not None else _fa_available()
        for cand in chain:
            if avail.get(cand):
                return cand
        if forced and chain:
            return chain[0]
        return "sdpa"
    return value


def _resolve_dtype(dtype_str: str, _capability=None):
    import torch

    mapping = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dt = mapping.get(dtype_str, torch.bfloat16)
    if dt not in (torch.float16, torch.bfloat16):
        return dt
    if _capability is None and not torch.cuda.is_available():
        # CPU 上半精度不可用/极慢，降级 float32 并明示
        print(f"[mfschat] 无 GPU，dtype {dtype_str} 降级为 float32（CPU 训练）")
        return torch.float32
    if dt is torch.bfloat16 and not _bf16_supported(_capability):
        # bf16 gemm 需 SM>=8；T4 等 Turing 卡上 bf16 权重/隐状态进 matmul
        # 直接 RuntimeError（2026-10-30 Colab v9 OPD 实测：老师按 config
        # 原生 bf16 加载，蒸馏 divergence 的 gemm 被拒），降级 fp16 并明示
        print(f"[mfschat] 设备不支持 bf16（SM<8），dtype {dtype_str} 降级为 float16")
        return torch.float16
    return dt


def load_tokenizer(model_id: str, model_cfg: dict):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=model_cfg.get("trust_remote_code", True)
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.truncation_side = "left"
    return tok


def _promoted_model_cfg(
    model_cfg: dict, cfg, train_cfg: dict | None, *, frozen: bool = False
) -> dict:
    """按 train_precision 配方提升加载 dtype，返回（可能复制的）model_cfg。

    判定只此一处来源（train_precision）：全参 + float16 + 纯 Trainer 时
    提升为 float32 主权重（AMP fp16 由 build_training_args 打开）。
    cfg 为 None（旧调用）时原样返回，保持兼容。

    frozen=True 时跳过提升：冻结拷贝（anchor/ref/teacher）只做推理，
    不需要 fp32 主权重；提升对它们纯属浪费主机内存——2026-10-31
    Colab v9b 实测，自有循环 stage 的多份 fp32 拷贝（0.5B ≈ 2GB/份）
    叠加梯度与 Adam 状态把 12.7GB 免费档 RAM 顶爆，ppo/rlcd/rlcd2
    均被 OOM killer 杀（rc=137）。冻结拷贝的数值路径另有
    sanitize_logits / stable_* 护栏，fp16 足够。
    """
    if cfg is None or frozen:
        return model_cfg
    load_dtype, _ = train_precision(cfg, train_cfg or {})
    if load_dtype != model_cfg.get("dtype", "bfloat16"):
        return {**model_cfg, "dtype": load_dtype}
    return model_cfg


# 公开别名：不走 load_causal_lm/load_vlm 的自有加载器（rm/critic 的
# 序列分类头、embed/embed_mm 的编码塔）也必须走同一提升口径，否则它们
# 按 yaml 原始 dtype 加载出 fp16 权重，再撞上 build_training_args 按
# 配方打开的 AMP fp16 + GradScaler（2026-10-30 Colab v9：12 个 stage
# 同因报 Attempting to unscale FP16 gradients）。
promoted_model_cfg = _promoted_model_cfg


def resolve_load_torch_dtype(cfg, train_cfg: dict | None = None, *, frozen: bool = False):
    """按 train_precision 配方解析实际加载用的 torch dtype。

    供自有加载路径共用（embed/embed_mm 的 AutoModel 塔等），保证「加载
    dtype」与 build_training_args 的 AMP 标志永远出自同一配方：全参 +
    float16 + 纯 Trainer 时返回 float32（主权重），其余按 yaml 原样
    （再经 _resolve_dtype 的 CPU 半精度降级）。

    frozen=True 时跳过配方提升，直接按 yaml 的 model.dtype 解析（仍经
    _resolve_dtype 的设备能力门，如 SM<8 时 bf16 降 fp16）：冻结拷贝
    只做推理，不占 fp32 主权重的主机内存（见 _promoted_model_cfg）。
    """
    if frozen:
        dtype_str = "bfloat16"
        if cfg is not None:
            dtype_str = section(cfg, "model").get("dtype", "bfloat16")
        return _resolve_dtype(dtype_str)
    load_dtype, _ = train_precision(cfg, train_cfg or {})
    return _resolve_dtype(load_dtype)


def match_frozen_dtype(model, cfg, train_cfg: dict | None = None):
    """把 deepcopy 得到的冻结拷贝回铸到冻结加载 dtype（跳过 fp32 提升）。

    ppo 的 ref、async_grpo 的 KL ref 与 HF rollout 副本、treeopsd 的
    behavior 快照等冻结拷贝若从已提升的训练模型 deepcopy 而来，会白白
    多占一份 fp32 主权重（0.5B ≈ 2GB 主机 RAM；
    2026-10-31 Colab v9b 自有循环 stage 被 OOM killer 杀的构成之一）。
    冻结拷贝只做 logp/读出推理，按 yaml 原始 dtype 足够（数值路径有
    sanitize/stable 护栏）。dtype 已一致时原样返回。
    """
    target = resolve_load_torch_dtype(cfg, train_cfg, frozen=True)
    cur = next(model.parameters()).dtype
    if cur != target:
        print(f"[mfschat] 冻结拷贝回铸 dtype：{cur} -> {target}（跳过 fp32 提升，省主机内存）")
        model = model.to(target)
    return model


def resolve_train_device(cfg=None, _cuda_available: bool | None = None):
    """自有循环 stage（ppo/rlcd/rlcd2/treeopsd 等手写循环）的统一训练设备。

    这些 stage 不走 HF Trainer，此前从未放置模型：device 恒从已加载
    模型的参数推导，而 load_* 从不 .to()，于是模型全程驻留 CPU、
    GPU 空转（2026-11-01 Colab v9d 实测：rlcd2 在 T4 机器上纯 CPU
    跑了 2074s）。stage 应在加载后用本函数定设备、把全部模型拷贝
    （policy/critic/ref/anchor/behavior）都 .to(device)，循环内张量
    按同一 device 创建/搬运。

    口径：
    - CUDA 可用 -> cuda（torchrun 多卡时按 LOCAL_RANK 选本进程的卡）；
    - CUDA 不可用 -> cpu，与历史行为完全一致；
    - parallel.backend 指定了 GPU 后端（deepspeed/fsdp2/megatron）
      但 CUDA 不可用时，打印明示后回退 CPU——手写循环本身不依赖
      后端，不因配置里写了 GPU 后端就在无卡机器上报错。

    _cuda_available 仅供单测注入（与 resolve_attn_implementation 的
    _capability/_available 同风格）。
    """
    import torch

    if _cuda_available is None:
        _cuda_available = torch.cuda.is_available()
    if _cuda_available:
        local_rank = int(os.environ.get("LOCAL_RANK", "0") or 0)
        return torch.device("cuda", local_rank)
    if cfg is not None:
        backend = str(section(cfg, "parallel").get("backend", "") or "").lower()
        if backend in ("deepspeed", "fsdp2", "megatron"):
            print(f"[mfschat] parallel.backend={backend} 但 CUDA 不可用，自有循环 stage 回退 CPU")
    return torch.device("cpu")


def load_causal_lm(
    model_id: str,
    model_cfg: dict,
    parallel_cfg: dict | None = None,
    cfg=None,
    train_cfg: dict | None = None,
    *,
    frozen: bool = False,
):
    """加载 causal LM；attn_implementation 自动降级：指定值 -> sdpa -> eager.

     parallel_cfg.ulysses_sp_size > 1 时，先注册 DeepSpeed Ulysses attention
    （必须在 from_pretrained 之前；需要 GPU + torch.distributed 已初始化）。

    frozen=True 表示冻结拷贝（anchor/ref/teacher，只推理）：跳过
    train_precision 的 fp32 提升、按 yaml dtype 加载，省一半主机内存
    （见 _promoted_model_cfg 的 v9b OOM 注记）。训练拷贝保持默认。
    """
    from transformers import AutoModelForCausalLM

    sp_size = int((parallel_cfg or {}).get("ulysses_sp_size", 1) or 1)
    if sp_size > 1:
        from mfschat.train.args import ModelArgs, ParallelArgs
        from mfschat.train.parallel.ulysses import register_ulysses_attention

        register_ulysses_attention(
            ModelArgs.from_dict({"model_name_or_path": model_id}),
            ParallelArgs.from_dict(dict(parallel_cfg)),
            max_length=model_cfg.get("max_seq_length", 4096),
            micro_batch_size=model_cfg.get("micro_batch_size", 1),
            attn_implementation="sdpa",
        )

    model_cfg = _promoted_model_cfg(model_cfg, cfg, train_cfg, frozen=frozen)

    dtype = _resolve_dtype(model_cfg.get("dtype", "bfloat16"))
    attn_raw = model_cfg.get("attn_implementation", "auto")
    attn = resolve_attn_implementation(attn_raw)
    if attn_raw and str(attn_raw).lower().startswith("fa") and attn != attn_raw:
        print(f"[mfschat] attn 自适应：{attn_raw} -> {attn}")
    base = dict(
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    tried = []
    for cand in ([attn] if attn else []) + ["sdpa", "eager"]:
        if cand in tried:
            continue
        tried.append(cand)
        try:
            kw = dict(base)
            if cand:
                kw["attn_implementation"] = cand
            return AutoModelForCausalLM.from_pretrained(model_id, **kw)
        except Exception as e:  # noqa: BLE001 - 降级链需要兜底
            print(f"[mfschat] attn_implementation={cand} 加载失败，尝试降级: {str(e)[:160]}")
    raise RuntimeError("模型加载失败，sdpa/eager 均不可用")


def load_vlm(
    model_id: str, model_cfg: dict, cfg=None, train_cfg: dict | None = None, *, frozen: bool = False
):
    """加载视觉-语言模型；auto_class 可指定 transformers 类名.

    cfg/train_cfg 传入时与 load_causal_lm 同口径走 train_precision 配方：
    全参 + float16 + 纯 Trainer 提升为 fp32 主权重 + AMP fp16，避免纯
    fp16 无 loss scaling 的 AdamW 发散出全 NaN 权重；旧调用（不传 cfg）
    行为不变。frozen=True 同 load_causal_lm：冻结拷贝跳过提升。
    """
    from transformers import AutoModelForCausalLM

    model_cfg = _promoted_model_cfg(model_cfg, cfg, train_cfg, frozen=frozen)

    dtype = _resolve_dtype(model_cfg.get("dtype", "bfloat16"))
    base = dict(
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    attn = resolve_attn_implementation(model_cfg.get("attn_implementation", "auto"))
    if attn:
        base["attn_implementation"] = attn
    candidates: list[str] = []
    if model_cfg.get("auto_class"):
        candidates.append(model_cfg["auto_class"])
    candidates += ["AutoModelForImageTextToText", "AutoModelForVision2Seq"]
    tried = []
    import transformers

    for name in candidates:
        if name in tried:
            continue
        tried.append(name)
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            return cls.from_pretrained(model_id, **base)
        except Exception as e:  # noqa: BLE001
            print(f"[mfschat] {name} 加载失败，尝试下一个: {str(e)[:160]}")
    # 实在没有 VLM 类时退回 causal（纯文本 backbone 场景）
    print("[mfschat] 无可用 VLM 类，退回 AutoModelForCausalLM")
    return AutoModelForCausalLM.from_pretrained(model_id, **base)


def load_processor(model_id: str, model_cfg: dict):
    """加载 HF processor（VLM 用）；失败返回 None（用纯 tokenizer 路径）."""
    try:
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained(
            model_id, trust_remote_code=model_cfg.get("trust_remote_code", True)
        )
    except Exception as e:  # noqa: BLE001
        print(f"[mfschat] processor 加载失败，走纯文本路径: {str(e)[:160]}")
        return None


def sample_has_images(sample) -> bool:
    """样本是否含图片（message 内 image block 或 sample.images）."""
    from mfschat.data.schema import Modality

    if getattr(sample, "images", None):
        return True
    for m in getattr(sample, "messages", []) or []:
        for b in getattr(m, "content", []) or []:
            if getattr(b, "modality", None) == Modality.IMAGE:
                return True
    return False


def maybe_apply_lora(model, cfg):
    """按 lora.finetuning_type 挂 adapter.

    调用契约（mfschat.train.lora 由另一 agent 并行开发）：
        init_adapter(model, lora_cfg: dict) -> model
        lora_cfg 即 cfg.extra["lora"] 原样透传。
    """
    lora_cfg = section(cfg, "lora")
    ft = lora_cfg.get("finetuning_type", "full") or "full"
    if ft == "full":
        return model
    try:
        from mfschat.train.lora import init_adapter
    except ImportError as e:
        raise RuntimeError(
            "mfschat.train.lora 模块尚未就绪（并行开发中），finetuning_type=full 可直接全参训练"
        ) from e
    # init_adapter 返回 (model, peft_config)；这里只需要 model
    out = init_adapter(model, lora_cfg)
    return out[0] if isinstance(out, tuple) else out


def maybe_muon_optimizers(model, train_cfg: dict) -> dict:
    """train.optim=muon 时构造 Muon 优化器，供 trainer(optimizers=...) 使用.

    返回 {}（不用 Muon）或 {"optimizers": (optim, None)}（用 Muon，
    scheduler 由 Trainer 按 train_cfg 自动创建）。其余 optim 取值
    （adamw_torch / adamw_8bit / ...）走 transformers 原生 optim 参数，
    这里返回 {} 不干预。
    """
    optim = (train_cfg.get("optim") or "adamw_torch").lower()
    if optim != "muon":
        return {}
    from mfschat.train.muon import Muon

    lr = float(train_cfg.get("lr", 2e-5))
    # Muon 对矩阵参数习惯用大 lr；若用户没显式给 muon_lr，按 adam lr 的 100x 估
    muon_lr = float(train_cfg.get("muon_lr", lr * 100))
    opt = Muon(
        model.parameters(),
        lr=muon_lr,
        adam_lr=lr,
        momentum=float(train_cfg.get("muon_momentum", 0.95)),
        nesterov=bool(train_cfg.get("muon_nesterov", True)),
        ns_steps=int(train_cfg.get("muon_ns_steps", 5)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    print(
        f"[mfschat] 优化器: Muon (矩阵 lr={muon_lr}, 其余 AdamW lr={lr}, "
        f"矩阵参数 {len(opt.muon_params)} 个)"
    )
    return {"optimizers": (opt, None)}


def make_reward_adapters(reward_names: list[str], reward_kwargs: dict) -> list:
    """注册表 reward -> TRL reward 函数适配器（多维分数合成一维）.

    给 grpo / rloo 等在线 RL stage 共用。
    """
    from mfschat.data.rewards import combine_scores, get_reward

    adapters = []
    for name in reward_names:
        fn = get_reward(name)  # 未注册名直接抛 KeyError，明示可用名单
        fn_kw = dict(reward_kwargs.get(name, {}) or {})

        def _adapter(prompts, completions, _fn=fn, _kw=fn_kw, **kw):
            dims = _fn(prompts, completions, **{**_kw, **kw})
            return combine_scores(dims)

        _adapter.__name__ = f"reward_{name}"
        adapters.append(_adapter)
    return adapters


def make_groupwise_adapter(rl_cfg: dict, num_generations: int, tokenizer=None):
    """组级奖励适配器（MiMo GRS/GAR/组相对长度惩罚，data.rewards.groupwise）。

    rl.groupwise 配置：
        outcome: 结果 reward 名（必填）
        sol / beh: rubric 分数 reward 名（可选，两者齐备时走 GRS 乘性合成）
        quality: GAR 质量因子 reward 名（可选，返回 (0,1]，0=作弊置零）
        gar_lambda_cap: float -> 3.0
        length_penalty: dict | bool（组相对长度惩罚参数，见 groupwise.py）
    返回单个 TRL reward func。批次按 num_generations 连续分组（与
    TRL 自身的 group reshape 同口径）。GAR 开启时返回的是
    A^new + 组均值奖励，stage 需配 scale_rewards="none" 才严格等价。
    """
    from mfschat.data.rewards import combine_scores, get_reward
    from mfschat.data.rewards.groupwise import (
        gar_redistribute,
        group_length_penalty,
        grs_combine,
    )

    gw = dict(rl_cfg.get("groupwise") or {})
    outcome_name = gw.get("outcome")
    if not outcome_name:
        raise ValueError("rl.groupwise.outcome 必填（结果 reward 名）")
    reward_kwargs = rl_cfg.get("reward_kwargs", {}) or {}

    def comp(name):
        fn = get_reward(name)
        kw = dict(reward_kwargs.get(name, {}) or {})

        def _c(prompts, completions, **k):
            return combine_scores(fn(prompts, completions, **{**kw, **k}))

        return _c

    outcome_fn = comp(outcome_name)
    sol_fn = comp(gw["sol"]) if gw.get("sol") else None
    beh_fn = comp(gw["beh"]) if gw.get("beh") else None
    if (sol_fn is None) != (beh_fn is None):
        raise ValueError("rl.groupwise 的 sol/beh 必须成对出现（GRS 需要两个 rubric 分）")
    quality_fn = comp(gw["quality"]) if gw.get("quality") else None
    lp_cfg = gw.get("length_penalty")
    lam_cap = float(gw.get("gar_lambda_cap", 3.0))
    g = max(int(num_generations), 1)

    def _text(c) -> str:
        if isinstance(c, str):
            return c
        if isinstance(c, list):  # 对话式 completion：拼各段 text
            parts = []
            for msg in c:
                content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(content, str):
                    parts.append(content)
            return "\n".join(parts)
        return str(c)

    def _adapter(prompts, completions, **kw):
        n = len(completions)
        outcome_raw = outcome_fn(prompts, completions, **kw)
        r = outcome_raw
        if sol_fn is not None:
            r = grs_combine(
                r,
                sol_fn(prompts, completions, **kw),
                beh_fn(prompts, completions, **kw),
            )
        lengths = None
        if lp_cfg:
            if tokenizer is None:
                raise ValueError("groupwise.length_penalty 需要 tokenizer 计算 token 长度")
            lengths = [len(tokenizer.encode(_text(c))) for c in completions]
        quals = quality_fn(prompts, completions, **kw) if quality_fn else None
        out: list[float] = []
        for start in range(0, n, g):
            idx = list(range(start, min(start + g, n)))
            rg = [r[i] for i in idx]
            if lp_cfg:
                params = lp_cfg if isinstance(lp_cfg, dict) else {}
                rg = group_length_penalty(
                    rg,
                    [lengths[i] for i in idx],
                    pass_mask=[outcome_raw[i] > 0 for i in idx],
                    min_pass_rate=float(params.get("min_pass_rate", 0.0)),
                    percentile=float(params.get("percentile", 50.0)),
                    max_deduction=float(params.get("max_deduction", 0.2)),
                    delta=float(params.get("delta", 0.1)),
                    saturation=float(params.get("saturation", 1.0)),
                    gamma=float(params.get("gamma", 1.0)),
                )
            if quals is not None:
                adv = gar_redistribute(rg, [quals[i] for i in idx], lambda_cap=lam_cap)
                base = sum(rg) / len(rg)
                rg = [a + base for a in adv]
            out.extend(rg)
        return out

    _adapter.__name__ = "reward_groupwise"
    return _adapter


# ---------------------------------------------------------------- 训练参数
def build_ds_config(
    parallel_cfg: dict, dtype_str: str, train_cfg: dict | None = None
) -> dict | None:
    """DeepSpeed ZeRO 配置；非 deepspeed backend 返回 None.

    委托给 mfschat.train.parallel.deepspeed 的完整版（train_micro_batch_size、
    optimizer、ZeRO++ 等全量字段）；train_cfg 缺省时用最小默认，保证
    HF DeepSpeed 集成所需的 train_micro_batch_size_per_gpu 存在。
    """
    if parallel_cfg.get("backend", "deepspeed") != "deepspeed":
        return None
    from mfschat.train.parallel.deepspeed import build_ds_config_from_dict

    return build_ds_config_from_dict(parallel_cfg, train_cfg or {}, dtype_str)


def filtered_kwargs(cls, kwargs: dict) -> dict:
    """按目标类 __init__ 签名过滤 kwargs（版本兼容）。"""
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def build_config(cls, kwargs: dict, label: str):
    """签名过滤构造配置类；被丢弃的键打印告警（防静默误配）。"""
    kept = filtered_kwargs(cls, kwargs)
    dropped = [k for k in kwargs if k not in kept]
    if dropped:
        print(f"[mfschat] {label}: 当前版本不支持以下参数，已忽略: {dropped}")
    return cls(**kept)


_BASE_ARG_FIELDS = (
    "output_dir",
    "learning_rate",
    "num_train_epochs",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "warmup_ratio",
    "lr_scheduler_type",
    "weight_decay",
    "max_grad_norm",
    "logging_steps",
    "save_steps",
    "save_total_limit",
    "seed",
    "report_to",
    "bf16",
    "fp16",
    "gradient_checkpointing",
    "gradient_checkpointing_kwargs",
    "tf32",
    "max_steps",
    "dataloader_num_workers",
    "dataloader_pin_memory",
    "dataloader_persistent_workers",
    "deepspeed",
    "optim",
)


def base_args_dict(base_args, **extra) -> dict:
    """把基础 TrainingArguments 的通用字段展开为 dict（TRL 配置类共用）。

    stage 私有字段通过 extra 传入（覆盖同名基础字段）。
    """
    d = {f: getattr(base_args, f) for f in _BASE_ARG_FIELDS if hasattr(base_args, f)}
    d.update(extra)
    return d


# ---------------------------------------------------------------- 断点续训
def resolve_resume_checkpoint(output_dir: str, resume: Any = None) -> str | None:
    """解析 train.resume 配置 -> checkpoint 路径（无则返回 None）.

    resume 取值：
    - None / False / "none"：不续训
    - True / "auto" / "latest"：output_dir 下最新的 checkpoint-*
    - 路径字符串：直接用该 checkpoint 目录
    """
    if resume is None or resume is False:
        return None
    if isinstance(resume, str):
        r = resume.strip().lower()
        if r in ("none", "no", "false", ""):
            return None
        if r not in ("auto", "latest", "true", "yes"):
            # 视为路径
            if not os.path.isdir(resume):
                raise ValueError(f"train.resume 指向的 checkpoint 不存在：{resume}")
            return resume
    # auto：找最新的 checkpoint-*
    if not os.path.isdir(output_dir):
        return None
    ckpts = []
    for name in os.listdir(output_dir):
        if name.startswith("checkpoint-"):
            suffix = name.split("-", 1)[1]
            if suffix.isdigit():
                ckpts.append((int(suffix), os.path.join(output_dir, name)))
    if not ckpts:
        print(f"[mfschat] resume=auto 但 {output_dir} 下无 checkpoint，从头训练")
        return None
    ckpts.sort()
    path = ckpts[-1][1]
    print(f"[mfschat] 断点续训：{path}")
    return path


def train_with_resume(trainer, cfg, train_cfg: dict):
    """trainer.train() 的续训封装：读 train.resume，调 resume_from_checkpoint."""
    ckpt = resolve_resume_checkpoint(cfg.output_dir, train_cfg.get("resume"))
    if ckpt:
        return trainer.train(resume_from_checkpoint=ckpt)
    return trainer.train()


def _amp_flags(
    dtype_str: str, cuda: bool, has_ds: bool, backend: str, _bf16_ok: bool | None = None
) -> tuple[bool, bool]:
    """由模型 dtype 推导 TrainingArguments 的 (bf16, fp16) AMP 开关。

    权重已按 dtype 加载：bf16 无 scaler，AMP 开着无冲突；fp16 的 AMP 带
    GradScaler，会对 fp16 梯度 unscale 直接报错（Attempting to unscale FP16
    gradients），故纯 Trainer 路径关掉（纯 fp16 训练）。DeepSpeed/FSDP2 有
    各自的精度管理，不受此影响，保持原行为。

    _bf16_ok=False（SM<8，如 T4）时关掉 bf16 AMP：与 _resolve_dtype 的
    加载降级同口径，否则权重降 fp16 而 autocast 仍产 bf16 激活、同类
    gemm 拒绝换个位置再现。None 表示不门控（保持纯逻辑默认）。
    """
    use_bf16 = dtype_str == "bfloat16" and cuda and _bf16_ok is not False
    use_fp16 = dtype_str == "float16" and cuda and (has_ds or backend == "fsdp2")
    return use_bf16, use_fp16


def train_precision(cfg, train_cfg: dict) -> tuple[str, bool]:
    """解析训练精度配方 -> (load_dtype, amp_fp16)。

    全参 + float16 + 纯 Trainer（无 DeepSpeed/FSDP2）：纯 fp16 无 loss
    scaling 的 AdamW 会发散出全 NaN 权重（2026-10-29 Colab 实测，扫描
    4.94 亿 NaN），标准配方是 fp32 主权重 + AMP fp16，故加载 dtype 提升
    为 float32 并要求 TrainingArguments 开 fp16。其余情况按 yaml 原样。
    """
    model_cfg = section(cfg, "model")
    dtype_str = model_cfg.get("dtype", "bfloat16")
    if dtype_str != "float16":
        return dtype_str, False
    if section(cfg, "lora").get("finetuning_type", "full") != "full":
        return dtype_str, False
    parallel_cfg = section(cfg, "parallel")
    if parallel_cfg.get("backend", "deepspeed") == "fsdp2":
        return dtype_str, False
    if build_ds_config(parallel_cfg, dtype_str, train_cfg):
        return dtype_str, False
    return "float32", True


def make_stable_ce_trainer(**kwargs):
    """用 stable_cross_entropy（arXiv:2610.31642）替代 HF 内置 CE 的 Trainer。

    标准 CE 在目标 logit 领先 >~17（fp32）时 loss 与目标梯度被舍入为 0
    （Softmax Collapse）；这里对 logits 做 shift 后逐 token 用 margin 形式
    计算，梯度和恒为零。labels 缺失时回退内置实现。
    """
    from transformers import Trainer

    from mfschat.train.stable_losses import stable_cross_entropy

    class _StableCETrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **_kw):
            labels = inputs.get("labels")
            if labels is None:
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )
            fwd = {k: v for k, v in inputs.items() if k != "labels"}
            outputs = model(**fwd)
            logits = outputs.logits.float()
            loss = stable_cross_entropy(
                logits[:, :-1, :], labels[:, 1:], num_items=num_items_in_batch
            )
            return (loss, outputs) if return_outputs else loss

    return _StableCETrainer(**kwargs)


_SANITIZE_WARNS: dict[str, int] = {}


def sanitize_logits(logits, *, tag: str = "logits"):
    """采样/读出前的 logits 数值护栏：升 fp32 + 非有限值处理（带告警）。

    纯 fp16 前向（T4 等机器上小模型常见）在个别位置会吐 NaN/+inf
    logits；下游 softmax/multinomial 遇到整行 NaN/+inf 会抛
    RuntimeError（2026-10-30 Colab v9 rlcd/rlcd2 首个采样步实测）。
    处理口径：NaN -> -inf（该 token 无可用偏好信息，不可采样），
    +inf -> 本行最大有限值（保留「模型笃定」语义且不溢出），整行无
    有限值 -> 整行置 0（均匀分布兜底）。每次实际修正都打印告警
    （每 tag 至多 5 次），不静默吞。
    """
    import torch

    x = logits.float()
    nan_mask = torch.isnan(x)
    posinf_mask = torch.isinf(x) & (x > 0)
    n_bad = int(nan_mask.sum()) + int(posinf_mask.sum())
    fixed = x.clone()
    if bool(posinf_mask.any()):
        finite = torch.where(torch.isfinite(x), x, torch.full_like(x, float("-inf")))
        row_max = finite.max(dim=-1, keepdim=True).values
        row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
        fixed = torch.where(posinf_mask, row_max.expand_as(fixed), fixed)
    if bool(nan_mask.any()):
        fixed = torch.where(nan_mask, torch.full_like(fixed, float("-inf")), fixed)
    empty = ~torch.isfinite(fixed).any(dim=-1)
    n_empty = int(empty.sum())
    if n_empty:
        fixed[empty] = 0.0
    if n_bad or n_empty:
        _SANITIZE_WARNS[tag] = _SANITIZE_WARNS.get(tag, 0) + 1
        if _SANITIZE_WARNS[tag] <= 5:
            print(
                f"[mfschat][{tag}] logits 非有限值已护栏处理："
                f"NaN/+inf {n_bad} 处、整行兜底 {n_empty} 行"
                "（NaN->-inf，+inf->行内最大有限值）"
            )
    return fixed


def make_sampling_processor():
    """generate(do_sample=True) 的采样护栏 LogitsProcessor。

    transformers 的 _sample 对经 warper 的 scores 直接 softmax +
    multinomial；库自带 InfNanRemoveLogitsProcessor 只在
    generation_config.remove_invalid_values=True 时才进链（默认
    关），且静默改值。本处理器在采样 softmax 之前调用
    sanitize_logits（fp32 + 非有限处理 + 告警），保证喂给
    multinomial 的概率行有限、非负。
    """
    from transformers.generation import LogitsProcessor

    class _SamplingGuard(LogitsProcessor):
        def __call__(self, input_ids, scores):
            return sanitize_logits(scores, tag="sampling")

    return _SamplingGuard()


def build_training_args(cfg, train_cfg: dict, **overrides):
    """构造 transformers.TrainingArguments（签名过滤，版本兼容）。"""
    import torch
    from transformers import TrainingArguments

    model_cfg = section(cfg, "model")
    dtype_str = model_cfg.get("dtype", "bfloat16")
    parallel_cfg = section(cfg, "parallel")
    backend = parallel_cfg.get("backend", "deepspeed")
    ds_config = build_ds_config(parallel_cfg, dtype_str, train_cfg)
    use_bf16, use_fp16 = _amp_flags(
        dtype_str,
        torch.cuda.is_available(),
        bool(ds_config),
        backend,
        _bf16_ok=_bf16_supported(),
    )
    _, amp_fp16 = train_precision(cfg, train_cfg)
    if amp_fp16 and torch.cuda.is_available():
        use_fp16 = True
        print("[mfschat] 全参 fp16：fp32 主权重 + AMP fp16（纯 fp16 无 loss scaling 会发散）")
    elif dtype_str == "float16" and torch.cuda.is_available() and not use_fp16:
        print("[mfschat] dtype=float16：AMP GradScaler 关闭（LoRA/冻结路径可训梯度为 fp32）")
    if ds_config and not torch.cuda.is_available():
        raise RuntimeError(
            "DeepSpeed ZeRO 需要 GPU，当前无 CUDA；"
            "请在 GPU 机器运行，或 parallel.backend 改为 none/fsdp2。"
        )
    fsdp_mode, fsdp_config = None, None
    if backend == "fsdp2":
        from mfschat.train.args import ParallelArgs, TrainArgs
        from mfschat.train.parallel.fsdp2 import build_fsdp_config

        if not torch.cuda.is_available():
            raise RuntimeError(
                "FSDP2 需要 GPU，当前无 CUDA；请在 GPU 机器运行，或 parallel.backend 改为 none。"
            )
        fsdp_mode, fsdp_config = build_fsdp_config(
            ParallelArgs.from_dict(dict(parallel_cfg)),
            TrainArgs.from_dict(dict(train_cfg)),
            transformer_layer_cls=parallel_cfg.get("transformer_layer_cls"),
        )
    elif backend == "deepspeed" and int(parallel_cfg.get("ulysses_sp_size", 1) or 1) > 1:
        # DeepSpeed Ulysses：ds config 加 sequence_parallel_size；
        # attention 替换在 load_causal_lm（register_ulysses_attention）里完成
        from mfschat.train.parallel.ulysses import enable_deepspeed_ulysses

        enable_deepspeed_ulysses(ds_config, int(parallel_cfg["ulysses_sp_size"]))
    report_to = train_cfg.get("report_to", "none")
    if isinstance(report_to, str):
        report_to = [report_to] if report_to != "none" else []
    num_workers = train_cfg.get("dataloader_num_workers", -1)
    if num_workers is None or int(num_workers) < 0:
        num_workers = section(cfg, "data").get("num_workers", 0)
    kwargs = dict(
        output_dir=cfg.output_dir,
        learning_rate=train_cfg.get("lr", 2e-5),
        num_train_epochs=train_cfg.get("epochs", 1),
        per_device_train_batch_size=train_cfg.get("batch_size", 1),
        gradient_accumulation_steps=train_cfg.get("grad_accum", 1),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.03),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        weight_decay=train_cfg.get("weight_decay", 0.0),
        max_grad_norm=train_cfg.get("max_grad_norm", 1.0),
        logging_steps=train_cfg.get("logging_steps", 10),
        save_steps=train_cfg.get("save_steps", 500),
        save_total_limit=train_cfg.get("save_total_limit", 3),
        seed=train_cfg.get("seed", 42),
        report_to=report_to,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", False),
        gradient_checkpointing_kwargs=(
            {"use_reentrant": False} if train_cfg.get("gradient_checkpointing") else None
        ),
        torch_compile=train_cfg.get("torch_compile", False),
        # tf32 仅 Ampere+（SM>=8）有效：Turing 等老卡上 TrainingArguments 会
        # 直接抛 ValueError（2026-10-27 Colab T4 真机实测：SFT/DS/FSDP/GRPO 同因失败）
        tf32=bool(train_cfg.get("tf32", True)) and _tf32_supported(),
        max_steps=train_cfg.get("max_steps", -1),
        dataloader_num_workers=int(num_workers),
        dataloader_pin_memory=train_cfg.get("dataloader_pin_memory", True),
        dataloader_persistent_workers=bool(
            train_cfg.get("dataloader_persistent_workers", False) and int(num_workers) > 0
        ),
    )
    optim = train_cfg.get("optim", "adamw_torch")
    if optim and optim != "muon":
        # muon 由 maybe_muon_optimizers 以实例注入，不走 args.optim
        kwargs["optim"] = optim
    if ds_config:
        kwargs["deepspeed"] = ds_config
    if fsdp_mode:
        kwargs["fsdp"] = fsdp_mode
        kwargs["fsdp_config"] = fsdp_config
    kwargs.update(overrides)
    return TrainingArguments(**filtered_kwargs(TrainingArguments, kwargs))


# ---------------------------------------------------------------- 各 stage 行格式
def dpo_rows(samples: list[Sample], tokenizer) -> list[dict]:
    rows = []
    for s in samples:
        if not s.chosen or not s.rejected:
            continue
        prompt = s.prompt or render_chat(msgs_to_dicts(s.messages), tokenizer, True)
        rows.append(
            {
                "prompt": prompt,
                "chosen": "".join(m.text_only() for m in s.chosen).strip(),
                "rejected": "".join(m.text_only() for m in s.rejected).strip(),
            }
        )
    return rows


def rm_rows(samples: list[Sample], tokenizer) -> list[dict]:
    rows = []
    for s in samples:
        if not s.chosen or not s.rejected:
            continue
        rows.append(
            {
                "prompt": s.prompt or render_chat(msgs_to_dicts(s.messages), tokenizer, True),
                "chosen": "".join(m.text_only() for m in s.chosen).strip(),
                "rejected": "".join(m.text_only() for m in s.rejected).strip(),
            }
        )
    return rows


def kto_rows(samples: list[Sample], tokenizer) -> list[dict]:
    rows = []
    for s in samples:
        prompt = s.prompt or render_chat(msgs_to_dicts(s.messages), tokenizer, True)
        for msgs, label in ((s.chosen, True), (s.rejected, False)):
            if not msgs:
                continue
            rows.append(
                {
                    "prompt": prompt,
                    "completion": "".join(m.text_only() for m in msgs).strip(),
                    "label": label,
                }
            )
    return rows


def grpo_rows(samples: list[Sample], tokenizer) -> list[dict]:
    """GRPO 行：prompt + 透传 meta（如 answer/answers）给 reward 函数作 kwargs."""
    rows = []
    for s in samples:
        prompt = s.prompt or render_chat(msgs_to_dicts(s.messages), tokenizer, True)
        if not prompt.strip():
            continue
        row = {"prompt": prompt}
        for k in ("answer", "answers", "task", "difficulty"):
            if k in s.meta:
                row[k] = s.meta[k]
        rows.append(row)
    return rows
