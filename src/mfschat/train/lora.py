"""LoRA 系列装配：finetuning_type 分流、target 自动发现、qlora/unsloth。

torch / transformers / peft / unsloth 全部函数内懒导入，
模块顶层只依赖标准库 + mfschat.train.args。
"""

from __future__ import annotations

from typing import Any

from .args import LoraArgs

FINETUNE_TYPES = (
    "lora",
    "qlora",
    "dora",
    "rslora",
    "pissa",
    "ia3",
    "prompt",
    "prefix",
    "freeze",
    "full",
)
# lora_target="default" 时的 qkv(+o) 名单（Llama/Qwen 系命名）
DEFAULT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

_ALIAS = {"rsLoRA": "rslora", "rslora": "rslora", "doRA": "dora"}


def _normalize_ftype(ftype: str) -> str:
    f = _ALIAS.get(ftype, ftype).lower()
    if f not in FINETUNE_TYPES:
        raise ValueError(f"未知 finetuning_type={ftype!r}，可选 {FINETUNE_TYPES}")
    return f


def resolve_target_modules(model: Any, args: LoraArgs) -> list[str]:
    """解析 lora_target：all=自动发现全部 nn.Linear；default=qkv；否则逗号名单。"""
    t = (args.lora_target or "default").strip().lower()
    if t == "default":
        return list(DEFAULT_TARGET_MODULES)
    if t != "all":
        names = [x.strip() for x in args.lora_target.split(",") if x.strip()]
        if not names:
            raise ValueError(f"lora_target={args.lora_target!r} 解析为空")
        return names
    # all：扫描全部 nn.Linear（借鉴旧项目 training_utils 的自动发现思路）
    try:
        import torch
    except ImportError as e:
        raise ImportError("lora_target='all' 需要 torch 来扫描 nn.Linear") from e
    names: set[str] = set()
    for mod_name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            names.add(mod_name.split(".")[-1])
    if args.exclude_lm_head:
        names.discard("lm_head")
    if not names:
        raise ValueError("lora_target='all' 未在模型中发现任何 nn.Linear")
    return sorted(names)


def load_quantized_model(model_args, args: LoraArgs):
    """QLoRA 用的 4bit 量化加载（bnb NF4）。返回 (model, tokenizer)。

    说明：QLoRA 的量化发生在模型加载时（不是 adapter 装配时），
    所以训练入口对 finetuning_type=qlora 应先调本函数拿 model，
    再调 init_adapter(model, args)（内部会自动做 prepare_model_for_kbit_training）。
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as e:
        raise ImportError(
            "qlora 需要 transformers + bitsandbytes：pip install 'mfschat[qlora]'"
        ) from e
    try:
        import torch
    except ImportError as e:
        raise ImportError("qlora 需要 torch（且需要 GPU，CPU 上 bnb 4bit 不可用）") from e
    if not torch.cuda.is_available():
        raise RuntimeError("qlora 的 bitsandbytes 4bit 量化需要 GPU，当前无可用 CUDA")
    compute_dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }.get(model_args.dtype, torch.bfloat16)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        quantization_config=bnb_cfg,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=_resolve_attn(model_args.attn_implementation),
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code
    )
    return model, tokenizer


def _resolve_attn(value):
    from mfschat.train.stages._common import resolve_attn_implementation

    return resolve_attn_implementation(value)


def load_unsloth_model(model_args, args: LoraArgs, max_seq_length: int = 4096):
    """unsloth 加速路径的模型加载。返回 (model, tokenizer)。

    unsloth 通过 Triton 手写 kernel 加速 LoRA 训练（约 2x），
    要求模型经 FastLanguageModel.from_pretrained 加载才能吃满加速。
    """
    try:
        from unsloth import FastLanguageModel
    except ImportError as e:
        raise ImportError("use_unsloth=True 需要 unsloth：pip install 'mfschat[unsloth]'") from e
    try:
        import torch
    except ImportError as e:
        raise ImportError("unsloth 需要 torch（且需要 GPU）") from e
    if not torch.cuda.is_available():
        raise RuntimeError("unsloth 加速需要 GPU，当前无可用 CUDA")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_args.model_name_or_path,
        max_seq_length=max_seq_length,
        dtype=None,  # None = 自动（优先 bf16）
        load_in_4bit=(args.finetuning_type.lower() == "qlora"),
    )
    return model, tokenizer


def init_adapter(model: Any, args: LoraArgs | dict):
    """按 finetuning_type 给 model 装配 adapter。返回 (model, peft_config)。

    - full/freeze：不走 peft，peft_config 为 None
    - lora/qlora/dora/rslora/pissa：peft LoraConfig + get_peft_model
    - use_unsloth=True：走 unsloth FastLanguageModel.get_peft_model（懒导入）
    - args 可为 LoraArgs 或普通 dict（stages 透传 cfg.extra["lora"] 时用 dict）
    """
    if isinstance(args, dict):
        args = LoraArgs.from_dict(args)
    ftype = _normalize_ftype(args.finetuning_type)

    if ftype == "full":
        return model, None
    if ftype == "freeze":
        # 冻结全部参数，仅放行 modules_to_save（如分类头 / norm）
        for p in model.parameters():
            p.requires_grad = False
        for name, p in model.named_parameters():
            if any(k in name for k in args.modules_to_save):
                p.requires_grad = True
        return model, None

    if ftype in ("ia3", "prompt", "prefix"):
        # 非 LoRA 系 PEFT：参数高效微调的另外三条路线
        try:
            from peft import get_peft_model
        except ImportError as e:
            raise ImportError(f"{ftype} 微调需要 peft：pip install 'mfschat[lora]'") from e
        if ftype == "ia3":
            from peft import IA3Config

            # peft 要求 feedforward_modules ⊆ target_modules
            targets = resolve_target_modules(model, args)
            ff = ["down_proj"]
            targets = sorted(set(targets) | set(ff))
            peft_cfg = IA3Config(
                target_modules=targets,
                feedforward_modules=ff,
                task_type="CAUSAL_LM",
            )
        elif ftype == "prompt":
            from peft import PromptTuningConfig, PromptTuningInit

            peft_cfg = PromptTuningConfig(
                task_type="CAUSAL_LM",
                num_virtual_tokens=args.num_virtual_tokens,
                prompt_tuning_init=(
                    PromptTuningInit.TEXT if args.prompt_init_text else PromptTuningInit.RANDOM
                ),
                prompt_tuning_init_text=args.prompt_init_text or None,
            )
        else:  # prefix
            from peft import PrefixTuningConfig

            peft_cfg = PrefixTuningConfig(
                task_type="CAUSAL_LM",
                num_virtual_tokens=args.num_virtual_tokens,
            )
        return get_peft_model(model, peft_cfg), peft_cfg

    target_modules = resolve_target_modules(model, args)

    if args.use_unsloth:
        try:
            from unsloth import FastLanguageModel
        except ImportError as e:
            raise ImportError(
                "use_unsloth=True 需要 unsloth：pip install 'mfschat[unsloth]'"
            ) from e
        peft_kwargs: dict[str, Any] = dict(
            r=args.lora_rank,
            target_modules=target_modules,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=3407,
            use_rslora=(ftype == "rslora"),
        )
        if ftype == "dora":
            peft_kwargs["use_dora"] = True
        if ftype == "pissa":
            peft_kwargs["init_lora_weights"] = "pissa"
        model = FastLanguageModel.get_peft_model(model, **peft_kwargs)
        return model, None  # config 已内化在 unsloth 模型中

    try:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    except ImportError as e:
        raise ImportError("LoRA 微调需要 peft：pip install 'mfschat[lora]'") from e

    if ftype == "qlora":
        # qlora 要求 model 已 4bit 量化加载（见 load_quantized_model）；
        # 这里做 k-bit 训练前的常规准备（关 cache、开梯度检查点等）
        model = prepare_model_for_kbit_training(model)

    cfg_kwargs: dict[str, Any] = dict(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    if ftype == "dora":
        cfg_kwargs["use_dora"] = True  # DoRA：权重分解的 LoRA
    elif ftype == "rslora":
        cfg_kwargs["use_rslora"] = True  # rsLoRA：rank-stabilized scaling
    elif ftype == "pissa":
        cfg_kwargs["init_lora_weights"] = "pissa"  # PiSSA：主奇异向量初始化

    peft_config = LoraConfig(**cfg_kwargs)
    model = get_peft_model(model, peft_config)
    return model, peft_config
