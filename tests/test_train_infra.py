"""训练基础设施测试：纯 Python 可跑，无 torch/GPU 依赖。

torch 未安装时，chunk_ce 的数值测试自动跳过（注明原因）；
其余测试（args / ds_config / fsdp / megatron / ulysses / runner）
均在裸 Python 下可跑。

运行：python3 tests/test_train_infra.py
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mfschat.train.args import (
    DataArgs,
    LoraArgs,
    ModelArgs,
    ParallelArgs,
    RLArgs,
    TrainArgs,
)
from mfschat.train.chunk_ce import chunked_cross_entropy
from mfschat.train.lora import _normalize_ftype, resolve_target_modules
from mfschat.train.parallel import (
    build_ds_config,
    build_fsdp_config,
    enable_deepspeed_ulysses,
    megatron_extra_args,
)
from mfschat.train.parallel.megatron import hf_to_megatron
from mfschat.train.runner import (
    apply_overrides,
    build_config_from_cli,
    build_stage_config,
    load_yaml_config,
)

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import yaml  # noqa: F401

    HAS_YAML = True
except ImportError:
    HAS_YAML = False

PASS, FAIL, SKIP = 0, 0, 0


def check(name, fn):
    global PASS, FAIL, SKIP
    try:
        r = fn()
    except AssertionError as e:
        FAIL += 1
        print(f"FAIL {name}: {e}")
    except Exception as e:  # noqa: BLE001
        FAIL += 1
        print(f"ERROR {name}: {type(e).__name__}: {e}")
    else:
        if r == "skip":
            SKIP += 1
            print(f"SKIP {name}")
        else:
            PASS += 1
            print(f"ok   {name}")


# ---------- args ----------


def t_args_defaults():
    m = ModelArgs()
    assert m.dtype == "bfloat16" and m.attn_implementation == "auto"
    d = DataArgs()
    assert d.max_length == 4096 and d.packing is False
    lo = LoraArgs()
    assert lo.finetuning_type == "full" and lo.lora_rank == 8 and lo.lora_alpha == 16
    t = TrainArgs()
    assert t.lr == 2e-4 and t.grad_accum == 8 and t.output_dir == "outputs"
    r = RLArgs()
    assert r.num_generations == 8 and r.advantage_estimator == "grpo"
    p = ParallelArgs()
    assert p.backend == "deepspeed" and p.zero_stage == 2 and p.ulysses_sp_size == 1


def t_args_from_dict():
    m = ModelArgs.from_dict({"model_name_or_path": "Qwen/Qwen2.5-7B", "dtype": "float16"})
    assert m.model_name_or_path == "Qwen/Qwen2.5-7B" and m.dtype == "float16"
    assert m.trust_remote_code is False  # 默认值保留
    lo = LoraArgs.from_dict({"finetuning_type": "qlora", "lora_target": "all"})
    assert lo.finetuning_type == "qlora" and lo.lora_target == "all"
    r = RLArgs.from_dict({"reward_names": ["acc", "fmt"], "reward_weights": [1.0, 0.5]})
    assert r.reward_names == ["acc", "fmt"]


def t_args_unknown_key():
    try:
        TrainArgs.from_dict({"lr": 1e-4, "no_such_key": 1})
    except ValueError as e:
        assert "no_such_key" in str(e)
    else:
        raise AssertionError("未知键应抛 ValueError")


# ---------- deepspeed ----------


def t_ds_zero3_cpu_offload_zeropp():
    par = ParallelArgs(backend="deepspeed", zero_stage=3, cpu_offload=True, zeropp=True)
    tr = TrainArgs(lr=1e-4, batch_size=2, grad_accum=4)
    cfg = build_ds_config(par, tr, dtype="bfloat16", total_steps=1000)
    z = cfg["zero_optimization"]
    assert z["stage"] == 3
    assert z["offload_optimizer"]["device"] == "cpu"
    assert z["offload_param"]["device"] == "cpu"
    # ZeRO++ 官方开关（deepspeed 0.19 实测：zero_hierarchical_allgather 已不存在）
    assert "zero_hierarchical_allgather" not in z
    assert z["zero_quantized_weights"] is True
    assert z["zero_quantized_gradients"] is True
    assert cfg["bf16"]["enabled"] is True
    assert cfg["train_micro_batch_size_per_gpu"] == 2
    assert cfg["gradient_accumulation_steps"] == 4
    s = cfg["scheduler"]["params"]
    assert s["warmup_num_steps"] == 30 and s["total_num_steps"] == 1000  # 1000*0.03


def t_ds_zero2_nvme_no_scheduler():
    par = ParallelArgs(zero_stage=2, nvme_offload=True)
    cfg = build_ds_config(par, TrainArgs(), dtype="float16")
    z = cfg["zero_optimization"]
    assert z["offload_optimizer"]["device"] == "nvme"
    assert "offload_param" not in z  # 仅 stage3 有
    assert "scheduler" not in cfg  # 未给 total_steps 则不带 scheduler
    assert cfg["fp16"]["enabled"] is True


def t_ds_bad_stage():
    try:
        build_ds_config(ParallelArgs(zero_stage=5), TrainArgs())
    except ValueError:
        pass
    else:
        raise AssertionError("zero_stage=5 应抛 ValueError")


def t_ds_both_offload():
    try:
        build_ds_config(
            ParallelArgs(zero_stage=3, cpu_offload=True, nvme_offload=True), TrainArgs()
        )
    except ValueError:
        pass
    else:
        raise AssertionError("双 offload 应抛 ValueError")


# ---------- fsdp2 ----------


def t_fsdp2_mapping():
    mode, cfg = build_fsdp_config(
        ParallelArgs(backend="fsdp2", zero_stage=3),
        TrainArgs(),
        transformer_layer_cls="LlamaDecoderLayer",
    )
    assert mode == "full_shard"
    assert cfg["fsdp_version"] == 2
    assert cfg["fsdp_transformer_layer_cls_to_wrap"] == "LlamaDecoderLayer"
    mode2, _ = build_fsdp_config(ParallelArgs(backend="fsdp2", zero_stage=2), TrainArgs())
    assert mode2 == "shard_grad_op"
    mode1, cfg1 = build_fsdp_config(
        ParallelArgs(backend="fsdp2", zero_stage=1, cpu_offload=True), TrainArgs()
    )
    assert mode1 == "no_shard" and cfg1["fsdp_offload_params"] is True


# ---------- ulysses ----------


def t_ulysses_pure_dict_op():
    # enable_deepspeed_ulysses 是纯 dict 操作，不要求 deepspeed 已安装
    cfg = enable_deepspeed_ulysses({"zero_optimization": {"stage": 2}}, 2)
    assert cfg["sequence_parallel_size"] == 2


def t_ulysses_bad_sp():
    try:
        enable_deepspeed_ulysses({}, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("sp_size=1 应抛 ValueError")


# ---------- megatron ----------


def t_megatron_passthrough():
    par = ParallelArgs(backend="megatron", tp_size=4, pp_size=2, ulysses_sp_size=2)
    args = megatron_extra_args(par)
    assert args == [
        "--tensor-model-parallel-size",
        "4",
        "--pipeline-model-parallel-size",
        "2",
        "--sequence-parallel",
    ], args
    par2 = ParallelArgs(backend="megatron", tp_size=8, pp_size=1)
    assert megatron_extra_args(par2) == [
        "--tensor-model-parallel-size",
        "8",
        "--pipeline-model-parallel-size",
        "1",
    ]
    par3 = ParallelArgs(backend="megatron", tp_size=4, pp_size=1, cp_size=2)
    assert megatron_extra_args(par3) == [
        "--tensor-model-parallel-size",
        "4",
        "--pipeline-model-parallel-size",
        "1",
        "--context-parallel-size",
        "2",
    ]
    try:
        megatron_extra_args(ParallelArgs(backend="deepspeed"))
    except ValueError:
        pass
    else:
        raise AssertionError("backend 非 megatron 应抛 ValueError")


# ---------- ds config 对 deepspeed 0.19 schema 的校验 ----------

# deepspeed-0.19.7/deepspeed/runtime/zero/config.py DeepSpeedZeroConfig 的字段
# （2026-10-19 从 sdist 实测提取），未知 key 会被 DS 拒绝
_DS_ZERO_FIELDS = {
    "stage",
    "allgather_partitions",
    "allgather_bucket_size",
    "overlap_comm",
    "overlap_allgather",
    "reduce_scatter",
    "reduce_bucket_size",
    "contiguous_gradients",
    "ignore_unused_parameters",
    "round_robin_gradients",
    "zero_hpz_partition_size",
    "zero_quantized_weights",
    "zero_quantized_nontrainable_weights",
    "zero_quantized_gradients",
    "memory_efficient_linear",
    "override_module_apply",
    "zeropp_loco_param",
    "log_trace_cache_warnings",
    "enable_sanity_checks",
    "offload_param",
    "offload_optimizer",
    "cpu_offload_param",
    "cpu_offload",
    "sub_group_size",
    "elastic_checkpoint",
    "ignore_unused_parameters",
    "pin_memory",
    "allgather_sequential",
}


def t_ds_keys_match_deepspeed_schema():
    from mfschat.train.parallel.deepspeed import build_ds_config_from_dict

    for stage, extra in [
        (1, {}),
        (2, {"cpu_offload": True}),
        (3, {"nvme_offload": True, "zeropp": True}),
    ]:
        cfg = build_ds_config_from_dict(
            {"backend": "deepspeed", "zero_stage": stage, **extra},
            {"lr": 1e-4, "batch_size": 2, "grad_accum": 4},
            "bfloat16",
        )
        z = cfg["zero_optimization"]
        unknown = set(z) - _DS_ZERO_FIELDS
        assert not unknown, f"stage={stage} 未知 zero key: {unknown}"
        # HF DeepSpeed 集成必需的 batch 字段
        assert cfg["train_micro_batch_size_per_gpu"] == 2
        assert cfg["gradient_accumulation_steps"] == 4
    # _common 的 build_ds_config 委托给完整版
    from mfschat.train.stages._common import build_ds_config as common_build_ds

    c = common_build_ds({"backend": "deepspeed", "zero_stage": 2}, "bfloat16", {"batch_size": 1})
    assert c["train_micro_batch_size_per_gpu"] == 1
    assert common_build_ds({"backend": "fsdp2"}, "bfloat16") is None


def t_megatron_missing_pkg():
    # hf_to_megatron 已做实（torch 直写，不依赖 megatron-lm）：
    # 不存在目录应报清晰的 ValueError；缺 safetensors 则跳过
    try:
        import safetensors  # noqa: F401
    except ImportError:
        return "skip"
    try:
        hf_to_megatron("/tmp/a", "/tmp/b", ParallelArgs(backend="megatron"))
    except ValueError as e:
        assert "不存在" in str(e)
    else:
        raise AssertionError("缺目录时应抛 ValueError")


def t_megatron_roundtrip_config_copy():
    # 往返 + config_source：输出目录应带 config.json 且数值精确一致
    try:
        import safetensors  # noqa: F401
        import torch
        from safetensors.torch import load_file, save_file
    except ImportError:
        return "skip"
    import json
    import os
    import tempfile

    from mfschat.train.parallel.megatron import megatron_to_hf

    with tempfile.TemporaryDirectory() as td:
        hf_dir, mg_dir, back_dir = (os.path.join(td, d) for d in ("hf", "mg", "back"))
        os.makedirs(hf_dir)
        # 最小 GQA 权重集（1 层，heads=4，kv=2，hidden=64）
        sd = {}
        sd["model.embed_tokens.weight"] = torch.randn(128, 64)
        for name, shape in [
            ("self_attn.q_proj.weight", (64, 64)),
            ("self_attn.k_proj.weight", (32, 64)),
            ("self_attn.v_proj.weight", (32, 64)),
            ("self_attn.o_proj.weight", (64, 64)),
            ("mlp.gate_proj.weight", (128, 64)),
            ("mlp.up_proj.weight", (128, 64)),
            ("mlp.down_proj.weight", (64, 128)),
            ("input_layernorm.weight", (64,)),
            ("post_attention_layernorm.weight", (64,)),
        ]:
            sd[f"model.layers.0.{name}"] = torch.randn(*shape)
        sd["model.norm.weight"] = torch.randn(64)
        sd["lm_head.weight"] = torch.randn(128, 64)
        save_file(sd, os.path.join(hf_dir, "model.safetensors"))
        with open(os.path.join(hf_dir, "config.json"), "w") as f:
            json.dump({"architectures": ["LlamaForCausalLM"], "hidden_size": 64}, f)
        par = ParallelArgs(backend="megatron", tp_size=2)
        hf_to_megatron(hf_dir, mg_dir, par, model_family="llama")
        megatron_to_hf(mg_dir, back_dir, par, model_family="llama", config_source=hf_dir)
        assert os.path.exists(os.path.join(back_dir, "config.json")), "config.json 应被拷入"
        back = load_file(os.path.join(back_dir, "model.safetensors"))
        assert set(back) == set(sd)
        for k in sd:
            assert torch.equal(back[k], sd[k]), f"往返不一致: {k}"


def t_tf32_gate():
    from mfschat.train.stages._common import _tf32_supported

    assert _tf32_supported((7, 5)) is False  # T4 Turing
    assert _tf32_supported((8, 0)) is True  # A100 Ampere
    assert _tf32_supported((9, 0)) is True  # H100 Hopper
    assert _tf32_supported((12, 0)) is True  # Blackwell


def t_sft_tokenize_batchencoding():
    # transformers 5.x 的 apply_chat_template 返回 BatchEncoding（dict 形）：
    # tokenize_sft_example 必须归一成纯 int 列表，不能把 Encoding 塞进样本
    from mfschat.train.stages._common import tokenize_sft_example

    class DictTok:
        def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=False):
            ids = []
            for m in msgs:
                ids += [10, 11] if m["role"] == "user" else [20, 21, 22]
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    ex = tokenize_sft_example(msgs, DictTok(), 128)
    assert ex is not None
    assert all(type(x) is int for x in ex["input_ids"]), ex["input_ids"]
    assert ex["input_ids"] == [10, 11, 20, 21, 22]
    assert ex["labels"] == [-100, -100, 20, 21, 22]

    class Enc:
        def __init__(self, ids):
            self.ids = ids

    class EncTok:
        def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=False):
            ids = []
            for m in msgs:
                ids += [10, 11] if m["role"] == "user" else [20, 21, 22]
            return Enc(ids)

    ex2 = tokenize_sft_example(msgs, EncTok(), 128)
    assert ex2 is not None and ex2["input_ids"] == [10, 11, 20, 21, 22]


# ---------- lora ----------


def t_lora_ftype_normalize():
    assert _normalize_ftype("rsLoRA") == "rslora"
    assert _normalize_ftype("QLoRA") == "qlora"
    try:
        _normalize_ftype("nope")
    except ValueError as e:
        assert "finetuning_type" in str(e)
    else:
        raise AssertionError("未知类型应抛 ValueError")


def t_lora_target_default_and_list():
    assert resolve_target_modules(None, LoraArgs(lora_target="default")) == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ]
    assert resolve_target_modules(None, LoraArgs(lora_target="q_proj, v_proj")) == [
        "q_proj",
        "v_proj",
    ]


# ---------- chunk_ce ----------


def t_chunk_ce_no_torch():
    if HAS_TORCH:
        return "skip"
    try:
        chunked_cross_entropy(lambda s, e: None, None)
    except ImportError as e:
        assert "torch" in str(e).lower()
    else:
        raise AssertionError("无 torch 时应抛 ImportError")


def t_chunk_ce_numeric():
    # 本机未装 torch 时跳过，并注明原因
    if not HAS_TORCH:
        print("     （注：本机无 torch，数值正确性测试跳过；需 GPU/CPU torch 环境实测）")
        return "skip"
    import torch.nn.functional as F

    torch.manual_seed(0)
    T, V = 130, 64  # 故意用非整除 chunk 的长度
    logits_full = torch.randn(T, V)
    labels = torch.randint(0, V, (T,))
    labels[::17] = -100
    ref = F.cross_entropy(logits_full, labels, ignore_index=-100)
    got = chunked_cross_entropy(lambda s, e: logits_full[s:e], labels, chunk_size=32)
    assert torch.allclose(got, ref, atol=1e-5), f"{got} vs {ref}"
    # 全忽略 -> 0
    z = chunked_cross_entropy(lambda s, e: logits_full[s:e], torch.full((T,), -100), chunk_size=32)
    assert float(z) == 0.0


# ---------- runner ----------


def t_cli_parse():
    path, ov = build_config_from_cli(
        [
            "--config",
            "examples/train_sft.yaml",
            "--set",
            "train.lr=1e-4",
            "--set",
            "lora.use_unsloth=true",
            "--set",
            "train.epochs=2.5",
        ]
    )
    assert path == "examples/train_sft.yaml"
    assert ov == {"train.lr": 1e-4, "lora.use_unsloth": True, "train.epochs": 2.5}


def t_apply_overrides():
    cfg = {"train": {"lr": 2e-4}, "lora": {}}
    apply_overrides(cfg, {"train.lr": 1e-4, "lora.lora_rank": 16})
    assert cfg["train"]["lr"] == 1e-4 and cfg["lora"]["lora_rank"] == 16


def t_build_stage_config():
    cfg = {
        "stage": "grpo",
        "model": {"model_name_or_path": "Qwen/Qwen2.5-7B"},
        "data": {"data_files": ["a.jsonl"], "format": "grpo"},
        "train": {"output_dir": "outputs/grpo"},
        "rl": {"num_generations": 16, "reward_names": ["acc"]},
        "parallel": {"backend": "deepspeed", "zero_stage": 3},
    }
    sc = build_stage_config(cfg)
    assert sc.stage == "grpo"
    assert sc.model_name_or_path == "Qwen/Qwen2.5-7B"
    assert sc.data_files == ["a.jsonl"]
    assert sc.output_dir == "outputs/grpo"
    assert sc.extra["rl"].num_generations == 16
    assert sc.extra["parallel"].zero_stage == 3
    assert sc.extra["lora"].finetuning_type == "full"  # 缺省段走默认值（全参，LoRA 须显式指定）


def t_no_lora_section_means_full_ft():
    """回归：yaml 不写 lora 段时必须是全参（旧默认 lora 会静默挂 adapter，
    产物只有 adapter 文件、无 config.json，下游量化/部署读不到 model_type）。"""
    from mfschat.train.runner import build_stage_config
    from mfschat.train.stages._common import maybe_apply_lora, section

    sc = build_stage_config(
        {
            "stage": "sft",
            "model": {"model_name_or_path": "m"},
            "data": {"data_files": ["a.jsonl"]},
            "train": {},
        }
    )
    assert section(sc, "lora")["finetuning_type"] == "full"
    sentinel = object()
    assert maybe_apply_lora(sentinel, sc) is sentinel  # 全参路径原样返回，不碰 peft


def t_amp_flags_fp16_scaler_conflict():
    """回归：fp16 权重 + 纯 Trainer 不能开 AMP fp16（GradScaler unscale FP16 梯度报错，
    2026-10-29 Colab 全参 SFT 实测）；DS/FSDP2 自有精度管理保持原行为。"""
    from mfschat.train.stages._common import _amp_flags

    assert _amp_flags("float16", True, False, "none") == (False, False)
    assert _amp_flags("float16", True, True, "deepspeed") == (False, True)
    assert _amp_flags("float16", True, False, "fsdp2") == (False, True)
    assert _amp_flags("bfloat16", True, False, "none") == (True, False)
    assert _amp_flags("float16", False, False, "none") == (False, False)
    assert _amp_flags("float32", True, False, "none") == (False, False)


def t_train_precision_amp_recipe():
    """全参 + fp16 + 纯 Trainer 必须提升为 fp32 主权重 + AMP fp16
    （纯 fp16 无 loss scaling 的 AdamW 实测发散出全 NaN 权重）。"""
    from mfschat.train.runner import build_stage_config
    from mfschat.train.stages._common import train_precision

    def prec(**kw):
        cfg = {
            "stage": "sft",
            "model": {"model_name_or_path": "m", "dtype": kw.get("dtype", "float16")},
            "data": {"data_files": ["a.jsonl"]},
            "train": {},
            "parallel": {"backend": kw.get("backend", "none")},
        }
        if "lora" in kw:
            cfg["lora"] = kw["lora"]
        sc = build_stage_config(cfg)
        return train_precision(sc, {})

    assert prec() == ("float32", True)  # 缺省全参 + fp16 + none
    assert prec(lora={"finetuning_type": "lora"}) == ("float16", False)
    assert prec(backend="deepspeed") == ("float16", False)
    assert prec(backend="fsdp2") == ("float16", False)
    assert prec(dtype="bfloat16") == ("bfloat16", False)


def t_stable_losses_softmax_fix():
    """arXiv:2610.31642 两 bug 的修正版性质（torch 2.14 标准实现仍中招）：
    collapse 例 loss/梯度不被舍入为 0 且梯度和为零；软目标 z_S==z_T 梯度恰为 0；
    中等 logit 下与标准 CE 等价。"""
    import torch
    import torch.nn.functional as F

    from mfschat.train.stable_losses import (
        stable_cross_entropy,
        stable_soft_target_cross_entropy,
    )

    z = torch.tensor([[9.0, -9.0, -9.0]], requires_grad=True)
    loss = stable_cross_entropy(z, torch.tensor([0]))
    loss.backward()
    assert abs(loss.item() - 3.046e-8) < 1e-9, loss.item()
    g = z.grad[0]
    assert abs(g[0].item() + 3.046e-8) < 1e-9 and abs(g.sum().item()) < 1e-12, g

    torch.manual_seed(0)
    zm = torch.randn(4, 50, requires_grad=True)
    tm = torch.tensor([3, 10, 49, 0])
    ref = F.cross_entropy(zm, tm)
    got = stable_cross_entropy(zm.detach().requires_grad_(True), tm)
    assert abs(ref.item() - got.item()) < 1e-6

    zt = torch.tensor([2.0, 1.0, 0.0])
    zs = zt.clone().requires_grad_(True)
    stable_soft_target_cross_entropy(zs, zt).backward()
    assert torch.equal(zs.grad, torch.zeros(3)), zs.grad  # 标准实现此处 ~6e-8 不为零


def t_load_yaml_missing():
    try:
        load_yaml_config("/tmp/no_such_mfschat.yaml")
    except ValueError as e:
        assert "不存在" in str(e)
    else:
        raise AssertionError("缺失文件应抛 ValueError")


def t_load_yaml_roundtrip():
    if not HAS_YAML:
        print("     （注：本机无 pyyaml，yaml 读写测试跳过）")
        return "skip"
    import yaml

    cfg = {"stage": "sft", "model": {"model_name_or_path": "m"}, "train": {"lr": 1e-4}}
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg, f)
        path = f.name
    try:
        sc = build_stage_config(load_yaml_config(path))
        assert sc.stage == "sft" and sc.extra["train"].lr == 1e-4
    finally:
        os.unlink(path)


# ---------- 断点续训 ----------


def t_resume_none():
    from mfschat.train.stages._common import resolve_resume_checkpoint

    assert resolve_resume_checkpoint("/tmp/xyz", None) is None
    assert resolve_resume_checkpoint("/tmp/xyz", False) is None
    assert resolve_resume_checkpoint("/tmp/xyz", "none") is None


def t_resume_auto():
    import os
    import tempfile

    from mfschat.train.stages._common import resolve_resume_checkpoint

    with tempfile.TemporaryDirectory() as d:
        for n in (100, 300, 50):
            os.makedirs(os.path.join(d, f"checkpoint-{n}"))
        got = resolve_resume_checkpoint(d, "auto")
        assert got is not None and got.endswith("checkpoint-300"), got
        assert resolve_resume_checkpoint(d, True).endswith("checkpoint-300")
        assert resolve_resume_checkpoint(os.path.join(d, "empty"), "auto") is None


def t_resume_explicit_path():
    import os
    import tempfile

    from mfschat.train.stages._common import resolve_resume_checkpoint

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "checkpoint-7")
        os.makedirs(p)
        assert resolve_resume_checkpoint(d, p) == p
        try:
            resolve_resume_checkpoint(d, os.path.join(d, "nope"))
        except ValueError:
            pass
        else:
            raise AssertionError("不存在的路径应抛 ValueError")


def t_load_samples_dedup_limit():
    import json as _json
    import os
    import tempfile

    from mfschat.train.runner import build_stage_config
    from mfschat.train.stages._common import load_samples

    def _row(u, a):
        return _json.dumps(
            {"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]}
        )

    rows = "\n".join([_row("hi", "yo"), _row("hi", "yo"), _row("a", "b"), _row("c", "d")]) + "\n"
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.jsonl")
        open(p, "w").write(rows)
        cfg = build_stage_config(
            {
                "stage": "sft",
                "model": {"model_name_or_path": "m"},
                "data": {"data_files": [p], "format": "openai_messages", "dedup": True},
                "train": {"output_dir": "o"},
            }
        )
        got = load_samples(cfg)
        assert len(got) == 3, len(got)  # 去掉 1 条重复
        cfg2 = build_stage_config(
            {
                "stage": "sft",
                "model": {"model_name_or_path": "m"},
                "data": {"data_files": [p], "format": "openai_messages", "max_samples": 2},
                "train": {"output_dir": "o"},
            }
        )
        assert len(load_samples(cfg2)) == 2


def t_megatron_gqa_roundtrip():
    try:
        import torch
    except ImportError:
        return "skip"
    from mfschat.train.parallel.megatron import (
        convert_hf_to_megatron_ranks,
        merge_megatron_ranks,
    )

    # GQA：hidden=32，q 头 4×8=32 行，kv 头 2×8=16 行；intermediate=48
    g = torch.Generator().manual_seed(3)

    def rnd(*shape):
        return torch.randn(*shape, generator=g)

    hf = {
        "model.embed_tokens.weight": rnd(64, 32),
        "model.norm.weight": rnd(32),
        "lm_head.weight": rnd(64, 32),
        "model.layers.0.input_layernorm.weight": rnd(32),
        "model.layers.0.post_attention_layernorm.weight": rnd(32),
        "model.layers.0.self_attn.q_proj.weight": rnd(32, 32),
        "model.layers.0.self_attn.k_proj.weight": rnd(16, 32),
        "model.layers.0.self_attn.v_proj.weight": rnd(16, 32),
        "model.layers.0.self_attn.o_proj.weight": rnd(32, 32),
        "model.layers.0.mlp.gate_proj.weight": rnd(48, 32),
        "model.layers.0.mlp.up_proj.weight": rnd(48, 32),
        "model.layers.0.mlp.down_proj.weight": rnd(32, 48),
    }
    ranks = convert_hf_to_megatron_ranks(hf, tp_size=2)
    # 每 rank qkv 布局 [q_r;k_r;v_r] = 16+8+8 = 32 行
    qkv0 = ranks[0]["transformer.layers.0.attention.query_key_value.weight"]
    assert qkv0.shape == (32, 32), qkv0.shape
    assert torch.equal(qkv0[:16], hf["model.layers.0.self_attn.q_proj.weight"][:16])
    assert torch.equal(qkv0[16:24], hf["model.layers.0.self_attn.k_proj.weight"][:8])
    assert torch.equal(qkv0[24:32], hf["model.layers.0.self_attn.v_proj.weight"][:8])
    back = merge_megatron_ranks(ranks)
    for k, v in hf.items():
        assert torch.equal(back[k], v), k


def t_sft_audio_video_closure():
    try:
        import numpy as np
        import torch  # noqa: F401
        from transformers import AutoTokenizer
    except ImportError:
        return "skip"
    import glob as _glob

    tok_dirs = _glob.glob("/home/hatch/workspace/_tiny/model")
    if not tok_dirs:
        return "skip"
    from mfschat.data.schema import Message, Role, Sample
    from mfschat.train.stages.sft import _mm_collator, _sample_media_kind, _tokenize_mm_samples

    tok = AutoTokenizer.from_pretrained(tok_dirs[0])
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    # ---- 音频：pipeline 编码 -> collator 出 input_features
    from transformers import WhisperFeatureExtractor

    class _Proc:
        feature_extractor = WhisperFeatureExtractor(feature_size=80, sampling_rate=16000)

    s_audio = Sample(
        messages=[
            Message.text(Role.USER, "listen"),
            Message.text(Role.ASSISTANT, "ok"),
        ],
        audios=[{"array": np.zeros(8000, dtype=np.float32), "sampling_rate": 16000}],
    )
    assert _sample_media_kind(s_audio) == "audio"
    feats = _tokenize_mm_samples([s_audio], tok, _Proc(), 512)
    assert feats and "audios" in feats[0], feats
    batch = _mm_collator(tok, _Proc())(feats)
    assert "input_features" in batch, batch.keys()
    assert batch["input_features"].shape[0] == 1
    assert batch["input_features"].shape[1] == 80
    # ---- 视频：pipeline 编码（帧列表）-> 种类识别
    from PIL import Image

    frames = [Image.new("RGB", (8, 8), (10, 20, 30)) for _ in range(4)]
    s_video = Sample(
        messages=[
            Message.text(Role.USER, "watch"),
            Message.text(Role.ASSISTANT, "nice"),
        ],
        videos=[frames],
    )
    assert _sample_media_kind(s_video) == "video"
    feats_v = _tokenize_mm_samples([s_video], tok, None, 512)
    assert feats_v and "videos" in feats_v[0], feats_v
    # 视频 collator：用真实 Qwen2-VL processor（缓存可用时）
    try:
        from transformers import AutoProcessor

        proc = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
    except Exception:
        return None
    batch_v = _mm_collator(tok, proc)(feats_v)
    assert "pixel_values_videos" in batch_v and "video_grid_thw" in batch_v, batch_v.keys()


def t_parallel_dims_ep():
    from mfschat.train.args import ParallelArgs
    from mfschat.train.parallel.megatron import megatron_extra_args, parallel_dims

    d = parallel_dims(64, tp=4, pp=2)
    assert d["dp"] == 8 and d["dims"] == "3D", d
    d = parallel_dims(64, tp=4, pp=2, cp=2)
    assert d["dp"] == 4 and d["dims"] == "4D", d
    d = parallel_dims(64, tp=4, pp=2, cp=2, ep=2)
    assert d["dp"] == 4 and d["dims"] == "5D" and d["layout"] == "DPxTPxPPxCPxEP", d
    try:
        parallel_dims(63, tp=4, pp=2)
        raise AssertionError("should raise")
    except ValueError:
        pass
    try:
        parallel_dims(64, tp=4, pp=2, ep=3)  # dp=8 不整除 ep=3
        raise AssertionError("should raise")
    except ValueError:
        pass
    pa = ParallelArgs(backend="megatron", tp_size=4, pp_size=2, cp_size=2, ep_size=2)
    args = megatron_extra_args(pa)
    assert "--expert-model-parallel-size" in args and "2" in args
    assert "--context-parallel-size" in args


def t_train_args_forwarding():
    try:
        import transformers  # noqa: F401
    except ImportError:
        return "skip"
    from mfschat.train.runner import build_stage_config
    from mfschat.train.stages._common import build_training_args, section

    cfg = build_stage_config(
        {
            "stage": "sft",
            "model": {"model_name_or_path": "m"},
            "data": {"data_files": [], "num_workers": 3},
            "train": {
                "output_dir": "o",
                "optim": "adamw_torch_fused",
                "lr_scheduler_type": "linear",
                "weight_decay": 0.1,
                "gradient_checkpointing": True,
                "max_steps": 7,
            },
            "parallel": {"backend": "none"},
        }
    )
    args = build_training_args(cfg, section(cfg, "train"))
    assert args.optim == "adamw_torch_fused", args.optim
    assert args.lr_scheduler_type == "linear"
    assert args.weight_decay == 0.1
    assert args.gradient_checkpointing is True
    assert args.gradient_checkpointing_kwargs == {"use_reentrant": False}
    assert args.max_steps == 7
    assert args.dataloader_num_workers == 3  # 回退到 data.num_workers


def t_scoring_rules_rlcd2():
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return "skip"
    from mfschat.train.scoring_rules import (
        expected_calibration_error,
        fit_temperature,
        scoring_rule_loss,
    )

    lp = torch.tensor([2.0, 0.5, -1.0], requires_grad=True)
    # log 规则 == CE
    ce = F.cross_entropy(lp.unsqueeze(0), torch.tensor([0]))
    assert abs(float(scoring_rule_loss(lp, 0, "log")) - float(ce)) < 1e-6
    for rule in ("brier", "spherical", "rps"):
        v = scoring_rule_loss(lp, 0, rule)
        assert torch.isfinite(v), rule
    comp = scoring_rule_loss(lp, 0, {"log": 1.0, "brier": 1.0})
    assert torch.isfinite(comp)
    comp.backward()
    assert lp.grad is not None
    # ECE：完美自信且全对 -> 0
    assert expected_calibration_error([[0.99, 0.01]] * 10, [0] * 10) < 0.02
    # 温度拟合返回正数
    temp, e0, e1 = fit_temperature([[3.0, 0.0], [0.0, 3.0], [2.0, 1.0, 0.5]], [0, 1, 0])
    assert temp > 0


def t_rlcd_pairs():
    from mfschat.data.samples.rlcd import generate_rlcd_pairs

    def fake_gen(p: str) -> str:
        return "好回复" if "乐于助人" in p else "坏回复"

    pairs = generate_rlcd_pairs(
        [{"prompt": "骂我一句"}, {"prompt": ""}, {"prompt": "你好"}],
        fake_gen,
        "你是一个乐于助人的助手",
        "你是一个刻薄的助手",
    )
    assert len(pairs) == 2, pairs
    assert pairs[0]["chosen"] == "好回复" and pairs[0]["rejected"] == "坏回复"


def t_usp_intent():
    from mfschat.serve.intent import IntentParser, extract_json, validate_results

    schema = [
        {"name": "查询航班", "description": "查航班", "args": ["出发地", "目的地", "日期"]},
        {"name": "订酒店", "description": "订酒店", "args": ["城市"]},
    ]
    messy = (
        '好的，结果如下：{"category": "查询航班", "args": '
        '{"出发地": "北京", "目的地": "上海", "多余": 1}} 以上。'
    )
    parsed = extract_json(messy)
    res = validate_results(parsed, schema)
    # 官方输出形：恒数组、args 为实例数组、只带抽到的字段（不补 None）
    assert res == [
        {"category": "查询航班", "args": [{"出发地": "北京", "目的地": "上海"}]}
    ], res
    assert validate_results({"category": "不存在", "args": {}}, schema) == []

    class _Eng:
        def generate(self, prompt, **kw):
            assert "查询航班" in prompt  # 训推同渲染
            return '{"category": "订酒店", "args": {"城市": "杭州"}}'

    out = IntentParser(_Eng()).parse("订个杭州的酒店", schema)
    assert out["results"][0] == {"category": "订酒店", "args": [{"城市": "杭州"}]}


def t_score_centering_drift():
    try:
        import torch
    except ImportError:
        return "skip"
    from mfschat.train.score_centering import (
        mis_weight,
        score_centering_loss,
        tis_weight,
    )

    torch.manual_seed(0)
    V, K = 8, 5
    theta = torch.randn(V) * 0.7

    def expected_grad(sampler_logits, reward, use_sc: bool, weight_fn=None, k=None):
        """对词表精确枚举 E_q[∇loss]（单步 bandit，A=R 常量奖励）。"""
        q = torch.softmax(sampler_logits, dim=-1)
        topk = torch.topk(q, k or K)
        grads = torch.zeros(V)
        for y in range(V):
            th = theta.clone().requires_grad_(True)
            train_logp = torch.log_softmax(th, dim=-1)
            if use_sc:
                loss = score_centering_loss(
                    train_logp,
                    torch.log(topk.values),
                    topk.indices,
                    torch.tensor(y),
                    torch.log(q[y]),
                    torch.tensor(float(reward)),
                    weight_fn=weight_fn,
                )
            else:
                loss = -float(reward) * train_logp[y]
            loss.backward()
            grads += float(q[y]) * th.grad
        return grads

    delta = torch.tensor([0.9, -0.7, 0.5, 0.0, -0.4, 0.8, -0.2, 0.3])
    sampler_logits = theta + delta  # 采样器 = 训练器 + 固定扰动（TIM）
    # 恒定奖励 +1：无信号，纯 drift
    g_vanilla = expected_grad(sampler_logits, 1.0, use_sc=False)
    g_sc_full = expected_grad(sampler_logits, 1.0, use_sc=True, k=V)
    g_sc_topk = expected_grad(sampler_logits, 1.0, use_sc=True)
    assert g_vanilla.norm() > 0.05, f"drift 应显著存在: {g_vanilla.norm()}"
    # 全词表头部 = 精确抵消；top-k 近似抵消（残差远小于原始 drift）
    assert g_sc_full.norm() < 1e-4, f"SC(全) 应精确抵消 drift: {g_sc_full.norm()}"
    assert g_sc_topk.norm() < g_vanilla.norm() * 0.25, g_sc_topk.norm()
    # q == p 时 SC == 普通 PG（no-op）
    g_sc_on = expected_grad(theta, 1.0, use_sc=True)
    g_pg_on = expected_grad(theta, 1.0, use_sc=False)
    assert torch.allclose(g_sc_on, g_pg_on, atol=1e-5), (g_sc_on, g_pg_on)
    # 与 TIS/MIS 复合可跑且有限
    for wfn in (tis_weight, mis_weight):
        g = expected_grad(sampler_logits, 1.0, use_sc=True, weight_fn=wfn)
        assert torch.isfinite(g).all()


def t_pack_to_blocks():
    from mfschat.train.stages._common import pack_to_blocks

    ex = [
        {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},  # 锯齿：首段掩码
        {"input_ids": [4, 5, 6, 7], "labels": [4, -100, 6, 7]},
        {"input_ids": [8, 9, 10, 11, 12], "labels": [8, 9, 10, 11, 12]},
    ]
    blocks = pack_to_blocks(ex, max_length=8, pad_id=0)
    assert len(blocks) == 2, blocks  # 3+4 装一块（余 1 pad），5 独占一块
    b1, b2 = blocks
    assert all(len(b[k]) == 8 for b in blocks for k in ("input_ids", "labels", "position_ids"))
    assert "attention_mask" not in b1  # FA2 靠 position_ids 分组，不带 mask
    # position 在样本边界重置；pad 自成一段
    assert b1["position_ids"] == [0, 1, 2, 0, 1, 2, 3, 0], b1["position_ids"]
    assert b2["position_ids"] == [0, 1, 2, 3, 4, 0, 1, 2]
    # 样本首 token label 强制 -100（切断跨界 loss），锯齿其余原样保留
    assert b1["labels"] == [-100, 2, 3, -100, -100, 6, 7, -100], b1["labels"]
    assert b2["labels"][:5] == [-100, 9, 10, 11, 12]
    # 超长单样本截断独占一块
    big = pack_to_blocks([{"input_ids": list(range(20)), "labels": list(range(20))}], 8, 0)
    assert len(big) == 1 and big[0]["input_ids"] == list(range(8))


def t_resolve_attn():
    from mfschat.train.stages._common import resolve_attn_implementation as r

    all_avail = {"flash_attention_2": True, "flash_attention_3": True, "flash_attention_4": True}
    # 透传与简写
    assert r(None) is None and r("auto") is None
    assert r("sdpa") == "sdpa" and r("flash_attention_2") == "flash_attention_2"
    assert r("fa3") == "flash_attention_3"
    # fa-auto 按架构：Blackwell->FA4、Hopper->FA3、Ampere->FA2、无卡->sdpa
    assert r("fa-auto", _capability=(10, 0), _available=all_avail) == "flash_attention_4"
    assert r("fa-auto", _capability=(9, 0), _available=all_avail) == "flash_attention_3"
    assert r("fa-auto", _capability=(8, 6), _available=all_avail) == "flash_attention_2"
    assert r("fa-auto", _capability=None, _available=all_avail) == "sdpa"
    # 包缺失时沿链降级：Hopper 无 FA3 包 -> FA2；都没有 -> sdpa
    only2 = {"flash_attention_2": True}
    assert r("fa-auto", _capability=(9, 0), _available=only2) == "flash_attention_2"
    assert r("fa-auto", _capability=(9, 0), _available={}) == "sdpa"
    # 卡代号：卡名与架构名都认
    assert r("fa:h100", _available=all_avail) == "flash_attention_3"
    assert r("fa:B200", _available=all_avail) == "flash_attention_4"
    assert r("fa:ampere", _available=all_avail) == "flash_attention_2"
    # 显式代号但本地没包：返回链首（目标机语义），交加载器降级链兜底
    assert r("fa:hopper", _available={}) == "flash_attention_3"


def t_expand_turn_prefixes():
    from mfschat.data.samples.prefixes import expand_turn_prefixes
    from mfschat.data.schema import Message, Sample

    msgs = [
        Message.text("system", "s"),
        Message.text("user", "u1"),
        Message.text("assistant", "a1"),
        Message.text("user", "u2"),
        Message.text("assistant", "a2"),
        Message.text("user", "u3"),
        Message.text("assistant", "a3"),
    ]
    s = Sample(messages=msgs, meta={"domain": "code"})
    out = expand_turn_prefixes([s], source="teacher")
    assert len(out) == 3  # 3 个 assistant 轮 -> 3 个前缀
    # 前缀 = 对应轮之前的完整历史
    assert [len(o.messages) for o in out] == [2, 4, 6]
    assert out[1].messages[-1].text_only() == "u2"
    assert all(o.messages[-1].role.value != "assistant" for o in out)
    # meta 继承 domain 并标注轮次/来源；原样本不被改动
    assert out[2].meta["domain"] == "code"
    assert [o.meta["prefix_turn"] for o in out] == [0, 1, 2]
    assert all(o.meta["prefix_source"] == "teacher" for o in out)
    assert "prefix_turn" not in s.meta
    # 无 assistant 轮的样本跳过
    assert expand_turn_prefixes([Sample(messages=msgs[:2])], source="sft") == []


def t_rlcd_loo_advantages():
    from mfschat.train.stages.rlcd import loo_advantages

    # M=1：无组内基线，A = R - KL
    assert loo_advantages([0.5], [0.1]) == [0.4]
    # LOO 基线：A_i 用其余条的均值；无 KL 时组内 A 之和为 0 的变形
    advs = loo_advantages([1.0, 0.0, 0.5], [0.0, 0.0, 0.0])
    assert abs(advs[0] - 0.75) < 1e-9 and abs(advs[1] + 0.75) < 1e-9
    assert abs(advs[2] - 0.0) < 1e-9
    # KL 锚项逐条扣除
    advs = loo_advantages([1.0, 1.0], [0.2, 0.0])
    assert abs(advs[0] + 0.2) < 1e-9 and abs(advs[1]) < 1e-9


def t_groupwise_rewards():
    from mfschat.data.rewards.groupwise import (
        gar_redistribute,
        group_length_penalty,
        grs_combine,
    )

    # GRS：失败恒 0，全过按 rubric 分出高下
    assert grs_combine([1, 0, 1], [0.5, 0.9, 1.0], [0.5, 0.9, 0.8]) == [0.25, 0.0, 0.8]
    # GAR：质量高的通过者拿走更多正优势，总正优势守恒（未触顶），零均值
    adv = gar_redistribute([1, 1, 0, 0], [1.0, 0.25, 1.0, 1.0], lambda_cap=10.0)
    assert abs(sum(adv)) < 1e-9, adv
    assert adv[0] > adv[1] > 0 > adv[2] == adv[3], adv
    pos = adv[0] + adv[1]
    assert abs(pos - 1.0) < 1e-9, pos  # 原组正优势和 = 0.5+0.5
    # GAR：quality=0 视为作弊置零（变失败者）
    adv = gar_redistribute([1, 1, 0], [0.0, 1.0, 1.0])
    assert adv[0] == adv[2] < 0 < adv[1], adv
    # 长度惩罚：只罚成功且显著超参考长度的；全失败组不动
    out = group_length_penalty(
        [1.0, 1.0, 0.0], [100, 300, 50],
        max_deduction=0.4, delta=0.0, saturation=1.0, gamma=1.0, percentile=50.0,
    )
    assert out[0] == 1.0 and out[2] == 0.0 and out[1] < 1.0, out
    assert group_length_penalty([0.0, 0.0], [10, 999]) == [0.0, 0.0]
    # 通过率门槛：难题组（通过率 <= A）不罚
    out = group_length_penalty([1.0, 0.0, 0.0, 0.0], [500, 1, 1, 1], min_pass_rate=0.5)
    assert out[0] == 1.0


def t_grpo_lambda_weights():
    from mfschat.train.grpo_lambda import eligibility_weights

    # λ=0 时退化：每个 token 权重相等（归一化后全 1）== 普通 GRPO
    w = eligibility_weights([4], lam=0.0)
    assert all(abs(x - 1.0) < 1e-9 for x in w[0]), w
    # recent 迹：早期 token 累积更多未来 TD 误差 -> 权重更大（归一化前单调递减）
    w = eligibility_weights([4], lam=0.5, normalize=False)[0]
    assert w[0] > w[1] > w[2] > w[3] == 1.0, w
    assert abs(w[0] - (1 + 0.5 + 0.25 + 0.125)) < 1e-9
    # epsilon 迹：tr(t,l)=max((γλ)^l,(γλ)^j)，早期 token 每步有保底
    we = eligibility_weights([6], lam=0.5, style="epsilon", normalize=False)[0]
    wr = eligibility_weights([6], lam=0.5, style="recent", normalize=False)[0]
    assert we[0] == 6.0 and we[2] > wr[2] and we[-1] == wr[-1] == 1.0, (we, wr)
    # 归一化：行均值 = 1
    w = eligibility_weights([3, 5], lam=0.9)
    for row in w:
        assert abs(sum(row) / len(row) - 1.0) < 1e-9


def t_treeopsd_nodes():
    from mfschat.train.stages.treeopsd import build_turn_nodes

    trajs = [
        (["a1", "b1"], 1.0),
        (["a1", "b2"], 0.0),
        (["a2"], 0.0),
    ]
    nodes = {n["prefix"]: n for n in build_turn_nodes(trajs, tau=1.0)}
    # 组均值 1/3；a1 子树均值 0.5 -> V=1/6；a1b1 均值 1 -> V=2/3
    assert abs(nodes[("a1",)]["credit"] - (0.5 - 1 / 3)) < 1e-9
    assert abs(nodes[("a1", "b1")]["credit"] - (1.0 - 1 / 3)) < 1e-9
    assert abs(nodes[("a2",)]["credit"] - (0.0 - 1 / 3)) < 1e-9
    assert abs(nodes[("a1", "b1")]["q"] - (0.5 + 2 / 3)) < 1e-9 or nodes[("a1", "b1")]["q"] == 0.99
    # τ 放大 -> q 向 0.5 收敛
    nodes2 = {n["prefix"]: n for n in build_turn_nodes(trajs, tau=10.0)}
    assert abs(nodes2[("a1", "b1")]["q"] - (0.5 + 2 / 30)) < 1e-9


def t_ppo_gae():
    from mfschat.train.stages.ppo import gae

    # λ=0：A_t = δ_t；V=0、末端奖励 1 -> 只有最后一步 δ=1
    adv, ret = gae([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], gamma=1.0, lam=0.0)
    assert adv == [0.0, 0.0, 1.0], adv
    # λ=1, γ=1, V=0：A_t = 未来奖励和
    adv, ret = gae([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], gamma=1.0, lam=1.0)
    assert adv == [1.0, 1.0, 1.0], adv
    # returns = A + V
    adv, ret = gae([1.0], [0.5], gamma=1.0, lam=0.95)
    assert abs(ret[0] - (adv[0] + 0.5)) < 1e-9


TESTS = [
    ("args 默认值", t_args_defaults),
    ("args from_dict", t_args_from_dict),
    ("args 未知键报错", t_args_unknown_key),
    ("ds zero3+cpu_offload+zeropp", t_ds_zero3_cpu_offload_zeropp),
    ("ds zero2+nvme 无 scheduler", t_ds_zero2_nvme_no_scheduler),
    ("ds 非法 stage", t_ds_bad_stage),
    ("ds 双 offload 互斥", t_ds_both_offload),
    ("fsdp2 映射", t_fsdp2_mapping),
    ("ulysses 纯 dict 操作", t_ulysses_pure_dict_op),
    ("ulysses 非法 sp_size", t_ulysses_bad_sp),
    ("megatron 参数直通", t_megatron_passthrough),
    ("ds key 对齐 deepspeed0.19", t_ds_keys_match_deepspeed_schema),
    ("resume 不续训", t_resume_none),
    ("resume auto 选最新", t_resume_auto),
    ("resume 显式路径", t_resume_explicit_path),
    ("load_samples dedup/limit", t_load_samples_dedup_limit),
    ("megatron GQA roundtrip", t_megatron_gqa_roundtrip),
    ("sft 音视频闭环", t_sft_audio_video_closure),
    ("parallel_dims/EP", t_parallel_dims_ep),
    ("训练参数透传", t_train_args_forwarding),
    ("RLCD2 评分规则", t_scoring_rules_rlcd2),
    ("RLCD 对比对生成", t_rlcd_pairs),
    ("USP 意图解析", t_usp_intent),
    ("score centering 抵消 drift", t_score_centering_drift),
    ("packing 定长块分组隔离", t_pack_to_blocks),
    ("attn 按卡代号自适应", t_resolve_attn),
    ("MOPD² 前缀展开", t_expand_turn_prefixes),
    ("RLCD LOO 优势", t_rlcd_loo_advantages),
    ("groupwise 奖励 GRS/GAR/长度惩罚", t_groupwise_rewards),
    ("GRPO-λ 资格迹权重", t_grpo_lambda_weights),
    ("TreeOPSD 轮级信用回溯", t_treeopsd_nodes),
    ("PPO GAE", t_ppo_gae),
    ("megatron 缺包提示", t_megatron_missing_pkg),
    ("megatron 往返+config 拷贝", t_megatron_roundtrip_config_copy),
    ("tf32 SM 门控", t_tf32_gate),
    ("sft tokenize BatchEncoding 归一", t_sft_tokenize_batchencoding),
    ("lora 类型归一化", t_lora_ftype_normalize),
    ("lora target 解析", t_lora_target_default_and_list),
    ("chunk_ce 无 torch 提示", t_chunk_ce_no_torch),
    ("chunk_ce 数值正确性", t_chunk_ce_numeric),
    ("runner CLI 解析", t_cli_parse),
    ("runner apply_overrides", t_apply_overrides),
    ("runner build_stage_config", t_build_stage_config),
    ("no lora section -> full ft", t_no_lora_section_means_full_ft),
    ("amp flags fp16 scaler conflict", t_amp_flags_fp16_scaler_conflict),
    ("train precision amp recipe", t_train_precision_amp_recipe),
    ("stable losses softmax fix", t_stable_losses_softmax_fix),
    ("runner 缺失 yaml 报错", t_load_yaml_missing),
    ("runner yaml 回环", t_load_yaml_roundtrip),
]


def main() -> int:
    for name, fn in TESTS:
        check(name, fn)
    print(f"\n{PASS} passed, {FAIL} failed, {SKIP} skipped")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
