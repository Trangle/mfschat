"""精度配方接线回归测试：加载 dtype × AMP 标志必须成对（全 CPU，mock）。

背景（2026-10-30 Colab v9 真机实测）：全参 + float16 + 纯 Trainer 时，
build_training_args 已按 train_precision 配方打开 AMP fp16，但除 sft/pt
外所有 stage 的 load_causal_lm 都没把 cfg 传进加载层，权重仍按 yaml
原始 dtype 以 fp16 加载——fp16 权重 + AMP fp16 + GradScaler 在第一个
optimizer step 齐爆 "Attempting to unscale FP16 gradients"（dpo/orpo/
simpo/kto/rm/cpo/critic/rloo/mopd/rsft/decision/grpo 三变体共 12 项）；
自有训练循环的 stage（ppo/rlcd/rlcd2）则以纯 fp16 权重裸奔出 dtype
冲突 / NaN 发散。

不变量：任何 stage 在「全参 + dtype=float16 + 非 DS/FSDP2 后端」时，
要么（加载 fp32 主权重 + args fp16=True），要么（加载 fp16 权重 +
args fp16=False），绝不出现 fp16 权重 + AMP fp16 的组合。

本文件三层断言：
1. 配方矩阵：train_precision 的加载 dtype 与 build_training_args 捕获
   到的 fp16/bf16 kwargs 逐场景成对（Fake TrainingArguments 捕获，
   patch 掉签名过滤与 CUDA 探测，只观测标志计算本身）；
2. 加载器行为：load_causal_lm / rm / critic 的自有序列分类加载 /
   resolve_load_torch_dtype 在传 cfg 后都按配方提升，旧调用不变；
3. 接线静态检查（AST）：每个 stage 的模型加载调用都把 cfg/train_cfg
   传进中央加载路径——这类 bug 的本质是「接线漏传」，行为测试覆盖不
   到未走到的 stage，静态检查逐文件兜底。

v9b 追加（2026-10-31 Colab 实测）：fp32 提升对冻结拷贝（anchor/
ref/teacher）也生效后，自有循环 stage 的多份 fp32 拷贝叠加梯度与
Adam 状态顶爆 Colab 免费档 12.7GB 主机 RAM，ppo/rlcd/rlcd2 被 OOM
killer 杀（rc=137）。冻结拷贝改为 frozen=True 加载（跳过提升、按
yaml dtype）；deepcopy 来的冻结拷贝（ppo/async_grpo 的 ref）经
match_frozen_dtype 回铸。本文件相应断言：frozen 加载不提升、训练
加载仍提升、回铸 helper 行为、冻结加载点 AST 接线。
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

STAGES_DIR = Path(__file__).resolve().parent.parent / "src" / "mfschat" / "train" / "stages"

# 走 load_causal_lm / load_vlm 的 stage（embed/embed_mm 走编码塔构建器，
# 单独断言；rm/critic 走序列分类加载，单独断言）
CAUSAL_STAGES = [
    "sft",
    "pt",
    "dpo",
    "orpo",
    "simpo",
    "kto",
    "cpo",
    "decision",
    "rsft",
    "grpo",
    "rloo",
    "opd",
    "mopd",
    "ppo",
    "rlcd",
    "rlcd2",
    "treeopsd",
    "async_grpo",
]


def _stage_cfg(dtype="float16", backend="none", lora=None, stage="sft"):
    from mfschat.train.runner import build_stage_config

    raw = {
        "stage": stage,
        "model": {"model_name_or_path": "fake-model", "dtype": dtype},
        "data": {"data_files": ["a.jsonl"]},
        "train": {},
        "parallel": {"backend": backend},
    }
    if lora is not None:
        raw["lora"] = lora
    return build_stage_config(raw)


@pytest.fixture()
def gpu_env(monkeypatch):
    """模拟 Ampere+ GPU 机：CUDA 可用且 bf16 受支持（本机无卡）。"""
    import torch

    from mfschat.train.stages import _common

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_common, "_bf16_supported", lambda *a, **k: True)
    return _common


@pytest.fixture()
def captured_args(gpu_env, monkeypatch):
    """捕获 build_training_args 交给 TrainingArguments 的 kwargs。

    真 TrainingArguments 在无卡环境构造会触 CUDA 设备调用且 5.x 已删
    若干旧字段，故按 transformers.training_args 处的类对象替换为记录
    型假类，并放行 _common.filtered_kwargs 的签名过滤（标志计算才是
    被测对象）。
    """
    import transformers
    import transformers.training_args as ta_mod

    from mfschat.train.stages import _common

    captured: dict = {}

    class _FakeTrainingArguments:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    # transformers 5.x 懒模块会把真类回填进包 __dict__ 缓存，只 patch
    # 子模块属性在跨测试污染后失效；包属性与子模块属性双点 patch 才稳
    monkeypatch.setattr(ta_mod, "TrainingArguments", _FakeTrainingArguments)
    monkeypatch.setattr(transformers, "TrainingArguments", _FakeTrainingArguments)
    monkeypatch.setattr(_common, "filtered_kwargs", lambda cls, kw: dict(kw))
    return captured


@pytest.mark.parametrize(
    ("dtype", "backend", "lora", "want_load", "want_fp16", "want_bf16"),
    [
        # 全参 fp16 纯 Trainer：提升 fp32 主权重 + AMP fp16（配方本体）
        ("float16", "none", None, "float32", True, False),
        # LoRA：adapter 梯度 fp32，权重 fp16 + AMP 关
        ("float16", "none", {"finetuning_type": "lora"}, "float16", False, False),
        # DeepSpeed 自管精度：权重 fp16、args fp16 由 DS 配置接管
        ("float16", "deepspeed", None, "float16", True, False),
        # bf16：无 scaler 冲突，AMP bf16 正常开
        ("bfloat16", "none", None, "bfloat16", False, True),
        # fp32：无 AMP
        ("float32", "none", None, "float32", False, False),
    ],
)
def test_precision_matrix_args_pairing(
    captured_args, gpu_env, dtype, backend, lora, want_load, want_fp16, want_bf16
):
    from mfschat.train.stages._common import build_training_args, train_precision

    cfg = _stage_cfg(dtype=dtype, backend=backend, lora=lora)
    load_dtype, _ = train_precision(cfg, {})
    assert load_dtype == want_load

    build_training_args(cfg, {})
    assert captured_args["fp16"] is want_fp16
    assert captured_args["bf16"] is want_bf16
    # 不变量本体：AMP fp16 开着时，纯 Trainer 路径的加载 dtype 必须是
    # fp32（DS 路径由 deepspeed kwargs 的存在豁免——精度归 DS 管）
    if captured_args["fp16"] and backend == "none":
        assert load_dtype == "float32"


def test_base_args_dict_carries_amp_flags():
    """TRL 系 stage 的 Config 从 base_args_dict 派生，fp16/bf16 不断链。"""
    from mfschat.train.stages._common import base_args_dict

    base = SimpleNamespace(
        output_dir="/tmp/o",
        learning_rate=1e-5,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        warmup_ratio=0.0,
        lr_scheduler_type="cosine",
        weight_decay=0.0,
        max_grad_norm=1.0,
        logging_steps=10,
        save_steps=500,
        save_total_limit=3,
        seed=42,
        report_to=[],
        bf16=False,
        fp16=True,
        gradient_checkpointing=False,
        gradient_checkpointing_kwargs=None,
        tf32=False,
        max_steps=-1,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        dataloader_persistent_workers=False,
        deepspeed=None,
        optim="adamw_torch",
    )
    d = base_args_dict(base)
    assert d["fp16"] is True and d["bf16"] is False


@pytest.fixture()
def recorded_loads(monkeypatch):
    """记录各 Auto 类 from_pretrained 的 kwargs（手法同 test_vlm_precision）。

    _resolve_dtype 在 CPU 上会把半精度降级、掩盖配方差异，置换为恒等
    映射直接观测加载层选定的 dtype；rm 模块自带一份 _resolve_dtype
    引用，需在其命名空间内同步置换。
    """
    transformers = pytest.importorskip("transformers")
    from mfschat.train.stages import _common
    from mfschat.train.stages import rm as rm_mod

    calls: list[dict] = []

    def _fake_from_pretrained(cls, model_id, **kwargs):
        calls.append({"model_id": model_id, **kwargs})
        return SimpleNamespace(config=SimpleNamespace(pad_token_id=0))

    for name in ("AutoModelForCausalLM", "AutoModelForSequenceClassification"):
        cls = getattr(transformers, name, None)
        if cls is not None:
            monkeypatch.setattr(cls, "from_pretrained", classmethod(_fake_from_pretrained))
    monkeypatch.setattr(_common, "_resolve_dtype", lambda s: s)
    monkeypatch.setattr(rm_mod, "_resolve_dtype", lambda s: s)
    return calls


def test_causal_lm_load_promotes_with_cfg(recorded_loads):
    from mfschat.train.stages._common import load_causal_lm

    load_causal_lm("fake", {"dtype": "float16"}, None, cfg=_stage_cfg(), train_cfg={})
    assert recorded_loads[-1]["torch_dtype"] == "float32"

    recorded_loads.clear()
    load_causal_lm("fake", {"dtype": "float16"})  # 旧调用：行为不变
    assert recorded_loads[-1]["torch_dtype"] == "float16"


def test_rm_loader_promotes_with_cfg(recorded_loads):
    from mfschat.train.stages.rm import _load_reward_model

    _load_reward_model("fake", {"dtype": "float16"}, None, cfg=_stage_cfg(), train_cfg={})
    assert recorded_loads[-1]["dtype"] == "float32"

    recorded_loads.clear()
    _load_reward_model("fake", {"dtype": "float16"}, None)
    assert recorded_loads[-1]["dtype"] == "float16"


def test_critic_loader_promotes_with_cfg(recorded_loads):
    import torch

    from mfschat.train.stages.critic import _load_value_model

    _load_value_model("fake", {"dtype": "float16"}, None, cfg=_stage_cfg(), train_cfg={})
    assert recorded_loads[-1]["dtype"] is torch.float32

    recorded_loads.clear()
    _load_value_model("fake", {"dtype": "float16"}, None)
    assert recorded_loads[-1]["dtype"] is torch.float16


def test_resolve_load_torch_dtype_follows_recipe(recorded_loads):
    from mfschat.train.stages._common import resolve_load_torch_dtype

    assert resolve_load_torch_dtype(_stage_cfg(), {}) == "float32"
    lora_cfg = _stage_cfg(lora={"finetuning_type": "lora"})
    assert resolve_load_torch_dtype(lora_cfg, {}) == "float16"


# ---------------------------------------------------------------- v9b：冻结拷贝
def test_causal_lm_frozen_skips_promotion(recorded_loads):
    """frozen=True：同样的全参 fp16 配方场景下，冻结拷贝不提升 fp32。"""
    from mfschat.train.stages._common import load_causal_lm

    load_causal_lm("fake", {"dtype": "float16"}, None, cfg=_stage_cfg(), train_cfg={}, frozen=True)
    assert recorded_loads[-1]["torch_dtype"] == "float16"

    # 对照：同一调用去掉 frozen 仍提升（训练拷贝口径未被 frozen 污染）
    recorded_loads.clear()
    load_causal_lm("fake", {"dtype": "float16"}, None, cfg=_stage_cfg(), train_cfg={})
    assert recorded_loads[-1]["torch_dtype"] == "float32"


def test_resolve_load_torch_dtype_frozen(recorded_loads):
    from mfschat.train.stages._common import resolve_load_torch_dtype

    cfg = _stage_cfg()
    assert resolve_load_torch_dtype(cfg, {}, frozen=True) == "float16"
    assert resolve_load_torch_dtype(cfg, {}) == "float32"


def test_match_frozen_dtype_casts_copy(monkeypatch):
    """deepcopy 来的 fp32 冻结拷贝被回铸到 yaml dtype；已一致时不动。"""
    import torch

    from mfschat.train.stages import _common

    mapping = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }
    monkeypatch.setattr(_common, "_resolve_dtype", lambda s: mapping[s])

    model = torch.nn.Linear(4, 4)  # 默认 fp32（模拟已提升训练模型的拷贝）
    out = _common.match_frozen_dtype(model, _stage_cfg(), {})
    assert next(out.parameters()).dtype is torch.float16

    out2 = _common.match_frozen_dtype(out, _stage_cfg(), {})
    assert out2 is out  # dtype 已一致：原样返回，不重复 cast
    assert next(out2.parameters()).dtype is torch.float16


# ---------------------------------------------------------------- 接线静态检查
def _calls(tree: ast.AST, func_name: str) -> list[ast.Call]:
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == func_name:
                out.append(node)
    return out


def _kw_names(call: ast.Call) -> set[str]:
    return {kw.arg for kw in call.keywords if kw.arg}


def _parse(stage: str) -> ast.Module:
    return ast.parse((STAGES_DIR / f"{stage}.py").read_text(encoding="utf-8"))


@pytest.mark.parametrize("stage", CAUSAL_STAGES)
def test_stage_loaders_receive_cfg(stage):
    """每个 stage 的 load_causal_lm/load_vlm 调用都必须带 cfg/train_cfg。"""
    tree = _parse(stage)
    calls = _calls(tree, "load_causal_lm") + _calls(tree, "load_vlm")
    assert calls, f"{stage}: 未找到模型加载调用"
    for call in calls:
        kws = _kw_names(call)
        assert "cfg" in kws and "train_cfg" in kws, (
            f"{stage}.py 第 {call.lineno} 行的加载调用未传 cfg/train_cfg，"
            "精度配方在加载侧失效（v9 unscale bug 的接线形态）"
        )


@pytest.mark.parametrize(
    ("stage", "loader"), [("rm", "_load_reward_model"), ("critic", "_load_value_model")]
)
def test_seqcls_stages_promote(stage, loader):
    """rm/critic：run 侧传 cfg，私有加载器内走 promoted_model_cfg。"""
    tree = _parse(stage)
    sites = _calls(tree, loader)
    assert sites, f"{stage}: 未找到 {loader} 调用点"
    for call in sites:
        kws = _kw_names(call)
        assert "cfg" in kws and "train_cfg" in kws, (
            f"{stage}.py 第 {call.lineno} 行 {loader} 调用未传 cfg/train_cfg"
        )
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == loader)
    assert _calls(fn, "promoted_model_cfg"), f"{stage}.{loader} 未走统一提升口径"


@pytest.mark.parametrize(
    ("stage", "builder"), [("embed", "build_biencoder"), ("embed_mm", "build_dual_tower")]
)
def test_embed_towers_use_recipe_dtype(stage, builder):
    """embed/embed_mm：编码塔 dtype 必须由 resolve_load_torch_dtype 给出。"""
    tree = _parse(stage)
    calls = _calls(tree, builder)
    assert calls, f"{stage}: 未找到 {builder} 调用"
    for call in calls:
        dtype_kw = next((kw for kw in call.keywords if kw.arg == "dtype"), None)
        assert dtype_kw is not None, f"{stage}: {builder} 未传 dtype"
        assert (
            isinstance(dtype_kw.value, ast.Call)
            and isinstance(dtype_kw.value.func, ast.Name)
            and dtype_kw.value.func.id == "resolve_load_torch_dtype"
        ), f"{stage}: {builder} 的 dtype 不是来自 resolve_load_torch_dtype"


def test_opd_teacher_loaded_via_central_loader():
    """opd 的老师必须在 stage 侧经 load_causal_lm 加载（不再以路径字符串
    交 TRL 自行加载——其原生 bf16 在 T4 上先撞 bf16 GEMM 不支持）。"""
    tree = _parse("opd")
    teacher_loads = [
        c
        for c in _calls(tree, "load_causal_lm")
        if c.args and isinstance(c.args[0], ast.Name) and c.args[0].id == "teacher_path"
    ]
    assert teacher_loads, "opd: 未找到以 teacher_path 调 load_causal_lm 的加载"
    trainer_calls = _calls(tree, "DistillationTrainer")
    assert trainer_calls
    for call in trainer_calls:
        kw = next((k for k in call.keywords if k.arg == "teacher_model"), None)
        assert kw is not None and isinstance(kw.value, ast.Name), (
            "opd: DistillationTrainer 的 teacher_model 应为已加载的模型实例"
        )
        assert kw.value.id != "teacher_path", "opd: teacher_model 仍是路径字符串"


# ------------------------------------------------------- v9b：冻结加载点接线
def _assigned_loads(stage: str) -> list[tuple[str, ast.Call]]:
    """收集 `target = load_causal_lm(...)` 形态的赋值（target 用源码名）。"""
    out = []
    for node in ast.walk(_parse(stage)):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Name) and fn.id == "load_causal_lm":
                tgt = node.targets[0]
                name = tgt.id if isinstance(tgt, ast.Name) else ast.unparse(tgt)
                out.append((name, node.value))
    return out


def _frozen_is_true(call: ast.Call) -> bool:
    kw = next((k for k in call.keywords if k.arg == "frozen"), None)
    return kw is not None and isinstance(kw.value, ast.Constant) and kw.value.value is True


@pytest.mark.parametrize(
    ("stage", "target"),
    [
        ("rlcd", "anchor"),  # KL 锚（stage 2）
        ("rlcd2", "ref"),  # 冻结参考模型
        ("opd", "teacher"),  # 蒸馏老师
        ("cpo", "ref_model"),  # CPO 参考模型
    ],
)
def test_frozen_load_points_use_frozen_flag(stage, target):
    """冻结拷贝的加载点必须传 frozen=True（跳过 fp32 提升，v9b OOM）。"""
    match = [c for name, c in _assigned_loads(stage) if name == target]
    assert match, f"{stage}: 未找到赋值给 {target} 的 load_causal_lm 调用"
    for call in match:
        assert _frozen_is_true(call), (
            f"{stage}.py 第 {call.lineno} 行：{target} 是冻结拷贝，加载未传 frozen=True"
        )


def test_mopd_teachers_use_frozen_flag():
    match = [c for name, c in _assigned_loads("mopd") if "teacher_models" in name]
    assert match, "mopd: 未找到 teacher_models[...] 的 load_causal_lm 赋值"
    for call in match:
        assert _frozen_is_true(call), f"mopd.py 第 {call.lineno} 行：老师加载未传 frozen=True"


@pytest.mark.parametrize("stage", ["ppo", "async_grpo"])
def test_deepcopy_refs_are_downcast(stage):
    """deepcopy 来的冻结 ref 必须经 match_frozen_dtype 回铸（ppo 是 v9b
    rc=137 的实测 stage；async_grpo 的 KL ref 同形态，防同因复发）。"""
    tree = _parse(stage)
    assert _calls(tree, "match_frozen_dtype"), (
        f"{stage}: 未调用 match_frozen_dtype 回铸 deepcopy 的冻结 ref"
    )


def test_ppo_critic_honors_lora_config():
    """ppo 的 policy 与 critic 骨干都须过 maybe_apply_lora（v9b rc=137 修复）：
    LoRA 配置下 critic 只训 adapter + value head，双训练拷贝不再结构性超内存。"""
    import ast

    src = (STAGES_DIR / "ppo.py").read_text(encoding="utf-8")
    targets = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "maybe_apply_lora":
            if node.args and isinstance(node.args[0], ast.Name):
                targets.add(node.args[0].id)
    assert {"policy", "critic_base"} <= targets, f"maybe_apply_lora 目标: {targets}"


# ------------------------------------------ v9d 后：deepcopy 拷贝点全审计
def _deepcopy_assigned_names(tree: ast.Module) -> set[str]:
    """收集 `name = ...deepcopy(...)...` 赋值目标名（含
    copy.deepcopy(policy).eval() 这类链式形态）。"""
    out = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        has_deepcopy = any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "deepcopy"
            for n in ast.walk(node.value)
        )
        if has_deepcopy:
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    out.add(tgt.id)
    return out


def _downcast_names(tree: ast.Module) -> set[str]:
    """收集 match_frozen_dtype(<name>, ...) 第一参数名集合。"""
    out = set()
    for call in _calls(tree, "match_frozen_dtype"):
        if call.args and isinstance(call.args[0], ast.Name):
            out.add(call.args[0].id)
    return out


def test_all_stage_deepcopy_copies_are_downcast():
    """全 stage 审计守卫：凡 deepcopy 出的模型拷贝，必须在同文件内经
    match_frozen_dtype 回铸——冻结拷贝不许带着 fp32 提升过日子
    （v9b rc=137 的同形态潜伏项就藏在这种漏网拷贝里）。以后新加
    deepcopy 点而漏回铸，本测试直接红。"""
    offenders = {}
    for path in sorted(STAGES_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        missing = _deepcopy_assigned_names(tree) - _downcast_names(tree)
        if missing:
            offenders[path.name] = sorted(missing)
    assert not offenders, f"deepcopy 拷贝未回铸：{offenders}"


@pytest.mark.parametrize(
    ("stage", "target"),
    [
        ("treeopsd", "behavior"),  # 行为策略冻结快照（本批收口）
        ("async_grpo", "rollout_model"),  # HF 后端 rollout 副本（本批收口）
        ("async_grpo", "ref"),  # KL 参考（既有）
        ("ppo", "ref"),  # PPO 参考（既有）
    ],
)
def test_deepcopy_points_are_downcast(stage, target):
    """逐个点名断言：deepcopy 目标必须同时出现在回铸名单里。"""
    tree = _parse(stage)
    assert target in _deepcopy_assigned_names(tree), f"{stage}: 未找到 deepcopy 到 {target}"
    assert target in _downcast_names(tree), f"{stage}: {target} 未经 match_frozen_dtype 回铸"


def test_hf_backend_sync_keeps_frozen_dtype(monkeypatch):
    """HFBackend.sync_from 的契约：它以 load_state_dict 把 fp32 policy
    同步进 rollout 副本——副本先回铸 fp16 后，同步仍成立（load_state_
    dict 跨 dtype 拷贝、目标 dtype 不变、数值跟随源 cast 向下）。"""
    import copy

    import torch

    from mfschat.train.stages import _common

    mapping = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }
    monkeypatch.setattr(_common, "_resolve_dtype", lambda s: mapping[s])

    torch.manual_seed(0)
    policy = torch.nn.Linear(4, 4)  # fp32（模拟已提升的训练模型）
    rollout = _common.match_frozen_dtype(copy.deepcopy(policy), _stage_cfg(), {})
    assert next(rollout.parameters()).dtype is torch.float16

    with torch.no_grad():
        policy.weight.add_(1.0)  # 训练侧权重变化后同步
    rollout.load_state_dict(policy.state_dict())  # = HFBackend.sync_from 的动作
    assert next(rollout.parameters()).dtype is torch.float16
    assert torch.allclose(rollout.weight.float(), policy.weight, atol=1e-3)
