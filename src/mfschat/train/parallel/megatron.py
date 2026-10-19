"""Megatron-LM 桥接：参数直通式，不二次包装。

设计原则：4D/5D 并行（TP/PP/DP + 可选 CP 上下文并行/EP 专家并行）
的语义完全由 Megatron-LM 原生参数表达，本模块只做
mfschat ParallelArgs -> Megatron 命令行参数的直通翻译，
不发明自己的并行抽象，避免两层语义打架。

权重转换思路复用 slime（THUDM/slime）的 hf_to_megatron：
slime 用“HF safetensors 按张量名映射 -> Megatron 分布式 ckpt”
的直转方案（无需经过中间格式），本模块的 hf_to_megatron()/
megatron_to_hf() 采用同样的映射表驱动思路，具体映射按模型
家族（llama/qwen/…）在函数内懒加载实现。

megatron-lm 只在训练入口函数内懒导入，裸环境 import 本模块不报错。
权重转换（hf_to_megatron / megatron_to_hf）用 torch + safetensors 直写，
不依赖 megatron-lm 包；Megatron 侧加载待 GPU 实测。
"""

from __future__ import annotations

from ..args import ParallelArgs


def megatron_extra_args(parallel: ParallelArgs) -> list[str]:
    """ParallelArgs -> Megatron-LM 原生参数（直通）。

    例如 tp_size=4, pp_size=2, ulysses_sp_size=2：
      --tensor-model-parallel-size 4 --pipeline-model-parallel-size 2
      --sequence-parallel
    cp_size>1 时追加 --context-parallel-size（Megatron 原生 CP，5D）。
    """
    if parallel.backend != "megatron":
        raise ValueError(
            f"megatron_extra_args 要求 parallel.backend='megatron'，got {parallel.backend!r}"
        )
    args = [
        "--tensor-model-parallel-size",
        str(parallel.tp_size),
        "--pipeline-model-parallel-size",
        str(parallel.pp_size),
    ]
    if parallel.ulysses_sp_size > 1:
        # Megatron 的 sequence-parallel 与 TP 绑定（TP 组内切序列）
        args.append("--sequence-parallel")
    if int(getattr(parallel, "cp_size", 1) or 1) > 1:
        args += ["--context-parallel-size", str(parallel.cp_size)]
    return args


def _require_megatron():
    try:
        import megatron  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "Megatron 训练需要 megatron-lm：pip install 'mfschat[megatron]'；\n"
            "并参考 Megatron-LM 官方 README 准备 NCCL / apex / transformer_engine 环境。"
        ) from e


# ---------------------------------------------------------------- 权重映射表
# HF（llama/qwen2/qwen3 系，结构相同）-> Megatron-LM GPT 风格命名。
# 切分标记：none=每 rank 全量复制；col=按 dim0 切（TP 列并行）；
# row=按 dim1 切（TP 行并行）；qkv=先 fuse 再按 dim0 切；
# gate_up=先 fuse 再按 dim0 切。
_FAMILY_ALIASES = {
    "llama": "llama",
    "qwen2": "llama",
    "qwen3": "llama",
    "qwen2.5": "llama",
}


def _check_family(family: str) -> str:
    fam = _FAMILY_ALIASES.get(family.lower())
    if fam is None:
        raise ValueError(f"不支持的 model_family={family!r}，可用: {sorted(_FAMILY_ALIASES)}")
    return fam


def map_hf_key(hf_key: str, family: str = "llama") -> tuple[str, str]:
    """单个 HF 张量名 -> (Megatron 名, 切分标记）.

    融合类返回特殊的 mg 名："__QKV__/{i}" / "__GATE_UP__/{i}"，
    调用方按层收集后 fuse。
    """
    _check_family(family)
    # 非 layer 张量
    if hf_key == "model.embed_tokens.weight":
        return "transformer.embedding.word_embeddings.weight", "col"
    if hf_key == "model.norm.weight":
        return "transformer.final_layernorm.weight", "none"
    if hf_key == "lm_head.weight":
        return "transformer.output_layer.weight", "col"
    # layer 张量：model.layers.{i}.xxx
    parts = hf_key.split(".")
    if len(parts) >= 5 and parts[0] == "model" and parts[1] == "layers":
        i = parts[2]
        m = f"transformer.layers.{i}"
        rest = ".".join(parts[3:])
        table = {
            "input_layernorm.weight": (f"{m}.input_layernorm.weight", "none"),
            "post_attention_layernorm.weight": (
                f"{m}.post_attention_layernorm.weight",
                "none",
            ),
            "self_attn.q_proj.weight": (f"__QKV__/{i}", "qkv"),
            "self_attn.k_proj.weight": (f"__QKV__/{i}", "qkv"),
            "self_attn.v_proj.weight": (f"__QKV__/{i}", "qkv"),
            "self_attn.o_proj.weight": (f"{m}.attention.dense.weight", "row"),
            "mlp.gate_proj.weight": (f"__GATE_UP__/{i}", "gate_up"),
            "mlp.up_proj.weight": (f"__GATE_UP__/{i}", "gate_up"),
            "mlp.down_proj.weight": (f"{m}.mlp.dense_4h_to_h.weight", "row"),
        }
        if rest in table:
            return table[rest]
    raise KeyError(f"无法映射的 HF 张量名: {hf_key}（family={family}）")


def _shard(tensor, dim: int, tp_size: int, rank: int):
    if tensor.shape[dim] % tp_size != 0:
        raise ValueError(
            f"TP 切分失败：shape {tuple(tensor.shape)} dim{dim} 不能被 tp_size={tp_size} 整除"
        )
    chunks = tensor.chunk(tp_size, dim=dim)
    return chunks[rank].contiguous()


def convert_hf_to_megatron_ranks(hf_state: dict, tp_size: int, family: str = "llama") -> list[dict]:
    """HF state_dict -> 按 TP rank 切分的 Megatron state_dict 列表（纯 torch）.

    融合规则（Megatron GPT 惯例）：
    - q/k/v 按 dim0 concat 为 attention.query_key_value，再按 dim0 切 TP 份；
    - gate/up 按 dim0 concat 为 mlp.dense_h_to_4h，再按 dim0 切 TP 份。
    """
    import torch

    _check_family(family)
    if tp_size < 1:
        raise ValueError(f"tp_size 必须 >= 1，got {tp_size}")
    fused: dict[str, dict[str, object]] = {}
    singles: list[tuple[str, str, object]] = []
    for hk, tensor in hf_state.items():
        mg_key, kind = map_hf_key(hk, family)
        if kind in ("qkv", "gate_up"):
            slot = "qkv" if kind == "qkv" else "gate_up"
            layer = mg_key.split("/")[1]
            fused.setdefault(layer, {}).setdefault(slot, {})[hk] = tensor
        else:
            singles.append((mg_key, kind, tensor))
    ranks: list[dict] = [{} for _ in range(tp_size)]
    for mg_key, kind, tensor in singles:
        for r in range(tp_size):
            if kind == "none":
                ranks[r][mg_key] = tensor.clone()
            elif kind == "col":
                ranks[r][mg_key] = _shard(tensor, 0, tp_size, r)
            elif kind == "row":
                ranks[r][mg_key] = _shard(tensor, 1, tp_size, r)
    for layer, groups in fused.items():
        m = f"transformer.layers.{layer}"
        for slot, parts in groups.items():
            if slot == "qkv":
                q = parts.get(f"model.layers.{layer}.self_attn.q_proj.weight")
                k = parts.get(f"model.layers.{layer}.self_attn.k_proj.weight")
                v = parts.get(f"model.layers.{layer}.self_attn.v_proj.weight")
                if q is None or k is None or v is None:
                    raise KeyError(f"layer {layer} 的 q/k/v 不全，无法 fuse")
                fused_t = torch.cat([q, k, v], dim=0)
                mg_key = f"{m}.attention.query_key_value.weight"
            else:
                gate = parts.get(f"model.layers.{layer}.mlp.gate_proj.weight")
                up = parts.get(f"model.layers.{layer}.mlp.up_proj.weight")
                if gate is None or up is None:
                    raise KeyError(f"layer {layer} 的 gate/up 不全，无法 fuse")
                fused_t = torch.cat([gate, up], dim=0)
                mg_key = f"{m}.mlp.dense_h_to_4h.weight"
            for r in range(tp_size):
                ranks[r][mg_key] = _shard(fused_t, 0, tp_size, r)
    return ranks


def merge_megatron_ranks(rank_states: list[dict], family: str = "llama") -> dict:
    """多 rank Megatron state_dict -> 完整 HF state_dict（逆操作，可 roundtrip）.

    注意：query_key_value 按三等分拆回 q/k/v，仅支持 MHA（q/k/v 同头数）；
    GQA 模型的逆向需要头数信息，待补。
    """
    import torch

    _check_family(family)
    hf_state: dict[str, object] = {}
    for mg_key in rank_states[0]:
        if mg_key == "transformer.embedding.word_embeddings.weight":
            hk, kind = "model.embed_tokens.weight", "col"
        elif mg_key == "transformer.final_layernorm.weight":
            hk, kind = "model.norm.weight", "none"
        elif mg_key == "transformer.output_layer.weight":
            hk, kind = "lm_head.weight", "col"
        elif ".attention.query_key_value.weight" in mg_key:
            layer = mg_key.split(".")[2]
            parts = [rs[mg_key] for rs in rank_states]
            full = torch.cat(parts, dim=0)
            # 按 q/k/v 三段拆回（需知道各自行数：从总行数三等分要求 q,k,v 同 hidden；
            # GQA 下 k/v 行数不同——用“q 行数 = k 行数 + v 行数”的对称假设不成立，
            # 因此要求调用方传入 shapes；简化：按均分三段，仅支持 MHA）
            n = full.shape[0] // 3
            names = ["q_proj", "k_proj", "v_proj"]
            for j, nm in enumerate(names):
                hf_state[f"model.layers.{layer}.self_attn.{nm}.weight"] = full[
                    j * n : (j + 1) * n
                ].contiguous()
            continue
        elif ".mlp.dense_h_to_4h.weight" in mg_key:
            layer = mg_key.split(".")[2]
            full = torch.cat([rs[mg_key] for rs in rank_states], dim=0)
            n = full.shape[0] // 2
            hf_state[f"model.layers.{layer}.mlp.gate_proj.weight"] = full[:n].contiguous()
            hf_state[f"model.layers.{layer}.mlp.up_proj.weight"] = full[n:].contiguous()
            continue
        elif ".attention.dense.weight" in mg_key:
            layer = mg_key.split(".")[2]
            hk, kind = f"model.layers.{layer}.self_attn.o_proj.weight", "row"
        elif ".mlp.dense_4h_to_h.weight" in mg_key:
            layer = mg_key.split(".")[2]
            hk, kind = f"model.layers.{layer}.mlp.down_proj.weight", "row"
        elif ".input_layernorm.weight" in mg_key:
            layer = mg_key.split(".")[2]
            hk, kind = f"model.layers.{layer}.input_layernorm.weight", "none"
        elif ".post_attention_layernorm.weight" in mg_key:
            layer = mg_key.split(".")[2]
            hk, kind = f"model.layers.{layer}.post_attention_layernorm.weight", "none"
        else:
            raise KeyError(f"无法反解的 Megatron 张量名: {mg_key}")
        if kind == "none":
            hf_state[hk] = rank_states[0][mg_key].clone()
        elif kind == "col":
            hf_state[hk] = torch.cat([rs[mg_key] for rs in rank_states], dim=0)
        elif kind == "row":
            hf_state[hk] = torch.cat([rs[mg_key] for rs in rank_states], dim=1)
    return hf_state


def hf_to_megatron(
    hf_ckpt_dir: str,
    mg_ckpt_dir: str,
    parallel: ParallelArgs,
    model_family: str = "llama",
) -> str:
    """HF 权重 -> Megatron TP 分片 ckpt（torch 直写，不依赖 megatron-lm）.

    输出布局：mg_ckpt_dir/mp_rank_{00..}/model_optim_rng.pt，
    每个文件含 {"model": {mg_name: shard_tensor}}。
    Megatron 侧加载待 GPU 实测。
    """
    import os

    import torch
    from safetensors import safe_open

    _check_family(model_family)
    if not os.path.isdir(hf_ckpt_dir):
        raise ValueError(f"HF 权重目录不存在：{hf_ckpt_dir}")
    tp_size = int(getattr(parallel, "tp_size", 1) or 1)
    hf_state: dict[str, object] = {}
    for fname in sorted(os.listdir(hf_ckpt_dir)):
        if not fname.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(hf_ckpt_dir, fname), framework="pt") as f:
            for k in f.keys():
                hf_state[k] = f.get_tensor(k)
    if not hf_state:
        raise ValueError(f"{hf_ckpt_dir} 下没有 .safetensors 权重文件")
    ranks = convert_hf_to_megatron_ranks(hf_state, tp_size, model_family)
    os.makedirs(mg_ckpt_dir, exist_ok=True)
    for r, sd in enumerate(ranks):
        d = os.path.join(mg_ckpt_dir, f"mp_rank_{r:02d}")
        os.makedirs(d, exist_ok=True)
        torch.save({"model": sd}, os.path.join(d, "model_optim_rng.pt"))
    print(
        f"[mfschat][megatron] {len(hf_state)} 个 HF 张量 -> {tp_size} 个 TP 分片，"
        f"写入 {mg_ckpt_dir}"
    )
    return mg_ckpt_dir


def megatron_to_hf(
    mg_ckpt_dir: str,
    hf_ckpt_dir: str,
    parallel: ParallelArgs,
    model_family: str = "llama",
) -> str:
    """Megatron TP 分片 ckpt -> HF safetensors（hf_to_megatron 的逆操作）."""
    import os

    import torch
    from safetensors.torch import save_file

    _check_family(model_family)
    if not os.path.isdir(mg_ckpt_dir):
        raise ValueError(f"Megatron 权重目录不存在：{mg_ckpt_dir}")
    tp_size = int(getattr(parallel, "tp_size", 1) or 1)
    rank_states = []
    for r in range(tp_size):
        p = os.path.join(mg_ckpt_dir, f"mp_rank_{r:02d}", "model_optim_rng.pt")
        if not os.path.exists(p):
            raise FileNotFoundError(f"缺分片文件：{p}")
        rank_states.append(torch.load(p, map_location="cpu", weights_only=False)["model"])
    hf_state = merge_megatron_ranks(rank_states, model_family)
    os.makedirs(hf_ckpt_dir, exist_ok=True)
    save_file(hf_state, os.path.join(hf_ckpt_dir, "model.safetensors"))
    print(f"[mfschat][megatron] {tp_size} 个分片 -> {len(hf_state)} 个 HF 张量，写入 {hf_ckpt_dir}")
    return hf_ckpt_dir
