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


def parallel_dims(
    world_size: int,
    tp: int = 1,
    pp: int = 1,
    cp: int = 1,
    ep: int = 1,
) -> dict[str, int | str]:
    """校验并行维度组合并算出 DP 度数。

    3D = DP×TP×PP；4D = 3D + CP 或 EP；5D = DP×TP×PP×CP×EP。
    约束：world_size 必须能被 tp*pp*cp*ep 整除（EP 组在 DP 维内细分，
    要求 ep <= dp*... 简化按 Megatron 惯例 ep 整除 dp*tp 所在专家并行组；
    这里做保守校验：ep 必须整除 dp）。
    """
    for name, v in (("tp", tp), ("pp", pp), ("cp", cp), ("ep", ep)):
        if int(v) < 1:
            raise ValueError(f"{name} 必须 >= 1，got {v}")
    denom = int(tp) * int(pp) * int(cp)
    if world_size % denom:
        raise ValueError(f"world_size={world_size} 不能被 tp*pp*cp={denom} 整除，无法组并行网格")
    dp = world_size // denom
    if int(ep) > 1 and dp % int(ep):
        raise ValueError(f"ep={ep} 必须整除 dp={dp}（专家并行组在 DP 维内划分）")
    active = ["DP", "TP", "PP"]
    if int(cp) > 1:
        active.append("CP")
    if int(ep) > 1:
        active.append("EP")
    return {
        "dp": dp,
        "tp": int(tp),
        "pp": int(pp),
        "cp": int(cp),
        "ep": int(ep),
        "dims": f"{len(active)}D",
        "layout": "x".join(active),
    }


def megatron_extra_args(parallel: ParallelArgs) -> list[str]:
    """ParallelArgs -> Megatron-LM 原生参数（直通）。

    例如 tp_size=4, pp_size=2, ulysses_sp_size=2：
      --tensor-model-parallel-size 4 --pipeline-model-parallel-size 2
      --sequence-parallel
    cp_size>1 时追加 --context-parallel-size（Megatron 原生 CP）；
    ep_size>1 时追加 --expert-model-parallel-size（MoE 专家并行）。
    3D=DP×TP×PP，4D=+CP/EP，5D=+CP+EP（见 parallel_dims）。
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
    if int(getattr(parallel, "ep_size", 1) or 1) > 1:
        args += ["--expert-model-parallel-size", str(parallel.ep_size)]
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

    融合规则（Megatron-LM 真实布局）：
    - query_key_value：每个 rank 持有 [q_r; k_r; v_r]——q/k/v 各自按行（头）
      切分后拼接。GQA 下 k/v 行数少于 q，同样成立；
    - dense_h_to_4h：每个 rank 持有 [gate_r; up_r]。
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
                # 每 rank: [q_r; k_r; v_r]（各自切分后拼接，GQA 兼容）
                for r in range(tp_size):
                    ranks[r][f"{m}.attention.query_key_value.weight"] = torch.cat(
                        [
                            _shard(q, 0, tp_size, r),
                            _shard(k, 0, tp_size, r),
                            _shard(v, 0, tp_size, r),
                        ],
                        dim=0,
                    )
            else:
                gate = parts.get(f"model.layers.{layer}.mlp.gate_proj.weight")
                up = parts.get(f"model.layers.{layer}.mlp.up_proj.weight")
                if gate is None or up is None:
                    raise KeyError(f"layer {layer} 的 gate/up 不全，无法 fuse")
                for r in range(tp_size):
                    ranks[r][f"{m}.mlp.dense_h_to_4h.weight"] = torch.cat(
                        [_shard(gate, 0, tp_size, r), _shard(up, 0, tp_size, r)],
                        dim=0,
                    )
    return ranks


def merge_megatron_ranks(rank_states: list[dict], family: str = "llama") -> dict:
    """多 rank Megatron state_dict -> 完整 HF state_dict（逆操作，可 roundtrip）.

    query_key_value 布局为每 rank [q_r; k_r; v_r]：q 总行数由同层
    attention.dense（o_proj，行并行）的 dim1 总长反推，k/v 总行数 =
    (融合总行数 - q 总行数) / 2，因此 GQA（kv 头少于 q 头）同样可逆。
    dense_h_to_4h 每 rank 为 [gate_r; up_r] 对半拆回。
    """
    import torch

    _check_family(family)
    tp = len(rank_states)
    # 预扫：每层 q 总行数（o_proj dim1 = q 头数 × head_dim）
    q_rows: dict[str, int] = {}
    for mg_key in rank_states[0]:
        if ".attention.dense.weight" in mg_key:
            layer = mg_key.split(".")[2]
            q_rows[layer] = sum(rs[mg_key].shape[1] for rs in rank_states)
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
            if layer not in q_rows:
                raise KeyError(
                    f"layer {layer} 缺 attention.dense，无法反推 q 行数拆分 query_key_value"
                )
            q_total = q_rows[layer]
            fused_total = sum(rs[mg_key].shape[0] for rs in rank_states)
            kv_total, rem = divmod(fused_total - q_total, 2)
            if rem or kv_total <= 0 or q_total % tp or kv_total % tp:
                raise ValueError(
                    f"layer {layer} query_key_value 行数不自洽：fused={fused_total} "
                    f"q={q_total} tp={tp}，无法按 [q_r;k_r;v_r] 拆分"
                )
            qr, kr = q_total // tp, kv_total // tp
            qps, kps, vps = [], [], []
            for rs in rank_states:
                t = rs[mg_key]
                qps.append(t[:qr])
                kps.append(t[qr : qr + kr])
                vps.append(t[qr + kr : qr + 2 * kr])
            for nm, ps in (("q_proj", qps), ("k_proj", kps), ("v_proj", vps)):
                hf_state[f"model.layers.{layer}.self_attn.{nm}.weight"] = torch.cat(
                    ps, dim=0
                ).contiguous()
            continue
        elif ".mlp.dense_h_to_4h.weight" in mg_key:
            layer = mg_key.split(".")[2]
            # 每 rank 布局 [gate_r; up_r]（对半），分别拼接
            gate_parts, up_parts = [], []
            for rs in rank_states:
                t = rs[mg_key]
                half = t.shape[0] // 2
                gate_parts.append(t[:half])
                up_parts.append(t[half:])
            hf_state[f"model.layers.{layer}.mlp.gate_proj.weight"] = torch.cat(
                gate_parts, dim=0
            ).contiguous()
            hf_state[f"model.layers.{layer}.mlp.up_proj.weight"] = torch.cat(
                up_parts, dim=0
            ).contiguous()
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
    config_source: str | None = None,
) -> str:
    """Megatron TP 分片 ckpt -> HF safetensors（hf_to_megatron 的逆操作）。

    分片文件只含权重（{"model": ...}），不携带 HF config：不给
    config_source 时输出是仅权重的目录，**不能**直接 from_pretrained
    （transformers 会按默认大配置加载、内存爆掉；2026-10-27 Colab 真机
    实测 OOM）。给 config_source（原始 HF 目录或其 config.json 路径）时
    会把 config.json / generation_config.json 一并拷入，输出即可直接加载。
    """
    import os
    import shutil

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
    if config_source:
        src_dir = config_source if os.path.isdir(config_source) else os.path.dirname(config_source)
        for fname in ("config.json", "generation_config.json"):
            src = os.path.join(src_dir, fname)
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(hf_ckpt_dir, fname))
    print(f"[mfschat][megatron] {tp_size} 个分片 -> {len(hf_state)} 个 HF 张量，写入 {hf_ckpt_dir}")
    return hf_ckpt_dir
