"""多模态双塔向量模型：任意两模态编码到同一向量空间（CLIP 式）。

塔（Tower）按模态分工：
- text:  AutoModel(input_ids) -> pooling
- image: AutoModel(pixel_values) -> pooling（ViT 系 last_hidden_state 的 cls/mean）
- audio: AutoModel(input_values) -> pooling（Wav2Vec2 系）

两塔各自投影到共享维度 + L2 归一；训练用对称 InfoNCE
（a->b 与 b->a 的平均）。模态可任意组合：图文 / 音文 / 图音，
即"全模态"的双塔实现（同一空间内两两对齐需分对训练）。
"""

from __future__ import annotations

from .embed_model import info_nce_loss, pool

MODALITIES = ("text", "image", "audio")


def clip_loss(a, b, temperature: float = 0.05):
    """对称 InfoNCE：0.5 * (InfoNCE(a->b) + InfoNCE(b->a))。"""
    return 0.5 * (
        info_nce_loss(a, b, temperature=temperature) + info_nce_loss(b, a, temperature=temperature)
    )


def build_tower(model_name_or_path: str, modality: str, trust_remote_code: bool = True, dtype=None):
    """构造单塔编码函数所需的 backbone（AutoModel）。"""
    from transformers import AutoModel

    if modality not in MODALITIES:
        raise ValueError(f"未知模态 {modality!r}，可选 {MODALITIES}")
    return AutoModel.from_pretrained(
        model_name_or_path, trust_remote_code=trust_remote_code, dtype=dtype
    )


def build_dual_tower(
    model_a: str,
    modality_a: str,
    model_b: str,
    modality_b: str,
    shared_dim: int | None = None,
    trust_remote_code: bool = True,
    dtype=None,
):
    """构造双塔模型（nn.Module）：encode_a(batch) / encode_b(batch) -> (B, D)。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    backbone_a = build_tower(model_a, modality_a, trust_remote_code, dtype=dtype)
    backbone_b = build_tower(model_b, modality_b, trust_remote_code, dtype=dtype)
    # 构造边界统一 dtype：目标 = dtype 参数（torch.dtype 时），否则取
    # 塔 A 的参数 dtype。投影头若保持 nn.Linear 默认 fp32、或任一塔未
    # 按 dtype 加载（dtype 缺省时各按 config 原生 dtype），都会在 proj /
    # 跨塔 matmul 处相撞，故两塔与两投影头在此一并对齐，不留给 loss 现场。
    target = dtype if isinstance(dtype, torch.dtype) else next(backbone_a.parameters()).dtype
    backbone_a.to(target)
    backbone_b.to(target)
    dim_a = backbone_a.config.hidden_size
    dim_b = backbone_b.config.hidden_size
    shared = shared_dim or max(dim_a, dim_b)
    proj_a = nn.Linear(dim_a, shared, dtype=target) if dim_a != shared else nn.Identity()
    proj_b = nn.Linear(dim_b, shared, dtype=target) if dim_b != shared else nn.Identity()

    def _encode(backbone, proj, modality, batch):
        # 浮点输入（pixel_values / input_values，collator 恒产 fp32）在
        # 塔入口按骨干 dtype 对齐，避免 conv/linear 在塔内第一层相撞
        pdt = next(backbone.parameters()).dtype
        for key in ("pixel_values", "input_values"):
            t = batch.get(key)
            if t is not None and t.is_floating_point() and t.dtype != pdt:
                batch = {**batch, key: t.to(pdt)}
        if modality == "text":
            out = backbone(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            mask = batch["attention_mask"]
            v = pool(h, mask, "mean")
        elif modality == "image":
            out = backbone(pixel_values=batch["pixel_values"])
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            # ViT: (B, N, D)，用全部 patch 的 mean（等价 cls 的无监督替代，鲁棒）
            v = h.mean(dim=1)
        else:  # audio
            out = backbone(input_values=batch["input_values"])
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            mask = batch.get("attention_mask")
            if mask is not None:
                # wav2vec2 的 mask 是采样级，需下采样到帧级近似：用全 1（短音频可接受）
                import torch

                v = pool(h, torch.ones(h.shape[:2], dtype=torch.long, device=h.device), "mean")
            else:
                v = h.mean(dim=1)
        v = proj(v)
        return F.normalize(v, p=2, dim=-1)

    class _DualTower(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone_a = backbone_a
            self.backbone_b = backbone_b
            self.proj_a = proj_a
            self.proj_b = proj_b
            self.modality_a = modality_a
            self.modality_b = modality_b
            self.config = backbone_a.config

        def encode_a(self, batch):
            return _encode(self.backbone_a, self.proj_a, self.modality_a, batch)

        def encode_b(self, batch):
            return _encode(self.backbone_b, self.proj_b, self.modality_b, batch)

        def forward(self, batch_a, batch_b):
            return self.encode_a(batch_a), self.encode_b(batch_b)

        def save_pretrained(self, out_dir: str):
            import os

            os.makedirs(out_dir, exist_ok=True)
            self.backbone_a.save_pretrained(f"{out_dir}/tower_a")
            self.backbone_b.save_pretrained(f"{out_dir}/tower_b")
            import torch

            torch.save(
                {
                    "proj_a": self.proj_a.state_dict(),
                    "proj_b": self.proj_b.state_dict(),
                    "modality_a": self.modality_a,
                    "modality_b": self.modality_b,
                },
                f"{out_dir}/dual_tower.pt",
            )

    return _DualTower()
