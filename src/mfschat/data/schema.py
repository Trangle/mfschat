"""统一数据中间表示（IR）：所有格式转换、多模态管道、样本管理都围绕它.

设计原则：
- 一种 IR 打通全部：任何输入格式先转 Sample，再进 pipeline / 样本管理 / trainer。
- 多模态统一：文本 / 图片 / 音频 / 视频都是 content block，模型侧按需消费。
- 训练无关：IR 不绑定 SFT/DPO/GRPO，stage 各自从 IR 取自己要的字段。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class Modality(StrEnum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


@dataclass
class ContentBlock:
    """单个 content block：文本或多模态引用."""

    modality: Modality
    # text -> 文本；image/audio/video -> 路径、URL 或 bytes
    data: Any
    mime: str | None = None


@dataclass
class Message:
    role: Role
    content: list[ContentBlock] = field(default_factory=list)

    @classmethod
    def text(cls, role: Role | str, text: str) -> Message:
        return cls(role=Role(role), content=[ContentBlock(Modality.TEXT, text)])

    def text_only(self) -> str:
        return "".join(b.data for b in self.content if b.modality == Modality.TEXT)


@dataclass
class Sample:
    """统一训练样本 IR.

    - messages: 多轮对话（含 system）
    - chosen/rejected: 偏好对（DPO/KTO 用；SFT 可空）
    - prompt/completion: 补全式样本（PT/GRPO rollout 用）
    - meta: 数据集名、来源、版本号、难度等；样本管理层读写
    """

    messages: list[Message] = field(default_factory=list)
    chosen: list[Message] = field(default_factory=list)
    rejected: list[Message] = field(default_factory=list)
    prompt: str | None = None
    completion: str | None = None
    images: list[Any] = field(default_factory=list)
    audios: list[Any] = field(default_factory=list)
    videos: list[Any] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def modalities(self) -> set[Modality]:
        mods: set[Modality] = set()
        for m in self.messages:
            for b in m.content:
                mods.add(b.modality)
        return mods

    @property
    def is_multimodal(self) -> bool:
        return bool(self.modalities - {Modality.TEXT})

    def fingerprint(self) -> str:
        """样本去重指纹：文本归一化后 hash（多模态带上引用标识）."""
        import hashlib

        parts: list[str] = []
        for m in self.messages:
            parts.append(m.role.value)
            for b in m.content:
                if b.modality == Modality.TEXT:
                    parts.append(" ".join(str(b.data).split()))
                else:
                    parts.append(f"<{b.modality.value}:{b.data}>")
        return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


PreferenceSample = Sample  # DPO/KTO 语义别名
RolloutSample = Sample  # GRPO rollout 语义别名
