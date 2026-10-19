"""Pipeline 层：按样本模态自动选择 pipeline."""

from __future__ import annotations

from mfschat.data.pipelines import audio, template, text, video, vision  # noqa: F401
from mfschat.data.pipelines.audio import AudioPipeline, load_audio
from mfschat.data.pipelines.base import (
    PIPELINE_REGISTRY,
    Pipeline,
    get_pipeline_cls,
    register_pipeline,
)
from mfschat.data.pipelines.template import (
    BUILTIN_TEMPLATES,
    PromptTemplate,
    get_builtin_template,
    render,
)
from mfschat.data.pipelines.text import TextPipeline
from mfschat.data.pipelines.video import VideoPipeline, load_video
from mfschat.data.pipelines.vision import VisionPipeline, load_image
from mfschat.data.schema import Modality, Sample

__all__ = [
    "BUILTIN_TEMPLATES",
    "PIPELINE_REGISTRY",
    "AudioPipeline",
    "Pipeline",
    "PromptTemplate",
    "TextPipeline",
    "VideoPipeline",
    "VisionPipeline",
    "get_builtin_template",
    "get_pipeline",
    "get_pipeline_cls",
    "load_audio",
    "load_image",
    "load_video",
    "register_pipeline",
    "render",
]

# 多模态优先级：同时含多种模态时按此顺序选 pipeline
# Modality.IMAGE -> 注册名 "vision"（注意：Modality 的值是 "image"）
_MODALITY_PRIORITY: tuple[tuple[Modality, str], ...] = (
    (Modality.VIDEO, "video"),
    (Modality.AUDIO, "audio"),
    (Modality.IMAGE, "vision"),
    (Modality.TEXT, "text"),
)


def get_pipeline(sample: Sample, **kwargs) -> Pipeline:
    """按 sample.modalities 自动选择 pipeline（video > audio > image > text）."""
    mods = sample.modalities
    for mod, pipeline_name in _MODALITY_PRIORITY:
        if mod in mods:
            return get_pipeline_cls(pipeline_name)(**kwargs)
    return TextPipeline(**kwargs)
