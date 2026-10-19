"""数据层（四层硬性分区）.

- formats:   数据格式组织与管理（注册、转换、文件加载）
- pipelines: 多模态数据管道（text/vision/audio/video + prompt 模板）
- samples:   样本管理（入库、去重、过滤、混合、采样、manifest）
- rewards:   reward 计算层（与 trainer 解耦）
- schema:    统一 IR（Sample/Message/ContentBlock）

本包顶层 import 不触碰 torch/transformers（懒导入），无 GPU 环境可 import。
"""

from mfschat.data import formats, pipelines, rewards, samples
from mfschat.data.schema import (
    ContentBlock,
    Message,
    Modality,
    PreferenceSample,
    Role,
    RolloutSample,
    Sample,
)

__all__ = [
    "ContentBlock",
    "Message",
    "Modality",
    "PreferenceSample",
    "Role",
    "RolloutSample",
    "Sample",
    "formats",
    "pipelines",
    "rewards",
    "samples",
]
