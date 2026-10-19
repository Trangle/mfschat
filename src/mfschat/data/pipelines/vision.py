"""视觉 pipeline：图片加载（path/URL/bytes/PIL）+ 文本打包.

- 图片引用统一转 PIL.Image（RGB），文本中对应位置插入 "<image>" 占位。
- processor=None 时返回 {"input_ids","labels","attention_mask","images": [PIL]}，
  由 trainer/collator 侧再调 processor；传入 processor 则直接产出 pixel_values。
- transformers/PIL 均为函数内懒导入，顶层 import 保持轻量。
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from mfschat.data.pipelines.base import register_pipeline
from mfschat.data.pipelines.text import TextPipeline
from mfschat.data.schema import ContentBlock, Message, Modality, Sample

IMAGE_TOKEN = "<image>"


def load_image(data: Any, timeout: int = 30) -> object:
    """把 path / URL / bytes / PIL 统一转成 PIL.Image（RGB）.

    懒导入 PIL；URL 用 urllib 下载。返回 PIL.Image.Image（用引号标注避免顶层 import）。
    """
    from PIL import Image

    if isinstance(data, Image.Image):
        return data.convert("RGB")
    if isinstance(data, (bytes, bytearray)):
        return Image.open(BytesIO(bytes(data))).convert("RGB")
    if isinstance(data, Path):
        data = str(data)
    if isinstance(data, str):
        s = data.strip()
        if s.startswith(("http://", "https://")):
            with urlopen(s, timeout=timeout) as r:
                return Image.open(BytesIO(r.read())).convert("RGB")
        p = Path(s).expanduser()
        if not p.is_file():
            raise ValueError(f"image file not found: {s}")
        return Image.open(p).convert("RGB")
    raise ValueError(f"unsupported image data type: {type(data).__name__}")


@register_pipeline("vision")
class VisionPipeline(TextPipeline):
    modality = "vision"

    def __init__(
        self,
        image_token: str = IMAGE_TOKEN,
        add_generation_prompt: bool = False,
    ) -> None:
        super().__init__(add_generation_prompt=add_generation_prompt)
        self.image_token = image_token

    def process(
        self,
        sample: Sample,
        tokenizer: Any = None,
        processor: Any = None,
        max_length: int = 2048,
    ) -> dict[str, Any]:
        if tokenizer is None:
            raise ValueError("VisionPipeline.process needs a tokenizer")
        images = self.collect_images(sample)
        text_messages = self._messages_with_placeholders(sample.messages)
        msgs = self._to_openai_messages(text_messages)
        full_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=self.add_generation_prompt
        )
        enc = tokenizer(full_text, truncation=True, max_length=max_length, add_special_tokens=True)
        input_ids: list[int] = self._truncate(list(enc["input_ids"]), max_length)
        labels = self._mask_labels(text_messages, tokenizer, input_ids, max_length)
        out: dict[str, Any] = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": self._attention_mask(len(input_ids)),
            "images": images,
        }
        if processor is not None:
            out.update(self._apply_processor(processor, full_text, images, max_length))
        return out

    # -- 图片收集 ----------------------------------------------------------
    def collect_images(self, sample: Sample) -> list:
        """按出现顺序收集：message 内 image block + sample.images."""
        found: list = []
        for m in sample.messages:
            for b in m.content:
                if b.modality == Modality.IMAGE:
                    found.append(load_image(b.data))
        for ref in sample.images:
            found.append(load_image(ref))
        if not found:
            raise ValueError("VisionPipeline got a sample with no images")
        return found

    def _messages_with_placeholders(self, messages: list[Message]) -> list[Message]:
        """image block -> 文本占位符，其余文本保留."""
        converted: list[Message] = []
        for m in messages:
            parts: list[str] = []
            for b in m.content:
                if b.modality == Modality.TEXT:
                    parts.append(str(b.data))
                elif b.modality == Modality.IMAGE:
                    parts.append(self.image_token)
                # 音频/视频块在 vision pipeline 中忽略（由各自 pipeline 处理）
            converted.append(
                Message(role=m.role, content=[ContentBlock(Modality.TEXT, "".join(parts))])
            )
        return converted

    # -- 可选：直接跑 HF processor ------------------------------------------
    def _apply_processor(
        self, processor: Any, text: str, images: list, max_length: int
    ) -> dict[str, Any]:
        """用 HF processor 生成 pixel_values 等.

        processor 为鸭子类型：processor(text=[...], images=[[PIL...]], ...)。
        返回 numpy 数组（return_tensors="np"，无 torch 也可跑）。
        """
        try:
            feats = processor(
                text=[text],
                images=[images],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="np",
            )
        except Exception as e:
            raise ValueError(f"processor call failed: {e}") from e
        # processor 的 input_ids 与我们自己的 tokenizer 可能不一致，只取视觉特征
        return {k: v for k, v in dict(feats).items() if k not in ("input_ids", "attention_mask")}
