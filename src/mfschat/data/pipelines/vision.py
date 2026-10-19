"""视觉 pipeline：图片加载（path/URL/bytes/PIL）+ 文本打包.

- 图片引用统一转 PIL.Image（RGB），文本中对应位置插入 "<image>" 占位。
- processor=None 时返回 {"input_ids","labels","attention_mask","images": [PIL]}；
  传入 processor（Qwen2-VL 等）则走 processor.apply_chat_template +
  processor(text, images) 全流程：input_ids 含正确展开的 vision pad token，
  labels 只在 assistant response 段保留（Qwen2-VL-2B-Instruct 真机验证）。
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
        if processor is not None:
            #  verified 路径（Qwen2-VL 实测）：processor 的 chat template 负责
            # 把 <|image_pad|> 展开成与 pixel_values 对齐的数量；labels 用
            # prompt 前缀长度 mask，只在 assistant response 段保留。
            return self._process_with_processor(sample, images, processor, max_length)
        text_messages = self._messages_with_placeholders(sample.messages)
        msgs = self._to_openai_messages(text_messages)
        full_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=self.add_generation_prompt
        )
        enc = tokenizer(full_text, truncation=True, max_length=max_length, add_special_tokens=True)
        input_ids: list[int] = self._truncate(list(enc["input_ids"]), max_length)
        labels = self._mask_labels(text_messages, tokenizer, input_ids, max_length)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": self._attention_mask(len(input_ids)),
            "images": images,
        }

    # -- processor 路径（Qwen2-VL 等真机验证） --------------------------------
    def _mm_messages(self, messages: list[Message]) -> list[dict]:
        """Message -> processor.apply_chat_template 可用的多模态消息.

        image block 转 {"type": "image"}（图片本体经 images= 参数按序传入，
        不内联）。"""
        out = []
        for m in messages:
            content = []
            for b in m.content:
                if b.modality == Modality.TEXT:
                    content.append({"type": "text", "text": str(b.data)})
                elif b.modality == Modality.IMAGE:
                    content.append({"type": "image"})
            out.append({"role": m.role, "content": content})
        return out

    def _process_with_processor(
        self, sample: Sample, images: list, processor: Any, max_length: int
    ) -> dict[str, Any]:
        mm_msgs = self._mm_messages(sample.messages)
        try:
            full_text = processor.apply_chat_template(
                mm_msgs, tokenize=False, add_generation_prompt=False
            )
            feats = processor(
                text=[full_text],
                images=[images],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="np",
            )
        except Exception as e:
            raise ValueError(f"processor call failed: {e}") from e
        input_ids = [int(x) for x in feats["input_ids"][0]]
        # prompt 前缀：去掉最后一条 assistant 消息，加 generation prompt
        prompt_msgs = [m for m in mm_msgs if m["role"] != "assistant"]
        if not prompt_msgs:
            prompt_msgs = mm_msgs[:-1]
        prompt_text = processor.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = processor(
            text=[prompt_text],
            images=[images],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )["input_ids"][0]
        prompt_len = min(len(prompt_ids), len(input_ids))
        labels = [-100] * prompt_len + input_ids[prompt_len:]
        out: dict[str, Any] = {
            "input_ids": input_ids[:max_length],
            "labels": labels[:max_length],
            "attention_mask": [1] * min(len(input_ids), max_length),
            "images": images,
        }
        for k, v in dict(feats).items():
            if k not in ("input_ids", "attention_mask"):
                out[k] = v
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
