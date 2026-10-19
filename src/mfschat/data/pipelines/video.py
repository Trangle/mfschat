"""视频 pipeline：抽帧 + 文本打包.

- load_video(data, num_frames): 支持
  1) 帧列表（PIL / 路径 / bytes）-> 均匀采样 num_frames 帧；
  2) 图片目录 -> 按文件名排序后采样；
  3) 视频文件 -> 懒导入 decord / cv2 解码（缺失时抛带安装提示的错误）。
- 返回 {"frames": [PIL.Image], "num_frames": n, "source": ...}，processor 侧消费。
- PIL/decord/cv2 均为函数内懒导入。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mfschat.data.pipelines.base import register_pipeline
from mfschat.data.pipelines.text import TextPipeline
from mfschat.data.schema import ContentBlock, Message, Modality, Sample

VIDEO_TOKEN = "<video>"
_IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _uniform_indices(n: int, num: int) -> list[int]:
    """从 n 个候选中均匀取 num 个索引（n < num 时全取）."""
    if n <= num:
        return list(range(n))
    return [round(i * (n - 1) / (num - 1)) for i in range(num)]


def _sample_frames(frames: list, num_frames: int) -> list:
    idx = _uniform_indices(len(frames), num_frames)
    return [frames[i] for i in idx]


def _decode_video_file(path: Path, num_frames: int) -> list:
    """视频文件 -> PIL 帧列表；decord 优先，cv2 兜底."""
    try:
        from decord import VideoReader, cpu

        vr = VideoReader(str(path), ctx=cpu(0))
        idx = _uniform_indices(len(vr), num_frames)
        import numpy as _np  # noqa: F401
        from PIL import Image

        return [Image.fromarray(vr[i].asnumpy()) for i in idx]
    except ImportError:
        pass
    try:
        import cv2
        from PIL import Image

        cap = cv2.VideoCapture(str(path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if total <= 0:
            raise ValueError(f"cannot read frames from {path}")
        frames = []
        for i in _uniform_indices(total, num_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if ok:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cap.release()
        return frames
    except ImportError as e:
        raise ImportError(
            "decoding video files needs decord or opencv-python: pip install decord"
        ) from e


def load_video(data: Any, num_frames: int = 8) -> dict[str, Any]:
    """加载视频并均匀抽帧，返回 {"frames", "num_frames", "source"}."""
    from mfschat.data.pipelines.vision import load_image  # 懒导入避免循环

    source = "memory"
    if isinstance(data, (str, Path)):
        p = Path(str(data)).expanduser()
        if not p.exists():
            raise ValueError(f"video path not found: {data}")
        if p.is_dir():
            files = sorted(f for f in p.iterdir() if f.suffix.lower() in _IMG_SUFFIXES)
            if not files:
                raise ValueError(f"no images in video dir: {p}")
            frames = [load_image(f) for f in files]
            source = str(p)
        else:
            frames = _decode_video_file(p, num_frames)
            source = str(p)
            return {"frames": frames, "num_frames": len(frames), "source": source}
    elif isinstance(data, (list, tuple)):
        if not data:
            raise ValueError("empty video frame list")
        frames = [load_image(f) for f in data]
    else:
        raise ValueError(f"unsupported video data type: {type(data).__name__}")
    frames = _sample_frames(frames, num_frames)
    return {"frames": frames, "num_frames": len(frames), "source": source}


@register_pipeline("video")
class VideoPipeline(TextPipeline):
    modality = "video"

    def __init__(
        self,
        video_token: str = VIDEO_TOKEN,
        num_frames: int = 8,
        add_generation_prompt: bool = False,
    ) -> None:
        super().__init__(add_generation_prompt=add_generation_prompt)
        self.video_token = video_token
        self.num_frames = num_frames

    def process(
        self,
        sample: Sample,
        tokenizer: Any = None,
        processor: Any = None,
        max_length: int = 2048,
    ) -> dict[str, Any]:
        if tokenizer is None:
            raise ValueError("VideoPipeline.process needs a tokenizer")
        videos = self.collect_videos(sample)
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
            "videos": videos,  # [{"frames", "num_frames", "source"}]
        }

    def collect_videos(self, sample: Sample) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for m in sample.messages:
            for b in m.content:
                if b.modality == Modality.VIDEO:
                    found.append(load_video(b.data, self.num_frames))
        for ref in sample.videos:
            found.append(load_video(ref, self.num_frames))
        if not found:
            raise ValueError("VideoPipeline got a sample with no videos")
        return found

    def _messages_with_placeholders(self, messages: list[Message]) -> list[Message]:
        converted: list[Message] = []
        for m in messages:
            parts: list[str] = []
            for b in m.content:
                if b.modality == Modality.TEXT:
                    parts.append(str(b.data))
                elif b.modality == Modality.VIDEO:
                    parts.append(self.video_token)
            converted.append(
                Message(role=m.role, content=[ContentBlock(Modality.TEXT, "".join(parts))])
            )
        return converted
