"""音频 pipeline：音频加载 + 重采样 + 文本打包.

- load_audio(data, target_sr): 支持 wav 路径/bytes、(array, sr) 元组、
  HF datasets 风格 {"array", "sampling_rate"} 字典；统一输出 float32 单声道、
  target_sr 采样率。
- wav 用标准库 wave 解析 + numpy 线性插值重采样（无 torch/torchaudio 可跑）；
  非 wav 格式懒导入 soundfile，缺失时抛带安装提示的错误。
- numpy 同样函数内懒导入，保持 data 层顶层 import 轻量。
"""

from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Any

from mfschat.data.pipelines.base import register_pipeline
from mfschat.data.pipelines.text import TextPipeline
from mfschat.data.schema import ContentBlock, Message, Modality, Sample

AUDIO_TOKEN = "<audio>"


def _resample_linear(x, src_sr: int, target_sr: int):
    """numpy 线性插值重采样（一维 float32 数组）."""
    import numpy as np

    if src_sr == target_sr or len(x) == 0:
        return x.astype(np.float32, copy=False)
    duration = len(x) / src_sr
    n_target = max(1, int(round(duration * target_sr)))
    src_idx = np.linspace(0, len(x) - 1, n_target)
    return np.interp(src_idx, np.arange(len(x)), x).astype(np.float32)


def _wav_to_mono_float(raw: bytes) -> tuple[object, int]:
    """标准库解析 wav -> (float32 numpy 数组, 采样率)，多声道取均值."""
    import numpy as np

    with wave.open(io.BytesIO(raw), "rb") as w:
        n_ch, sampwidth, sr, n_frames = (
            w.getnchannels(),
            w.getsampwidth(),
            w.getframerate(),
            w.getnframes(),
        )
        frames = w.readframes(n_frames)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(sampwidth)
    if dtype is None:
        raise ValueError(f"unsupported wav sampwidth: {sampwidth}")
    arr = np.frombuffer(frames, dtype=dtype)
    if sampwidth == 1:  # uint8 以 128 为零点
        arr = (arr.astype(np.float32) - 128.0) / 128.0
    else:
        arr = arr.astype(np.float32) / float(2 ** (sampwidth * 8 - 1))
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)
    return arr.astype(np.float32), sr


def load_audio(data: Any, target_sr: int = 16000) -> dict[str, Any]:
    """加载音频并重采样到 target_sr.

    返回 {"array": np.ndarray(float32, mono), "sampling_rate": target_sr}。
    """
    import numpy as np

    array, sr = None, None
    if isinstance(data, dict) and "array" in data:
        array = np.asarray(data["array"], dtype=np.float32)
        sr = int(data.get("sampling_rate", target_sr))
    elif isinstance(data, (tuple, list)) and len(data) == 2:
        array = np.asarray(data[0], dtype=np.float32)
        sr = int(data[1])
    elif isinstance(data, (bytes, bytearray)):
        array, sr = _wav_to_mono_float(bytes(data))
    elif isinstance(data, (str, Path)):
        p = Path(str(data)).expanduser()
        if not p.is_file():
            raise ValueError(f"audio file not found: {data}")
        if p.suffix.lower() == ".wav":
            array, sr = _wav_to_mono_float(p.read_bytes())
        else:
            try:
                import soundfile as sf
            except ImportError as e:
                raise ImportError(
                    f"non-wav audio '{p.suffix}' needs soundfile: pip install soundfile"
                ) from e
            array, sr = sf.read(str(p), dtype="float32", always_2d=False)
            array = np.asarray(array, dtype=np.float32)
            if array.ndim > 1:
                array = array.mean(axis=-1)
    else:
        raise ValueError(f"unsupported audio data type: {type(data).__name__}")
    array = _resample_linear(np.asarray(array, dtype=np.float32).reshape(-1), sr, target_sr)
    return {"array": array, "sampling_rate": target_sr}


@register_pipeline("audio")
class AudioPipeline(TextPipeline):
    modality = "audio"

    def __init__(
        self,
        audio_token: str = AUDIO_TOKEN,
        target_sr: int = 16000,
        add_generation_prompt: bool = False,
    ) -> None:
        super().__init__(add_generation_prompt=add_generation_prompt)
        self.audio_token = audio_token
        self.target_sr = target_sr

    def process(
        self,
        sample: Sample,
        tokenizer: Any = None,
        processor: Any = None,
        max_length: int = 2048,
    ) -> dict[str, Any]:
        if tokenizer is None:
            raise ValueError("AudioPipeline.process needs a tokenizer")
        audios = self.collect_audios(sample)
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
            "audios": audios,  # [{"array", "sampling_rate"}]，processor 侧消费
        }

    def collect_audios(self, sample: Sample) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for m in sample.messages:
            for b in m.content:
                if b.modality == Modality.AUDIO:
                    found.append(load_audio(b.data, self.target_sr))
        for ref in sample.audios:
            found.append(load_audio(ref, self.target_sr))
        if not found:
            raise ValueError("AudioPipeline got a sample with no audios")
        return found

    def _messages_with_placeholders(self, messages: list[Message]) -> list[Message]:
        converted: list[Message] = []
        for m in messages:
            parts: list[str] = []
            for b in m.content:
                if b.modality == Modality.TEXT:
                    parts.append(str(b.data))
                elif b.modality == Modality.AUDIO:
                    parts.append(self.audio_token)
            converted.append(
                Message(role=m.role, content=[ContentBlock(Modality.TEXT, "".join(parts))])
            )
        return converted
