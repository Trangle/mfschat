"""纯文本 pipeline：chat_template 打包多轮对话，labels 只算 assistant 段.

- messages 样本：tokenizer.apply_chat_template 打包；_mask_labels 让 labels
  只在 assistant 回复的 token span 上有效，其余位置 -100。
- prompt/completion 样本（PT/GRPO）：直接 tokenize completion，全段计 loss。
- 只依赖 tokenizer 的鸭子类型：apply_chat_template + __call__，无 transformers import。
"""

from __future__ import annotations

from typing import Any

from mfschat.data.pipelines.base import Pipeline, register_pipeline
from mfschat.data.schema import Message, Role, Sample

IGNORE_INDEX = -100


@register_pipeline("text")
class TextPipeline(Pipeline):
    modality = "text"

    def __init__(self, add_generation_prompt: bool = False) -> None:
        self.add_generation_prompt = add_generation_prompt

    # -- 对外 -------------------------------------------------------------
    def process(
        self,
        sample: Sample,
        tokenizer: Any = None,
        processor: Any = None,
        max_length: int = 2048,
    ) -> dict[str, Any]:
        if tokenizer is None:
            raise ValueError("TextPipeline.process needs a tokenizer")
        if sample.messages:
            return self._process_chat(sample, tokenizer, max_length)
        if sample.completion:
            return self._process_completion(sample.completion, tokenizer, max_length)
        raise ValueError("sample has neither messages nor completion")

    # -- 多轮对话 ----------------------------------------------------------
    def _process_chat(self, sample: Sample, tokenizer: Any, max_length: int) -> dict[str, Any]:
        msgs = self._to_openai_messages(sample.messages)
        full_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=self.add_generation_prompt
        )
        enc = tokenizer(full_text, truncation=True, max_length=max_length, add_special_tokens=True)
        input_ids: list[int] = self._truncate(list(enc["input_ids"]), max_length)
        labels = self._mask_labels(sample.messages, tokenizer, input_ids, max_length)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": self._attention_mask(len(input_ids)),
        }

    def _process_completion(self, text: str, tokenizer: Any, max_length: int) -> dict[str, Any]:
        enc = tokenizer(text, truncation=True, max_length=max_length, add_special_tokens=True)
        input_ids: list[int] = self._truncate(list(enc["input_ids"]), max_length)
        return {
            "input_ids": input_ids,
            "labels": list(input_ids),
            "attention_mask": self._attention_mask(len(input_ids)),
        }

    # -- labels masking ----------------------------------------------------
    def _mask_labels(
        self,
        messages: list[Message],
        tokenizer: Any,
        input_ids: list[int],
        max_length: int,
    ) -> list[int]:
        """labels 只保留 assistant 回复 span，其余 -100.

        实现：对第 i 条 assistant 消息，分别渲染「前 i 条」和「前 i+1 条」
        的前缀文本，tokenize 后取差集 span；该 span 内的 labels = input_ids。
        """
        labels = [IGNORE_INDEX] * len(input_ids)
        openai_msgs = self._to_openai_messages(messages)
        prev_len = 0
        for i, m in enumerate(openai_msgs):
            prefix = tokenizer.apply_chat_template(
                openai_msgs[: i + 1], tokenize=False, add_generation_prompt=False
            )
            cur_ids = list(tokenizer(prefix, add_special_tokens=True)["input_ids"][:max_length])
            if m.get("role") == Role.ASSISTANT.value:
                start = min(prev_len, len(input_ids))
                end = min(len(cur_ids), len(input_ids))
                for j in range(start, end):
                    labels[j] = input_ids[j]
            prev_len = len(cur_ids)
        return labels

    # -- 工具 --------------------------------------------------------------
    @staticmethod
    def _to_openai_messages(messages: list[Message]) -> list[dict[str, str]]:
        """Message -> [{"role", "content"}]（纯文本；多模态块只取文本部分）."""
        return [{"role": m.role.value, "content": m.text_only()} for m in messages]
