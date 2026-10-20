"""System One 式零 token 决策：state + 具名问题 -> 一次前向出结构化决策。

范式对齐 flatwhite-torch 的 System-1 契约：
- choice: N 选 1，返回选中项 + 全选项概率分布
- noul:   yes/no，返回校准后的 P(yes)
- score:  有序量表，返回期望值 + 等级分布

实现：不做生成，把每个选项写成 state 后的续写，比较序列 logprob
（softmax 归一化）。全部选项拼一个 batch，一次前向完成。
概率是 logprob 相对值经 softmax 的结果——同题选项间可比，
跨题不可比；noul 的 P(yes) 即两选项 softmax，属相对校准。
"""

from __future__ import annotations

import math
from typing import Any


def softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


class Decider:
    """加载一个因果 LM 做 logprob 决策。"""

    def __init__(
        self,
        model_path: str,
        trust_remote_code: bool = True,
        dtype: Any = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=trust_remote_code, dtype=dtype
        )
        self.model.eval()

    def option_logprobs(self, context: str, options: list[str]) -> list[float]:
        """每个选项作为 context 续写的序列 logprob（求和）。一次 batch 前向。"""
        torch = self._torch
        tok = self.tokenizer
        ctx_ids = tok(context, add_special_tokens=True)["input_ids"]
        seqs, opt_lens = [], []
        for opt in options:
            full = tok(context + opt, add_special_tokens=True)["input_ids"]
            # 边界合并兜底：full 不是 ctx 前缀时退化为 ctx + 单独编码的 option
            if full[: len(ctx_ids)] != ctx_ids:
                opt_ids = tok(opt, add_special_tokens=False)["input_ids"]
                full = ctx_ids + opt_ids
            seqs.append(full)
            opt_lens.append(max(1, len(full) - len(ctx_ids)))
        maxlen = max(len(s) for s in seqs)
        pad_id = tok.pad_token_id
        input_ids = torch.tensor([[pad_id] * (maxlen - len(s)) + s for s in seqs], dtype=torch.long)
        attn = torch.tensor(
            [[0] * (maxlen - len(s)) + [1] * len(s) for s in seqs], dtype=torch.long
        )
        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attn).logits
        logp = torch.log_softmax(logits.float(), dim=-1)
        out: list[float] = []
        for i, s in enumerate(seqs):
            start = maxlen - len(s)  # 左 padding 偏移
            total = 0.0
            # 预测位置：token t 的 logprob 来自位置 t-1 的 logits
            for j in range(len(s) - opt_lens[i], len(s)):
                pos = start + j - 1
                total += float(logp[i, pos, s[j]])
            out.append(total)
        return out

    def decide(self, state: str, questions: list[dict]) -> dict[str, Any]:
        """state: 上下文文本；questions: [{name, type, options?|scale?, prompt?}]。

        context 构造：state + question.prompt（默认 "\\n{name}: "）+ 选项续写。
        """
        results: dict[str, Any] = {}
        for q in questions:
            name = q["name"]
            qtype = q.get("type", "choice")
            suffix = q.get("prompt", f"\n{name}: ")
            context = state + suffix
            if qtype == "choice":
                options = [str(o) for o in q["options"]]
                probs = softmax(self.option_logprobs(context, options))
                best = max(range(len(options)), key=lambda i: probs[i])
                results[name] = {
                    "type": "choice",
                    "selected": options[best],
                    "index": best,
                    "probs": dict(zip(options, probs, strict=True)),
                }
            elif qtype == "noul":
                options = [str(q.get("yes", " Yes")), str(q.get("no", " No"))]
                probs = softmax(self.option_logprobs(context, options))
                results[name] = {
                    "type": "noul",
                    "answer": bool(probs[0] >= 0.5),
                    "p_yes": probs[0],
                }
            elif qtype == "score":
                scale = q.get("scale", [1, 2, 3, 4, 5])
                options = [f" {v}" for v in scale]
                probs = softmax(self.option_logprobs(context, options))
                expected = sum(p * float(v) for p, v in zip(probs, scale, strict=True))
                results[name] = {
                    "type": "score",
                    "value": expected,
                    "distribution": {str(v): p for v, p in zip(scale, probs, strict=True)},
                }
            else:
                raise ValueError(f"未知 question type: {qtype!r}（choice/noul/score）")
        return results
