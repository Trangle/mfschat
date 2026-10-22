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


def build_option_sequences(tokenizer, context: str, options: list[str]):
    """把每个选项拼成 context 的续写序列：返回 [(input_ids, opt_len)]。

    opt_len = 续写 token 数。边界合并兜底：整体编码不是 ctx 前缀时，
    退化为 ctx_ids + 单独编码的 option。推理（Decider）与训练
    （decision stage）共用，保证两边打分口径一致。
    """
    ctx_ids = tokenizer(context, add_special_tokens=True)["input_ids"]
    seqs = []
    for opt in options:
        full = tokenizer(context + opt, add_special_tokens=True)["input_ids"]
        if full[: len(ctx_ids)] != ctx_ids:
            full = ctx_ids + tokenizer(opt, add_special_tokens=False)["input_ids"]
        seqs.append((full, max(1, len(full) - len(ctx_ids))))
    return seqs


class Decider:
    """加载一个因果 LM 做 logprob 决策。"""

    def __init__(
        self,
        model_path: str,
        trust_remote_code: bool = True,
        dtype: Any = None,
        temperature: float | None = None,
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
        # 决策校准：显式 temperature 优先；否则自动加载模型目录的 calibration.json
        self.temperature = 1.0
        if temperature is not None:
            self.temperature = float(temperature)
        else:
            import json
            import os

            cal_path = os.path.join(model_path, "calibration.json")
            if os.path.isfile(cal_path):
                try:
                    self.temperature = float(
                        json.load(open(cal_path, encoding="utf-8")).get("temperature", 1.0)
                    )
                except Exception:
                    self.temperature = 1.0

    @classmethod
    def from_model_tokenizer(cls, model, tokenizer, temperature: float = 1.0) -> Decider:
        """用已加载的 model/tokenizer 构造（serve API 复用引擎权重，避免重载）。"""
        import torch

        obj = cls.__new__(cls)
        obj._torch = torch
        obj.model = model
        obj.tokenizer = tokenizer
        obj.temperature = float(temperature)
        if obj.tokenizer.pad_token is None:
            obj.tokenizer.pad_token = obj.tokenizer.eos_token
        return obj

    def option_logprobs(self, context: str, options: list[str]) -> list[float]:
        """每个选项作为 context 续写的序列 logprob（求和）。一次 batch 前向。"""
        torch = self._torch
        tok = self.tokenizer
        built = build_option_sequences(tok, context, options)
        seqs = [b[0] for b in built]
        opt_lens = [b[1] for b in built]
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
        # 温度缩放（决策校准）：T=1 时无操作；概率在 decide() 里由这组值算出
        if self.temperature != 1.0:
            out = [v / self.temperature for v in out]
        return out

    def think_probs(
        self,
        context: str,
        options: list[str],
        max_tokens: int = 256,
        sample_temperature: float = 1.0,
    ) -> tuple[list[float], str]:
        """RLCD 读出（think 模式）：采样一条 rationale，读其承诺的分布。

        与 rlcd stage 的读出口径一致：prompt 由 rlcd_prompt 渲染，
        rationale 采样后截断到 marker，读出 = marker 后选项字母
        token 上的 softmax 分布（经校准温度缩放）。返回 (probs, rationale)。
        """
        import string

        import torch

        from mfschat.train.stages.rlcd import rlcd_prompt

        tok = self.tokenizer
        prompt = rlcd_prompt(context, options)
        ids = tok(prompt, return_tensors="pt")
        ids = {k: v.to(self.model.device) for k, v in ids.items()}
        with torch.no_grad():
            out = self.model.generate(
                **ids,
                max_new_tokens=max_tokens,
                do_sample=sample_temperature > 0,
                temperature=sample_temperature if sample_temperature > 0 else None,
                pad_token_id=tok.pad_token_id,
            )
        gen = tok.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True)
        marker = "Answer:"
        rationale = gen.split(marker)[0].strip() if marker in gen else gen.strip()
        text = prompt + rationale + ("\n" if rationale else "") + marker
        enc = tok(text, return_tensors="pt")
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        with torch.no_grad():
            logits = self.model(**enc).logits[0, -1].float()
        letter_ids = []
        for letter in string.ascii_uppercase[: len(options)]:
            for cand in (letter, f" {letter}"):
                enc_ids = tok.encode(cand, add_special_tokens=False)
                if len(enc_ids) == 1:
                    letter_ids.append(enc_ids[0])
                    break
            else:
                raise ValueError(f"选项字母 {letter} 不是单 token，think 读出不可用")
        sel = logits[letter_ids]
        if self.temperature != 1.0:
            sel = sel / self.temperature
        probs = torch.softmax(sel, dim=-1).tolist()
        return probs, rationale

    def decide(
        self,
        state: str,
        questions: list[dict],
        think: bool = False,
        think_max_tokens: int = 256,
    ) -> dict[str, Any]:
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
                if think:
                    probs, rationale = self.think_probs(context, options, think_max_tokens)
                else:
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
                if think:
                    probs, rationale = self.think_probs(context, options, think_max_tokens)
                else:
                    probs = softmax(self.option_logprobs(context, options))
                results[name] = {
                    "type": "noul",
                    "answer": bool(probs[0] >= 0.5),
                    "p_yes": probs[0],
                }
            elif qtype == "score":
                scale = q.get("scale", [1, 2, 3, 4, 5])
                options = [f" {v}" for v in scale]
                if think:
                    probs, rationale = self.think_probs(context, options, think_max_tokens)
                else:
                    probs = softmax(self.option_logprobs(context, options))
                expected = sum(p * float(v) for p, v in zip(probs, scale, strict=True))
                results[name] = {
                    "type": "score",
                    "value": expected,
                    "distribution": {str(v): p for v, p in zip(scale, probs, strict=True)},
                }
            else:
                raise ValueError(f"未知 question type: {qtype!r}（choice/noul/score）")
            if think:
                results[name]["rationale"] = rationale
        return results
