"""System One 式零 token 决策：state + 具名问题 -> 一次前向出结构化决策。

范式对齐 flatwhite-torch 的 System-1 契约：
- choice: N 选 1，返回选中项 + 全选项概率分布
- noul:   yes/no，返回校准后的 P(yes)
- score:  有序量表，返回期望值 + 等级分布

实现：不做生成，把每个选项写成 state 后的续写，比较序列 logprob
（softmax 归一化）。全部选项拼一个 batch，一次前向完成。
概率是 logprob 相对值经 softmax 的结果——同题选项间可比，
跨题不可比；noul 的 P(yes) 即两选项 softmax，属相对校准。

Read-or-Think 门控（System Switch, arXiv:2610.09683 配方）：
decide(auto_think=True) 先走零 token 直读（Read），以校准后置信度
（温度缩放后的 max prob）为门控信号，低于 gate_threshold 才升级到
Think 路径（think_probs 的 rationale 读出）。门控信号的挑选与阈值
标定（按 AUROC 而非 accuracy、离线约最低 30% 升级）见
mfschat.eval.gate；gate_threshold 默认 0.9，与 rlcd2 训练门限
同一配置（mfschat.data.rewards.rlcd2.RLCD2_GATE_THRESHOLD），
也可写进模型目录 calibration.json 覆盖。
"""

from __future__ import annotations

import math
from typing import Any


def softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def gate_signals(probs: list[float]) -> dict[str, float]:
    """门控候选信号（均为置信度方向：越大越自信）。

    - max_prob：最大选项概率（默认门控信号）
    - margin：top1 - top2
    - neg_entropy：1 - H(p)/log K（归一化负熵）
    哪个信号最能预测直读错误由 AUROC 离线评估决定（eval.gate），
    不按 accuracy 拍脑袋选。
    """
    if not probs:
        return {"max_prob": 0.0, "margin": 0.0, "neg_entropy": 0.0}
    top = sorted(probs, reverse=True)
    margin = top[0] - top[1] if len(top) > 1 else top[0]
    if len(probs) > 1:
        h = -sum(p * math.log(p) for p in probs if p > 0)
        neg_ent = 1.0 - h / math.log(len(probs))
    else:
        neg_ent = 1.0
    return {"max_prob": top[0], "margin": margin, "neg_entropy": neg_ent}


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
        gate_threshold: float | None = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from mfschat.data.rewards.rlcd2 import RLCD2_GATE_THRESHOLD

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
        # Read-or-Think 门控阈值：显式参数 > calibration.json > 默认
        # （与 rlcd2 训练门限同一配置，默认 0.9）
        self.gate_threshold = float(gate_threshold) if gate_threshold is not None else None
        cal = None
        if temperature is None or self.gate_threshold is None:
            import json
            import os

            cal_path = os.path.join(model_path, "calibration.json")
            if os.path.isfile(cal_path):
                try:
                    cal = json.load(open(cal_path, encoding="utf-8"))
                except Exception:
                    cal = None
        if temperature is not None:
            self.temperature = float(temperature)
        elif cal is not None:
            self.temperature = float(cal.get("temperature", 1.0))
        if self.gate_threshold is None:
            self.gate_threshold = (
                float(cal["gate_threshold"])
                if cal is not None and "gate_threshold" in cal
                else float(RLCD2_GATE_THRESHOLD)
            )

    @classmethod
    def from_model_tokenizer(
        cls, model, tokenizer, temperature: float = 1.0, gate_threshold: float | None = None
    ) -> Decider:
        """用已加载的 model/tokenizer 构造（serve API 复用引擎权重，避免重载）。"""
        import torch

        from mfschat.data.rewards.rlcd2 import RLCD2_GATE_THRESHOLD

        obj = cls.__new__(cls)
        obj._torch = torch
        obj.model = model
        obj.tokenizer = tokenizer
        obj.temperature = float(temperature)
        obj.gate_threshold = (
            float(gate_threshold) if gate_threshold is not None else float(RLCD2_GATE_THRESHOLD)
        )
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
        auto_think: bool = False,
        gate_threshold: float | None = None,
    ) -> dict[str, Any]:
        """state: 上下文文本；questions: [{name, type, options?|scale?, prompt?}]。

        context 构造：state + question.prompt（默认 "\\n{name}: "）+ 选项续写。

        路径选择（三选一，逐题独立）：
        - think=True：全部走 Think（rationale 读出）；
        - auto_think=True：Read-or-Think 门控——先直读，校准置信度
          （gate_signals 的 max_prob）< gate_threshold 才升级 Think，
          结果带 path / gate_confidence / gate_threshold 供审计；
        - 默认：全部直读（零 token）。
        gate_threshold 缺省用 self.gate_threshold（构造时解析，默认 0.9）。
        """
        results: dict[str, Any] = {}
        thr = float(gate_threshold) if gate_threshold is not None else self.gate_threshold
        for q in questions:
            name = q["name"]
            qtype = q.get("type", "choice")
            suffix = q.get("prompt", f"\n{name}: ")
            context = state + suffix
            if qtype == "choice":
                options = [str(o) for o in q["options"]]
            elif qtype == "noul":
                options = [str(q.get("yes", " Yes")), str(q.get("no", " No"))]
            elif qtype == "score":
                scale = q.get("scale", [1, 2, 3, 4, 5])
                options = [f" {v}" for v in scale]
            else:
                raise ValueError(f"未知 question type: {qtype!r}（choice/noul/score）")
            # ---- 路径选择：直读 -> （门控） -> 按需升级 Think
            rationale: str | None = None
            path = "read"
            confidence: float | None = None
            if think:
                probs, rationale = self.think_probs(context, options, think_max_tokens)
                path = "think"
            else:
                probs = softmax(self.option_logprobs(context, options))
                if auto_think:
                    confidence = gate_signals(probs)["max_prob"]
                    if confidence < thr:
                        probs, rationale = self.think_probs(context, options, think_max_tokens)
                        path = "think"
            # ---- 按题型组装结果（probs 来自最终选定路径）
            if qtype == "choice":
                best = max(range(len(options)), key=lambda i: probs[i])
                results[name] = {
                    "type": "choice",
                    "selected": options[best],
                    "index": best,
                    "probs": dict(zip(options, probs, strict=True)),
                }
            elif qtype == "noul":
                results[name] = {
                    "type": "noul",
                    "answer": bool(probs[0] >= 0.5),
                    "p_yes": probs[0],
                }
            else:  # score
                expected = sum(p * float(v) for p, v in zip(probs, scale, strict=True))
                results[name] = {
                    "type": "score",
                    "value": expected,
                    "distribution": {str(v): p for v, p in zip(scale, probs, strict=True)},
                }
            if rationale is not None:
                results[name]["rationale"] = rationale
            if auto_think:
                results[name]["path"] = path
                results[name]["gate_confidence"] = confidence
                results[name]["gate_threshold"] = thr
        return results
