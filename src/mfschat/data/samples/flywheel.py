"""数据飞轮：eval badcase 回流训练（samples 层）。

闭环：run_eval 产物（jsonl，每行含 prediction/score/reference）
  -> collect_badcases() 挑出低分样本
  -> 转成 sharegpt 训练格式写回数据文件
  -> 下一轮训练 ingest。

只做"样本管理"层的事：筛选 + 格式转换 + 去重，不碰 reward 计算。
"""

from __future__ import annotations

import json
import os
from typing import Any


def _load_jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def collect_badcases(
    eval_path: str,
    out_path: str,
    threshold: float = 1.0,
    min_score: float | None = None,
    keep_prediction: bool = True,
) -> dict[str, Any]:
    """从 eval 产物收集 badcase，写成 sharegpt 格式的 jsonl。

    :param eval_path: run_eval 的输出 jsonl。
    :param out_path: 回流数据输出路径（jsonl，sharegpt 格式）。
    :param threshold: score < threshold 的样本视为 badcase（默认 1.0 即全错才回流；
        contains 打分下 0/1 二值，0 即答错）。
    :param min_score: 兼容旧参数名（与 threshold 二选一）。
    :param keep_prediction: 是否在 meta 里保留模型的错误 prediction（供人工复核）。
    :return: {"n_eval":..., "n_badcase":..., "out_path":...}。
    """
    if min_score is not None:
        threshold = min_score
    rows = _load_jsonl(eval_path)
    bad = [r for r in rows if "score" in r and r["score"] < threshold]

    out_rows: list[dict[str, Any]] = []
    for r in bad:
        if "messages" in r and isinstance(r["messages"], list):
            messages = [dict(m) for m in r["messages"]]
        else:
            messages = [{"role": "user", "content": str(r.get("prompt", ""))}]
        # 参考答案作为 assistant 回复；若原 messages 已含 assistant 回复则不动
        has_assistant = any(m.get("role") == "assistant" for m in messages)
        if not has_assistant and r.get("reference") is not None:
            messages.append({"role": "assistant", "content": str(r["reference"])})
        out_rows.append(
            {
                "messages": messages,
                "meta": {
                    "source": "flywheel",
                    "eval_path": os.path.basename(eval_path),
                    "score": r.get("score"),
                    **({"wrong_prediction": r.get("prediction")} if keep_prediction else {}),
                },
            }
        )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"n_eval": len(rows), "n_badcase": len(out_rows), "out_path": out_path}


def dedup_against(records: list[dict], existing_paths: list[str]) -> list[dict]:
    """按 user 首问文本去重：去掉已在 existing_paths 里出现过的样本。"""
    seen: set[str] = set()
    for p in existing_paths:
        if not os.path.isfile(p):
            continue
        for r in _load_jsonl(p):
            seen.add(_first_user_text(r))
    return [r for r in records if _first_user_text(r) not in seen]


def _first_user_text(row: dict) -> str:
    msgs = row.get("messages") or []
    for m in msgs:
        if m.get("role") == "user":
            c = m.get("content", "")
            return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
    return json.dumps(row, ensure_ascii=False, sort_keys=True)
