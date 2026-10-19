"""评测入口.

三条路：
1. run_eval：本地 jsonl 问答集打分——调 serve engine 逐条生成，结果写 jsonl。
   每行输入：{"prompt": "..."} 或 {"messages": [...]}，可选 "reference"。
   每行输出：原字段 + {"prediction": "..."}。
2. run_lm_eval：lm-eval 集成（懒导入），跑标准 benchmark（如 mmlu/ceval）。
3. run_lighteval：LightEval 集成（懒导入，lighteval>=0.8），
   HF 官方新评测框架，支持自定义任务目录与 accelerate 并行。
"""

from __future__ import annotations

import json
import os
import time
from typing import Any


def _load_jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _normalize(text: str) -> str:
    import re

    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(".,;:!?")


def score_prediction(prediction: str, reference: str, mode: str = "contains") -> float:
    """单条打分：exact / contains / normalized_exact，返回 0/1."""
    pred, ref = prediction or "", reference or ""
    if mode == "exact":
        return 1.0 if pred.strip() == ref.strip() else 0.0
    if mode == "normalized_exact":
        return 1.0 if _normalize(pred) == _normalize(ref) else 0.0
    # contains（默认）：reference 被包含在 prediction 中即算对
    return 1.0 if _normalize(ref) and _normalize(ref) in _normalize(pred) else 0.0


def summarize_eval(output_path: str) -> dict[str, Any]:
    """读取 run_eval 产物，汇总准确率."""
    rows = _load_jsonl(output_path)
    scored = [r for r in rows if "score" in r]
    acc = sum(r["score"] for r in scored) / len(scored) if scored else None
    return {"n": len(rows), "n_scored": len(scored), "accuracy": acc}


def run_eval(
    data_path: str,
    output_path: str,
    model_path: str | None = None,
    engine: Any = None,
    backend: str = "huggingface",
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    limit: int | None = None,
    score_mode: str = "contains",
    **engine_kwargs: Any,
) -> str:
    """本地问答集评测。engine 与 (model_path, backend) 二选一传入.

    返回 output_path（jsonl，每行含 prediction）。
    """
    if engine is None:
        if not model_path:
            raise ValueError("engine 和 model_path 至少传一个")
        from ..serve.engines import get_engine

        engine = get_engine(backend, model_path, **engine_kwargs)

    rows = _load_jsonl(data_path)
    if limit is not None:
        rows = rows[:limit]
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    t0 = time.time()
    with open(output_path, "w", encoding="utf-8") as out:
        for i, row in enumerate(rows):
            if "messages" in row:
                pred = engine.chat(
                    row["messages"], max_new_tokens=max_new_tokens, temperature=temperature
                )
            else:
                pred = engine.generate(
                    row.get("prompt", ""), max_new_tokens=max_new_tokens, temperature=temperature
                )
            row["prediction"] = pred
            if row.get("reference") is not None:
                row["score"] = score_prediction(pred, str(row["reference"]), score_mode)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (i + 1) % 10 == 0:
                print(f"[mfschat] eval {i + 1}/{len(rows)} ...")
    dt = time.time() - t0
    summary = summarize_eval(output_path)
    print(f"[mfschat] eval done: {len(rows)} samples in {dt:.1f}s -> {output_path}")
    if summary["accuracy"] is not None:
        print(
            f"[mfschat] eval accuracy ({score_mode}): "
            f"{summary['accuracy']:.4f} ({summary['n_scored']}/{summary['n']} scored)"
        )
    return output_path


def run_lm_eval(
    tasks: str | list[str],
    model: str = "hf",
    model_args: str = "",
    **kwargs: Any,
) -> dict[str, Any]:
    """lm-eval 标准评测（懒导入）.

    示例：run_lm_eval("mmlu", model_args="pretrained=Qwen/Qwen2.5-7B-Instruct")
    缺 lm-eval 时报安装指引：pip install 'mfschat[eval]'。
    """
    try:
        import lm_eval
    except ImportError as e:
        raise RuntimeError(
            f"lm-eval 评测需要 lm-eval 库，请执行：pip install 'mfschat[eval]'，原始错误：{e}"
        ) from e

    if isinstance(tasks, str):
        tasks = [t.strip() for t in tasks.split(",") if t.strip()]
    results = lm_eval.simple_evaluate(model=model, model_args=model_args, tasks=tasks, **kwargs)
    summary = results.get("results", {})
    print("[mfschat] lm-eval results:")
    for task, scores in summary.items():
        main = {
            k: round(v, 4)
            for k, v in scores.items()
            if isinstance(v, (int, float)) and not k.endswith("_stderr")
        }
        print(f"  {task}: {main}")
    return results


def run_lighteval(
    tasks: str,
    model_path: str,
    output_dir: str = "lighteval_results",
    batch_size: int | None = None,
    max_samples: int | None = None,
    custom_tasks: str | None = None,
    dtype: str = "bfloat16",
    trust_remote_code: bool = True,
) -> dict[str, Any]:
    """LightEval 标准评测（懒导入，lighteval 0.13 实测 API）.

    :param tasks: LightEval 任务串，如 "lighteval|mmlu|0|0"，多任务用逗号分隔。
    :param model_path: 模型路径或 HF id。
    :param output_dir: 结果输出目录。
    :param max_samples: 每任务最多样本（冒烟用）。
    :param custom_tasks: 自定义任务目录（LightEval 自定义任务）。
    :return: pipeline.final_dict（任务 -> 指标）。
    """
    try:
        from lighteval.logging.evaluation_tracker import EvaluationTracker
        from lighteval.models.transformers.transformers_model import (
            TransformersModelConfig,
        )
        from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters
    except ImportError as e:
        raise ImportError(
            f"LightEval 评测需要 lighteval：pip install 'mfschat[lighteval]'，原始错误：{e}"
        ) from e

    tracker = EvaluationTracker(output_dir=output_dir, save_details=True)
    pipeline = Pipeline(
        tasks=tasks,
        pipeline_parameters=PipelineParameters(
            launcher_type=ParallelismManager.ACCELERATE,
            max_samples=max_samples,
            custom_tasks_directory=custom_tasks,
        ),
        evaluation_tracker=tracker,
        model_config=TransformersModelConfig(
            model_name=model_path,
            dtype=dtype,
            batch_size=batch_size,
            trust_remote_code=trust_remote_code,
        ),
    )
    pipeline.evaluate()
    pipeline.save_and_push_results()
    final = pipeline.final_dict or {}
    print("[mfschat] lighteval results:")
    for task, scores in final.items():
        if isinstance(scores, dict):
            main = {k: round(v, 4) for k, v in scores.items() if isinstance(v, (int, float))}
            print(f"  {task}: {main}")
    return final
