"""训练页面：Gradio 四 tab（train / eval / infer / export）.

- train：表单字段名 == 训练配置 key；"生成命令"预览 `mfschat train --config ...`；
  "开始训练"落 YAML 到 outputs/webui/ 并子进程启动。
- infer：调 serve.engines 做对话演示。
- export：merge-lora / 量化表单，调 mfschat.export。
- eval：调 mfschat.eval（本地问答集 / lm-eval）。
gradio 懒导入：未安装时 launch_ui() 报安装指引。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from typing import Any

WEBUI_OUT = os.path.join("outputs", "webui")

_engine_cache: dict[str, Any] = {}


def _get_engine(model_path: str, backend: str):
    from ..serve.engines import get_engine

    key = f"{backend}::{model_path}"
    if key not in _engine_cache:
        _engine_cache[key] = get_engine(backend, model_path)
    return _engine_cache[key]


def _build_train_config(
    stage: str,
    model_name_or_path: str,
    data_files: str,
    lora_rank: int,
    lora_alpha: int,
    learning_rate: float,
    num_train_epochs: float,
    per_device_train_batch_size: int,
    deepspeed: str,
    output_dir: str,
) -> dict[str, Any]:
    files = [p.strip() for p in (data_files or "").replace("\n", ",").split(",") if p.strip()]
    # runner 期望嵌套段（model/data/lora/train）；"lora" 是 sft 的 UI 别名
    real_stage = "sft" if stage == "lora" else stage
    cfg: dict[str, Any] = {
        "stage": real_stage,
        "model": {"model_name_or_path": model_name_or_path.strip()},
        "data": {"data_files": files},
        "lora": {
            "finetuning_type": "lora" if stage == "lora" else "full",
            "lora_rank": int(lora_rank),
            "lora_alpha": int(lora_alpha),
        },
        "train": {
            "lr": float(learning_rate),
            "epochs": float(num_train_epochs),
            "batch_size": int(per_device_train_batch_size),
            "output_dir": output_dir.strip() or "outputs",
        },
    }
    if deepspeed and deepspeed.strip():
        cfg["train"]["deepspeed_config"] = deepspeed.strip()
    return cfg


def _save_train_config(cfg: dict[str, Any]) -> str:
    import yaml

    os.makedirs(WEBUI_OUT, exist_ok=True)
    path = os.path.join(WEBUI_OUT, f"train_{time.strftime('%Y%m%d_%H%M%S')}.yaml")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return path


def _train_command(cfg_path: str) -> str:
    return f"mfschat train --config {cfg_path}"


def launch_ui(
    server_name: str = "0.0.0.0", server_port: int = 7860, share: bool = False, **kwargs: Any
) -> None:
    """启动 Gradio 训练页面（阻塞）。缺 gradio 时报安装指引."""
    try:
        import gradio as gr
    except ImportError as e:
        raise RuntimeError(
            f"训练页面需要 gradio，请执行：pip install 'mfschat[webui]'，原始错误：{e}"
        ) from e

    # ---------------- train tab ----------------
    def on_preview_cmd(
        stage,
        model_name_or_path,
        data_files,
        lora_rank,
        lora_alpha,
        learning_rate,
        num_train_epochs,
        batch_size,
        deepspeed,
        output_dir,
    ):
        cfg = _build_train_config(
            stage,
            model_name_or_path,
            data_files,
            lora_rank,
            lora_alpha,
            learning_rate,
            num_train_epochs,
            batch_size,
            deepspeed,
            output_dir,
        )
        path = _save_train_config(cfg)
        return f"$ {_train_command(path)}\n# 配置已保存：{path}"

    def on_start_train(
        stage,
        model_name_or_path,
        data_files,
        lora_rank,
        lora_alpha,
        learning_rate,
        num_train_epochs,
        batch_size,
        deepspeed,
        output_dir,
    ):
        cfg = _build_train_config(
            stage,
            model_name_or_path,
            data_files,
            lora_rank,
            lora_alpha,
            learning_rate,
            num_train_epochs,
            batch_size,
            deepspeed,
            output_dir,
        )
        if not cfg["model_name_or_path"]:
            return "❌ 请填写 model_name_or_path"
        if not cfg["data_files"]:
            return "❌ 请填写 data_files"
        path = _save_train_config(cfg)
        mfschat_bin = shutil.which("mfschat")
        if mfschat_bin is None:
            return (
                f"❌ 未找到 mfschat 命令（配置已保存：{path}）\n"
                "请先 pip install -e . 安装后再点开始训练"
            )
        cmd = [mfschat_bin, "train", "--config", path]
        log_path = path.replace(".yaml", ".log")
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True
            )
        return f"🚀 训练已启动（pid={proc.pid}）\n命令：{' '.join(cmd)}\n日志：{log_path}"

    # ---------------- infer tab ----------------
    def on_load_engine(model_path, backend):
        if not model_path.strip():
            return "❌ 请填写模型路径"
        try:
            eng = _get_engine(model_path.strip(), backend)
            return f"✅ 引擎就绪：{eng.backend.value} / {model_path.strip()}"
        except Exception as e:
            return f"❌ 加载失败：{e}"

    def on_chat(message, history, model_path, backend):
        try:
            eng = _get_engine(model_path.strip(), backend)
        except Exception as e:
            history = history + [(message, f"❌ 引擎未加载：{e}")]
            return "", history
        messages = []
        for u, a in history:
            messages += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        messages.append({"role": "user", "content": message})
        try:
            reply = eng.chat(messages)
        except Exception as e:
            reply = f"❌ 推理失败：{e}"
        return "", history + [(message, reply)]

    # ---------------- export tab ----------------
    def on_export(method, base_model, adapter_path, output, quantization):
        from ..export import export_gguf, merge_lora, quantize

        try:
            if method == "merge-lora":
                out = merge_lora(base_model.strip(), adapter_path.strip(), output.strip())
            elif method == "gguf":
                out = export_gguf(
                    base_model.strip(),
                    output.strip(),
                    quantization=quantization,
                    adapter_path=adapter_path.strip() or None,
                )
            else:
                out = quantize(method, base_model.strip(), output.strip())
            return f"✅ 导出完成：{out}"
        except Exception as e:
            return f"❌ 导出失败：{e}"

    # ---------------- eval tab ----------------
    def on_eval(model_path, backend, data_path, output_path, limit):
        from ..eval.runner import run_eval, summarize_eval

        try:
            out = run_eval(
                data_path.strip(),
                output_path.strip(),
                model_path=model_path.strip(),
                backend=backend,
                limit=int(limit),
            )
            s = summarize_eval(out)
            if s["accuracy"] is not None:
                acc = f"，准确率 {s['accuracy']:.2%}（{s['n_scored']}/{s['n']}）"
            else:
                acc = ""
            return f"✅ 评测完成：{out}{acc}"
        except Exception as e:
            return f"❌ 评测失败：{e}"

    def on_lm_eval(tasks, model_args):
        from ..eval.runner import run_lm_eval

        try:
            res = run_lm_eval(tasks.strip(), model_args=model_args.strip())
            return f"✅ lm-eval 完成：{list(res.get('results', {}).keys())}"
        except Exception as e:
            return f"❌ lm-eval 失败：{e}"

    def on_lighteval(tasks, model_path, ev_model_path, max_samples):
        from ..eval.runner import run_lighteval

        mp = (model_path or "").strip() or (ev_model_path or "").strip()
        if not mp:
            return "❌ 请填写模型路径"
        try:
            res = run_lighteval(
                tasks.strip(),
                mp,
                max_samples=int(max_samples) if max_samples else None,
            )
            lines = [f"{t}: {v}" for t, v in res.items()]
            return "✅ LightEval 完成：\n" + "\n".join(lines)
        except Exception as e:
            return f"❌ LightEval 失败：{e}"

    with gr.Blocks(title="mfschat 训练平台") as demo:
        gr.Markdown(
            "# mfschat 训练平台\nSFT / DPO / GRPO / 蒸馏 / 向量 / 决策 训练 · 推理 · 导出 · 评测"
        )

        with gr.Tab("train 训练"):
            stage = gr.Dropdown(
                [
                    "sft",
                    "lora",
                    "dpo",
                    "grpo",
                    "rloo",
                    "kto",
                    "opd",
                    "mopd",
                    "orpo",
                    "simpo",
                    "embed",
                    "embed_mm",
                    "decision",
                    "rm",
                    "pt",
                ],
                value="lora",
                label="stage",
            )
            model_name_or_path = gr.Textbox(
                label="model_name_or_path", placeholder="Qwen/Qwen2.5-7B-Instruct 或本地路径"
            )
            data_files = gr.Textbox(
                label="data_files（逗号分隔）", placeholder="data/train.jsonl, data/extra.jsonl"
            )
            with gr.Row():
                lora_rank = gr.Number(value=16, label="lora_rank", precision=0)
                lora_alpha = gr.Number(value=32, label="lora_alpha", precision=0)
                learning_rate = gr.Number(value=2e-4, label="lr")
            with gr.Row():
                num_train_epochs = gr.Number(value=3, label="num_train_epochs")
                batch_size = gr.Number(value=4, label="per_device_train_batch_size", precision=0)
                output_dir = gr.Textbox(value="outputs", label="output_dir")
            deepspeed = gr.Textbox(
                label="deepspeed（可选，json 路径）", placeholder="configs/deepspeed_zero2.json"
            )
            cmd_out = gr.Textbox(label="命令预览 / 状态", lines=6)
            with gr.Row():
                btn_preview = gr.Button("生成命令")
                btn_train = gr.Button("开始训练", variant="primary")
            train_inputs = [
                stage,
                model_name_or_path,
                data_files,
                lora_rank,
                lora_alpha,
                learning_rate,
                num_train_epochs,
                batch_size,
                deepspeed,
                output_dir,
            ]
            btn_preview.click(on_preview_cmd, inputs=train_inputs, outputs=cmd_out)
            btn_train.click(on_start_train, inputs=train_inputs, outputs=cmd_out)

        with gr.Tab("infer 推理"):
            with gr.Row():
                inf_model = gr.Textbox(label="模型路径", placeholder="Qwen/Qwen2.5-7B-Instruct")
                inf_backend = gr.Dropdown(
                    ["huggingface", "vllm", "sglang"], value="huggingface", label="backend"
                )
                btn_load = gr.Button("加载引擎")
            inf_status = gr.Textbox(label="状态")
            chatbot = gr.Chatbot(label="对话", height=420)
            msg = gr.Textbox(label="输入", placeholder="回车发送")
            btn_clear = gr.Button("清空")
            btn_load.click(on_load_engine, inputs=[inf_model, inf_backend], outputs=inf_status)
            msg.submit(
                on_chat, inputs=[msg, chatbot, inf_model, inf_backend], outputs=[msg, chatbot]
            )
            btn_clear.click(list, outputs=chatbot)

        with gr.Tab("export 导出"):
            exp_method = gr.Dropdown(
                ["merge-lora", "bnb-4bit", "awq", "gptq", "gguf"],
                value="merge-lora",
                label="导出方式",
            )
            exp_base = gr.Textbox(label="base_model（路径/HF ID）")
            exp_adapter = gr.Textbox(label="adapter_path（仅 merge-lora/gguf 用）")
            exp_out = gr.Textbox(label="输出路径（目录或 .gguf 文件）")
            exp_quant = gr.Dropdown(
                ["Q8_0", "Q4_K_M", "Q5_K_M", "Q6_K"], value="Q8_0", label="GGUF 量化（仅 gguf 用）"
            )
            btn_export = gr.Button("开始导出", variant="primary")
            exp_status = gr.Textbox(label="状态", lines=8)
            btn_export.click(
                on_export,
                inputs=[exp_method, exp_base, exp_adapter, exp_out, exp_quant],
                outputs=exp_status,
            )

        with gr.Tab("eval 评测"):
            ev_model = gr.Textbox(label="模型路径")
            ev_backend = gr.Dropdown(
                ["huggingface", "vllm", "sglang"], value="huggingface", label="backend"
            )
            ev_data = gr.Textbox(label="问答集（jsonl，每行 prompt/messages）")
            ev_out = gr.Textbox(label="结果输出（jsonl）", value="outputs/eval_result.jsonl")
            ev_limit = gr.Number(value=50, label="limit", precision=0)
            btn_eval = gr.Button("开始评测", variant="primary")
            ev_status = gr.Textbox(label="状态", lines=6)
            btn_eval.click(
                on_eval, inputs=[ev_model, ev_backend, ev_data, ev_out, ev_limit], outputs=ev_status
            )
            gr.Markdown("### lm-eval 标准评测")
            lm_tasks = gr.Textbox(label="tasks（逗号分隔）", value="mmlu")
            lm_args = gr.Textbox(
                label="model_args", placeholder="pretrained=Qwen/Qwen2.5-7B-Instruct"
            )
            btn_lm = gr.Button("跑 lm-eval")
            lm_status = gr.Textbox(label="状态", lines=6)
            btn_lm.click(on_lm_eval, inputs=[lm_tasks, lm_args], outputs=lm_status)
            gr.Markdown("### LightEval 标准评测")
            le_tasks = gr.Textbox(
                label="tasks", value="lighteval|mmlu|0|0", placeholder="lighteval|mmlu|0|0"
            )
            le_model = gr.Textbox(label="模型路径（默认用上方 eval 模型）", placeholder="")
            le_max = gr.Number(value=0, label="max_samples（0=全量）", precision=0)
            btn_le = gr.Button("跑 LightEval")
            le_status = gr.Textbox(label="状态", lines=8)
            btn_le.click(
                on_lighteval, inputs=[le_tasks, le_model, ev_model, le_max], outputs=le_status
            )

    demo.launch(server_name=server_name, server_port=server_port, share=share, **kwargs)
