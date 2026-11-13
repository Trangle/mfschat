"""mfschat 统一命令行入口."""

from __future__ import annotations

import typer
from rich.console import Console

app = typer.Typer(name="mfschat", help="LLM 训练/微调/部署一体化平台", no_args_is_help=True)
console = Console()


@app.command()
def train(
    config: str = typer.Option(..., "--config", "-c", help="训练 YAML 配置文件"),
    stage: str = typer.Option(None, help="覆盖配置中的 stage（sft/dpo/grpo/rm/pt/kto）"),
):
    """启动训练：mfschat train --config examples/sft_lora.yaml"""
    from mfschat.train.runner import build_stage_config, load_yaml_config
    from mfschat.train.stages.base import run_stage

    cfg = load_yaml_config(config)
    if stage:
        cfg["stage"] = stage
    run_stage(build_stage_config(cfg))
    console.print("[green]训练任务已提交[/green]")


@app.command()
def serve(
    model: str = typer.Option(..., "--model", "-m", help="模型路径或 HF id"),
    backend: str = typer.Option("huggingface", help="huggingface | vllm | sglang"),
    host: str = typer.Option("0.0.0.0", help="监听地址"),
    port: int = typer.Option(8000, help="端口"),
    tensor_parallel: int = typer.Option(1, "--tp", help="张量并行度（vllm/sglang）"),
):
    """启动 OpenAI 兼容 API 服务：mfschat serve -m <path> --backend vllm"""
    from mfschat.serve.launch import launch_server

    launch_server(
        model_path=model,
        backend=backend,
        host=host,
        port=port,
        tensor_parallel_size=tensor_parallel,
    )


@app.command()
def webui(
    host: str = typer.Option("0.0.0.0", help="监听地址"),
    port: int = typer.Option(7860, help="端口"),
    share: bool = typer.Option(False, help="Gradio 公网分享"),
):
    """启动训练页面：mfschat webui"""
    from mfschat.webui.app import launch_ui

    launch_ui(server_name=host, server_port=port, share=share)


@app.command()
def evaluate(
    model: str = typer.Option(..., "--model", "-m", help="模型路径或 HF id"),
    dataset: str = typer.Option(..., "--dataset", "-d", help="评测 jsonl 文件"),
    output: str = typer.Option("eval_results.jsonl", "--output", "-o", help="结果输出"),
    backend: str = typer.Option("huggingface", help="huggingface | vllm | sglang"),
):
    """评测：mfschat evaluate -m <path> -d qa.jsonl"""
    from mfschat.eval.runner import run_eval

    run_eval(dataset, output, model_path=model, backend=backend)
    console.print(f"[green]评测完成，结果写入 {output}[/green]")


@app.command()
def infer(
    model: str = typer.Option(..., "--model", "-m", help="模型路径或 HF id"),
    dataset: str = typer.Option(..., "--dataset", "-d", help="prompts jsonl"),
    output: str = typer.Option("predictions.jsonl", "--output", "-o", help="输出 jsonl"),
    backend: str = typer.Option("huggingface", help="huggingface | vllm | sglang"),
    max_new_tokens: int = typer.Option(256, help="最大生成 token"),
    temperature: float = typer.Option(0.0, help="采样温度"),
    limit: int = typer.Option(None, help="只跑前 N 条"),
):
    """离线批量推理：mfschat infer -m <path> -d prompts.jsonl -o preds.jsonl

    输出与 evaluate 同格式（prompt/prediction[/reference]），可直接接
    evaluate 打分或 data flywheel 回流。
    """
    from mfschat.eval.runner import run_eval

    run_eval(
        dataset,
        output,
        model_path=model,
        backend=backend,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        limit=limit,
    )
    console.print(f"[green]推理完成，结果写入 {output}[/green]")


data_app = typer.Typer(help="数据层工具", no_args_is_help=True)
app.add_typer(data_app, name="data")


@data_app.command("inspect")
def data_inspect(
    path: str = typer.Argument(..., help="数据文件（json/jsonl）"),
    format: str = typer.Option(None, "--format", "-f", help="强制指定格式"),
    workflow: str = typer.Option(None, "--workflow", help="ReTrace 路由工作流 JSON"),
    limit: int = typer.Option(3, help="打印样本数"),
):
    """检查数据文件：格式识别、样本统计、模态分布"""
    from pathlib import Path

    from mfschat.data.formats import load_file
    from mfschat.data.samples.manifest import DatasetManifest
    from mfschat.data.samples.store import SampleStore

    samples = load_file(path, format=format, workflow=workflow)
    store = SampleStore(Path(path).stem)
    store.ingest(samples, source=path)
    manifest = DatasetManifest.build(Path(path).stem, store)
    console.print(manifest.to_yaml())
    for s in samples[:limit]:
        msgs = [(m.role.value, m.text_only()[:80]) for m in s.messages]
        console.print(msgs)


retrace_app = typer.Typer(help="ReTrace 轨迹编译与路由", no_args_is_help=True)
app.add_typer(retrace_app, name="retrace")


@retrace_app.command("compile")
def retrace_compile(
    traces: str = typer.Argument(..., help="轨迹 JSONL（每步带 when+because）"),
    output: str = typer.Option(..., "--output", "-o", help="输出工作流 JSON"),
    name: str = typer.Option("retrace-workflow", help="工作流名"),
    version: str = typer.Option("1.0.0", help="工作流版本"),
    min_support: int = typer.Option(2, help="规则最小轨迹支持数"),
):
    """把带理由的运行轨迹编译成确定性工作流 JSON"""
    from mfschat.retrace import compile_traces, load_traces

    wf = compile_traces(load_traces(traces), name=name, version=version,
                        min_support=min_support)
    wf.save(output)
    console.print(
        f"[green]已编译[/green] {len(wf.rules)} 条规则、"
        f"{len(wf.unproven)} 条未达支持度、失败步 {wf.failed_steps}，写入 {output}")


@retrace_app.command("route")
def retrace_route(
    path: str = typer.Argument(..., help="数据文件（json/jsonl）"),
    workflow: str = typer.Option(..., "--workflow", "-w", help="工作流 JSON"),
):
    """查编译工作流对某数据文件的格式路由（未命中回退启发式嗅探）"""
    from mfschat.data.formats import detect_format
    from mfschat.retrace import Workflow
    from mfschat.retrace.data_router import route_format

    wf = Workflow.load(workflow)
    routed = route_format(path, wf)
    if routed is not None:
        console.print(f"[green]编译规则路由[/green] {routed}")
    else:
        from mfschat.retrace.data_router import _first_object

        try:
            fallback = detect_format(_first_object(path))
        except ValueError:
            console.print("[yellow]未命中编译规则[/yellow]，且回退嗅探也无法识别该文件格式")
            return
        console.print(f"[yellow]未命中编译规则[/yellow]，回退嗅探：{fallback}")


@data_app.command("flywheel")
def data_flywheel(
    eval_path: str = typer.Option(..., "--eval", "-e", help="run_eval 产物 jsonl"),
    output: str = typer.Option(..., "--output", "-o", help="回流数据输出 jsonl"),
    threshold: float = typer.Option(1.0, help="score < threshold 视为 badcase"),
    dedup: str = typer.Option(None, help="去重参照的已有训练数据文件（逗号分隔）"),
):
    """数据飞轮：eval badcase 回流训练数据"""
    import json

    from mfschat.data.samples.flywheel import collect_badcases, dedup_against

    info = collect_badcases(eval_path, output, threshold=threshold)
    if dedup:
        rows = [json.loads(line) for line in open(output, encoding="utf-8") if line.strip()]
        kept = dedup_against(rows, [p.strip() for p in dedup.split(",")])
        with open(output, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        info["n_deduped"] = len(rows) - len(kept)
        info["n_badcase"] = len(kept)
    console.print(f"[green]飞轮回流完成：{info}[/green]")


@data_app.command("rlcd")
def data_rlcd(
    model: str = typer.Option(..., "--model", "-m", help="生成用模型（基座/待对齐模型）"),
    input: str = typer.Option(..., "--input", "-i", help="prompts jsonl（{prompt}）"),
    output: str = typer.Option(..., "--output", "-o", help="偏好对输出 jsonl"),
    positive: str = typer.Option(
        "你是一个乐于助人、无害且诚实的助手。",
        "--positive",
        help="正向方向指令（鼓励目标属性）",
    ),
    negative: str = typer.Option(
        "你是一个冷漠、刻薄且不负责任的助手。",
        "--negative",
        help="负向方向指令（鼓励相反属性）",
    ),
    max_new_tokens: int = typer.Option(256, help="每条生成上限"),
):
    """RLCD 对比蒸馏：正负方向提示各生成一条，自动构造 DPO 偏好对"""
    import json

    from mfschat.data.samples.rlcd import generate_rlcd_pairs
    from mfschat.serve.engines import HFEngine

    records = [json.loads(line) for line in open(input, encoding="utf-8") if line.strip()]
    engine = HFEngine(model)
    pairs = generate_rlcd_pairs(
        records,
        lambda p: engine.generate(p, max_new_tokens=max_new_tokens, temperature=0.7),
        positive,
        negative,
    )
    with open(output, "w", encoding="utf-8") as f:
        for r in pairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = len(pairs)
    console.print(f"[green]RLCD 偏好对生成完成：{len(records)} prompts -> {n} pairs[/green]")


export_app = typer.Typer(help="模型导出工具", no_args_is_help=True)
app.add_typer(export_app, name="export")


@export_app.command("merge-lora")
def export_merge_lora(
    base: str = typer.Option(..., "--base", help="基座模型路径"),
    adapter: str = typer.Option(..., "--adapter", help="LoRA adapter 路径"),
    output: str = typer.Option(..., "--output", "-o", help="输出路径"),
):
    """合并 LoRA 权重到基座模型"""
    from mfschat.export.merge import merge_lora

    merge_lora(base, adapter, output)
    console.print(f"[green]已合并保存到 {output}[/green]")


@export_app.command("gguf")
def export_gguf(
    model: str = typer.Option(..., "--model", "-m", help="HF 模型路径"),
    output: str = typer.Option(..., "--output", "-o", help="输出 gguf 文件"),
    quant: str = typer.Option("q8_0", help="量化类型"),
):
    """导出 GGUF（llama.cpp / Ollama 本地部署用）"""
    from mfschat.export.gguf import export_gguf as _export

    _export(model, output, quant=quant)
    console.print(f"[green]GGUF 已导出到 {output}[/green]")


@export_app.command("quant")
def export_quant(
    method: str = typer.Option(..., "--method", help="bnb-4bit | awq | gptq"),
    model: str = typer.Option(..., "--model", "-m", help="HF 模型路径"),
    output: str = typer.Option(..., "--output", "-o", help="输出目录"),
    bits: int = typer.Option(4, help="GPTQ 位数"),
    group_size: int = typer.Option(128, help="量化 group size"),
    calib: str = typer.Option(None, "--calib", help="校准数据：文本文件路径（每行一条）"),
):
    """量化导出：mfschat export quant --method awq -m <path> -o <dir>"""
    from mfschat.export.quant import quantize

    kwargs: dict = {}
    if method.lower() == "gptq":
        kwargs = {"bits": bits, "group_size": group_size, "calibration": calib}
    elif method.lower() == "awq" and calib:
        kwargs = {"calib_data": calib}
    quantize(method, model, output, **kwargs)
    console.print(f"[green]量化模型已导出到 {output}[/green]")


@export_app.command("soup")
def export_soup(
    models: list[str] = typer.Option(..., "--model", "-m", help="模型目录（重复传多个）"),
    output: str = typer.Option(..., "--output", "-o", help="输出目录"),
    weights: str = typer.Option(None, "--weights", help="逗号分隔权重，如 0.7,0.3"),
):
    """模型合并（model soup）：多个同架构模型权重平均"""
    from mfschat.export.soup import soup_models

    w = [float(x) for x in weights.split(",")] if weights else None
    soup_models(models, output, weights=w)
    console.print(f"[green]soup 已保存到 {output}[/green]")


@app.command()
def embed(
    model: str = typer.Option(..., "--model", "-m", help="向量模型路径（embed stage 产物）"),
    dataset: str = typer.Option(..., "--dataset", "-d", help="jsonl，每行含 text 字段"),
    output: str = typer.Option("vectors.jsonl", "--output", "-o", help="输出 jsonl（含 vector）"),
    pooling: str = typer.Option("mean", help="mean | cls | last_token"),
):
    """向量导出：mfschat embed -m <path> -d texts.jsonl -o vectors.jsonl"""
    import json as _json

    from mfschat.eval.retrieval import encode_texts

    rows = []
    with open(dataset, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(_json.loads(line))
    texts = [r.get("text") or r.get("query") or r.get("prompt") or "" for r in rows]
    vecs = encode_texts(model, texts, pooling=pooling)
    with open(output, "w", encoding="utf-8") as f:
        for r, v in zip(rows, vecs, strict=True):
            f.write(_json.dumps({**r, "vector": v.tolist()}, ensure_ascii=False) + "\n")
    console.print(f"[green]已导出 {len(rows)} 条向量（{vecs.shape[1]} 维）到 {output}[/green]")


@app.command()
def decide(
    model: str = typer.Option(..., "--model", "-m", help="因果 LM 路径"),
    state: str = typer.Option(..., "--state", help="上下文文本"),
    question: list[str] = typer.Option(..., "--question", "-q", help="问题 JSON，可重复"),
    think: bool = typer.Option(False, "--think", help="RLCD 读出：先采样 rationale 再读分布"),
    auto_think: bool = typer.Option(
        False, "--auto-think", help="Read-or-Think 门控：低置信才升级 Think"
    ),
    gate_threshold: float = typer.Option(
        None, "--gate-threshold", help="门控阈值（默认取 calibration.json / 0.9）"
    ),
):
    """零 token 决策：mfschat decide -m <path> --state "..." -q '<问题 JSON>'"""
    import json as _json

    from mfschat.serve.decide import Decider

    questions = [_json.loads(q) for q in question]
    decider = Decider(model)
    result = decider.decide(
        state, questions, think=think, auto_think=auto_think, gate_threshold=gate_threshold
    )
    console.print(_json.dumps(result, ensure_ascii=False, indent=2))


@app.command()
def gate_auroc(
    model: str = typer.Option(..., "--model", "-m", help="因果 LM 路径"),
    dataset: list[str] = typer.Option(..., "--dataset", "-d", help="decision 格式 jsonl，可重复"),
    think: bool = typer.Option(False, "--think", help="同时采集 Think 读出并模拟门控收益"),
    rate: float = typer.Option(0.30, "--rate", help="目标升级率（阈值按此分位标定）"),
    output: str = typer.Option(None, "--output", "-o", help="把 gate_threshold 写到该 json 文件"),
):
    """门控标定：AUROC 选信号 + 分位定阈值（System Switch 配方）。

    mfschat gate-auroc -m <path> -d eval.jsonl [--think] [-o gate.json]
    """
    import json as _json

    from mfschat.eval.gate import evaluate_gate

    result = evaluate_gate(model, dataset, think=think, rate=rate)
    console.print(_json.dumps(result, ensure_ascii=False, indent=2))
    if output:
        payload = {
            "gate_threshold": result["threshold_at_rate"],
            "gate_signal": result["selected_signal"],
            "gate_auroc": result["auroc"],
        }
        with open(output, "w", encoding="utf-8") as f:
            _json.dump(payload, f, ensure_ascii=False, indent=2)
        console.print(f"[green]门控标定已写入 {output}（可合并进 calibration.json）[/green]")


@app.command()
def intent(
    model: str = typer.Option(..., "--model", "-m", help="生成模型路径"),
    schema: str = typer.Option(..., "--schema", help="Schema JSON 文件（类别数组）"),
    text: str = typer.Option(..., "--text", help="待解析的用户输入"),
):
    """USP 意图解析（Xing 式）：mfschat intent -m <path> --schema s.json --text "..." """
    import json as _json

    from mfschat.serve.engines import HFEngine
    from mfschat.serve.intent import IntentParser

    cats = _json.load(open(schema, encoding="utf-8"))
    parser = IntentParser(HFEngine(model))
    result = parser.parse(text, cats)
    console.print(_json.dumps(result, ensure_ascii=False, indent=2))


@app.command()
def tim_probe(
    model: str = typer.Option(..., "--model", "-m", help="模型路径"),
    texts_file: str = typer.Option(..., "--texts", help="文本文件（一行一条）"),
    trainer_dtype: str = typer.Option("bfloat16", help="训练器精度"),
    sampler_dtype: str = typer.Option("float16", help="采样器精度"),
    sampler_quant: str = typer.Option(None, help="采样器量化：int8 / int4（bnb，需 GPU）"),
):
    """TIM 探针：量训练器/采样器配置间的逐 token logprob 漂移"""
    import json as _json

    from mfschat.train.tim_probe import measure_tim

    texts = [line.strip() for line in open(texts_file, encoding="utf-8") if line.strip()]
    stats = measure_tim(model, texts, trainer_dtype, sampler_dtype, sampler_quant)
    console.print(_json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    app()
