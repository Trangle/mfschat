"""各格式 -> list[Sample] 的转换函数（注册到 FORMAT_REGISTRY）.

支持格式:
- sharegpt:      {"conversations": [{"from": "human"/"gpt"/"system", "value": str | [parts]}]}
                 parts: {"type": "text", "text": ...} /
                 {"type": "image_url", "image_url": {"url": ...}}
- alpaca:        {"instruction", "input", "output", ["system"]}
- openai_messages: {"messages": [{"role", "content": str | [parts]}]}
- dpo_pairwise:  {"prompt"/"messages", "chosen", "rejected"}（chosen/rejected 为消息列表或纯文本）
- pretrain_text: 纯字符串 或 {"text": ...} -> prompt/completion 样本

所有转换失败抛 ValueError，消息带行号（row_no 由 load_file 传入）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mfschat.data.formats.registry import register_format
from mfschat.data.schema import ContentBlock, Message, Modality, Role, Sample

# ---- sharegpt 的 from -> Role 映射（沿用 FastChat 旧 dataloader 约定） ----
_SHAREGPT_ROLE = {
    "human": Role.USER,
    "gpt": Role.ASSISTANT,
    "system": Role.SYSTEM,
    "user": Role.USER,
    "assistant": Role.ASSISTANT,
}


def _err(row_no: int | None, msg: str) -> ValueError:
    tag = f"[row {row_no}] " if row_no is not None else ""
    return ValueError(f"{tag}{msg}")


def _block_from_part(part: Any, row_no: int | None) -> ContentBlock:
    """解析 content part（sharegpt / openai 风格）为 ContentBlock."""
    if isinstance(part, str):
        return ContentBlock(Modality.TEXT, part)
    if not isinstance(part, dict):
        raise _err(row_no, f"bad content part: {part!r}")
    ptype = part.get("type", "text")
    if ptype == "text":
        return ContentBlock(Modality.TEXT, part.get("text", ""))
    if ptype in ("image_url", "image"):
        url = (
            part.get("image_url", {}).get("url")
            if isinstance(part.get("image_url"), dict)
            else part.get("image_url")
        )
        url = url or part.get("url") or part.get("image")
        return ContentBlock(Modality.IMAGE, url, mime=part.get("mime"))
    if ptype in ("input_audio", "audio"):
        return ContentBlock(
            Modality.AUDIO, part.get("input_audio", {}).get("data") or part.get("url")
        )
    if ptype in ("video_url", "video"):
        return ContentBlock(Modality.VIDEO, part.get("video_url") or part.get("url"))
    raise _err(row_no, f"unknown content part type: {ptype!r}")


def _message_from_dict(d: Any, row_no: int | None) -> Message:
    """解析 {"role", "content"} 字典为 Message（openai_messages 风格）."""
    if not isinstance(d, dict):
        raise _err(row_no, f"message must be dict, got {d!r}")
    try:
        role = Role(d.get("role", "user"))
    except ValueError:
        raise _err(row_no, f"unknown role: {d.get('role')!r}") from None
    content = d.get("content", "")
    if isinstance(content, str):
        blocks = [ContentBlock(Modality.TEXT, content)]
    elif isinstance(content, list):
        blocks = [_block_from_part(p, row_no) for p in content]
    elif content is None:
        blocks = []
    else:
        raise _err(row_no, f"bad message content: {content!r}")
    return Message(role=role, content=blocks)


def _message_from_sharegpt_turn(turn: Any, row_no: int | None) -> Message:
    """解析 sharegpt 的 {"from", "value"} 为 Message."""
    if not isinstance(turn, dict):
        raise _err(row_no, f"conversation turn must be dict, got {turn!r}")
    frm = turn.get("from", "")
    role = _SHAREGPT_ROLE.get(str(frm).lower())
    if role is None:
        raise _err(row_no, f"unknown turn 'from': {frm!r}")
    value = turn.get("value", "")
    if isinstance(value, str):
        blocks = [ContentBlock(Modality.TEXT, value)]
    elif isinstance(value, list):
        blocks = [_block_from_part(p, row_no) for p in value]
    else:
        raise _err(row_no, f"bad turn value: {value!r}")
    return Message(role=role, content=blocks)


# ---------------------------------------------------------------- sharegpt
@register_format("sharegpt")
def sharegpt_to_samples(obj: Any, *, row_no: int | None = None) -> list[Sample]:
    if not isinstance(obj, dict) or "conversations" not in obj:
        raise _err(row_no, "sharegpt needs {'conversations': [...]}")
    convs = obj["conversations"]
    if not isinstance(convs, list) or not convs:
        raise _err(row_no, "sharegpt 'conversations' must be a non-empty list")
    messages = [_message_from_sharegpt_turn(t, row_no) for t in convs]
    meta: dict[str, Any] = {"format": "sharegpt"}
    for k in ("id", "model", "dataset"):
        if k in obj:
            meta[k] = obj[k]
    return [Sample(messages=messages, meta=meta)]


# ------------------------------------------------------------------ alpaca
@register_format("alpaca")
def alpaca_to_samples(obj: Any, *, row_no: int | None = None) -> list[Sample]:
    if not isinstance(obj, dict) or "instruction" not in obj:
        raise _err(row_no, "alpaca needs {'instruction', 'input', 'output'}")
    instruction = str(obj.get("instruction", ""))
    extra = str(obj.get("input", "") or "")
    user_text = instruction if not extra else f"{instruction}\n{extra}"
    messages = [
        Message.text(Role.USER, user_text),
        Message.text(Role.ASSISTANT, str(obj.get("output", ""))),
    ]
    system = obj.get("system")
    if system:
        messages.insert(0, Message.text(Role.SYSTEM, str(system)))
    return [Sample(messages=messages, meta={"format": "alpaca"})]


# ---------------------------------------------------------- openai_messages
@register_format("openai_messages")
def openai_messages_to_samples(obj: Any, *, row_no: int | None = None) -> list[Sample]:
    if not isinstance(obj, dict) or "messages" not in obj:
        raise _err(row_no, "openai_messages needs {'messages': [...]}")
    msgs = obj["messages"]
    if not isinstance(msgs, list) or not msgs:
        raise _err(row_no, "openai_messages 'messages' must be a non-empty list")
    messages = [_message_from_dict(m, row_no) for m in msgs]
    meta: dict[str, Any] = {"format": "openai_messages"}
    for k in ("id", "model"):
        if k in obj:
            meta[k] = obj[k]
    return [Sample(messages=messages, meta=meta)]


# -------------------------------------------------------------- dpo_pairwise
def _pref_messages(v: Any, row_no: int | None, name: str) -> list[Message]:
    """chosen/rejected：消息列表 或 纯文本（视为单条 assistant 回复）."""
    if isinstance(v, str):
        return [Message.text(Role.ASSISTANT, v)]
    if isinstance(v, list):
        if not v:
            raise _err(row_no, f"dpo '{name}' must be non-empty")
        return [_message_from_dict(m, row_no) for m in v]
    raise _err(row_no, f"dpo '{name}' must be str or list of messages")


@register_format("dpo_pairwise")
def dpo_pairwise_to_samples(obj: Any, *, row_no: int | None = None) -> list[Sample]:
    if not isinstance(obj, dict) or "chosen" not in obj or "rejected" not in obj:
        raise _err(row_no, "dpo_pairwise needs {'chosen', 'rejected'}")
    messages: list[Message] = []
    prompt = obj.get("prompt", obj.get("messages"))
    if isinstance(prompt, str) and prompt:
        messages = [Message.text(Role.USER, prompt)]
    elif isinstance(prompt, list) and prompt:
        messages = [_message_from_dict(m, row_no) for m in prompt]
    chosen = _pref_messages(obj["chosen"], row_no, "chosen")
    rejected = _pref_messages(obj["rejected"], row_no, "rejected")
    return [
        Sample(messages=messages, chosen=chosen, rejected=rejected, meta={"format": "dpo_pairwise"})
    ]


# ------------------------------------------------------------- pretrain_text
@register_format("pretrain_text")
def pretrain_text_to_samples(obj: Any, *, row_no: int | None = None) -> list[Sample]:
    if isinstance(obj, str):
        text = obj
    elif isinstance(obj, dict) and isinstance(obj.get("text"), str):
        text = obj["text"]
    else:
        raise _err(row_no, "pretrain_text needs a str or {'text': str}")
    if not text.strip():
        raise _err(row_no, "pretrain_text got empty text")
    return [Sample(prompt=text, completion=text, meta={"format": "pretrain_text"})]


# ------------------------------------------------------------- embedding_triplet
@register_format("embedding_triplet")
def embedding_triplet_to_samples(obj: Any, *, row_no: int | None = None) -> list[Sample]:
    """向量训练三元组：{"query", "positive", "negative"|"negatives": [...]}.

    query -> Sample.prompt，positive -> Sample.completion，
    negatives -> meta["negatives"]（难负例，可空）。
    """
    if not isinstance(obj, dict) or "query" not in obj or "positive" not in obj:
        raise _err(row_no, "embedding_triplet needs {'query', 'positive'}")
    query, positive = obj["query"], obj["positive"]
    if not isinstance(query, str) or not isinstance(positive, str):
        raise _err(row_no, "embedding_triplet query/positive must be str")
    negs: list[str] = []
    if isinstance(obj.get("negatives"), list):
        negs = [n for n in obj["negatives"] if isinstance(n, str)]
    elif isinstance(obj.get("negative"), str):
        negs = [obj["negative"]]
    return [
        Sample(
            prompt=query,
            completion=positive,
            meta={"format": "embedding_triplet", "negatives": negs},
        )
    ]


# ------------------------------------------------------------- mm_pair
@register_format("mm_pair")
def mm_pair_to_samples(obj: Any, *, row_no: int | None = None) -> list[Sample]:
    """多模态配对：{"image"|"audio"|"text": ...} 中任意两模态成对。

    例：{"image": "a.jpg", "text": "一只猫"} / {"audio": "a.wav", "text": "..."}。
    媒体引用进 images/audios，文本进 completion，配对信息进 meta["pair"]。
    """
    if not isinstance(obj, dict):
        raise _err(row_no, "mm_pair needs a dict")
    present = [m for m in ("image", "audio", "text") if obj.get(m)]
    if len(present) != 2:
        raise _err(row_no, f"mm_pair needs exactly two modalities, got {present}")
    sample = Sample(meta={"format": "mm_pair", "pair": present})
    if "image" in present:
        sample.images = [obj["image"]]
    if "audio" in present:
        sample.audios = [obj["audio"]]
    if "text" in present:
        sample.completion = str(obj["text"])
    sample.meta["refs"] = {m: obj[m] for m in present}
    return [sample]


# ------------------------------------------------------------- decision
@register_format("decision")
def decision_to_samples(obj: Any, *, row_no: int | None = None) -> list[Sample]:
    """决策样本：{"state", "questions": [{name, type, options/scale, answer, rejected?}]}.

    answer 为正确选项（choice=选项文本，noul=true/false，score=数值）；
    rejected 可选，决策 DPO 用。state -> prompt，questions -> meta。
    """
    if not isinstance(obj, dict) or "state" not in obj or "questions" not in obj:
        raise _err(row_no, "decision needs {'state', 'questions'}")
    qs = obj["questions"]
    if not isinstance(qs, list) or not qs:
        raise _err(row_no, "decision questions must be a non-empty list")
    return [Sample(prompt=str(obj["state"]), meta={"format": "decision", "questions": qs})]


# ------------------------------------------------------------- kto / rm / grpo
@register_format("kto")
def kto_to_samples(obj: Any, *, row_no: int | None = None) -> list[Sample]:
    """KTO 样本：{"prompt", "completion", "label"}，label 决定 desirable 侧。"""
    if not isinstance(obj, dict) or "completion" not in obj or "label" not in obj:
        raise _err(row_no, "kto needs {'prompt', 'completion', 'label'}")
    side = [Message.text(Role.ASSISTANT, str(obj["completion"]))]
    label = bool(obj["label"])
    return [
        Sample(
            prompt=str(obj.get("prompt", "")),
            chosen=side if label else [],
            rejected=[] if label else side,
            meta={"format": "kto", "label": label},
        )
    ]


@register_format("rm_pairwise")
def rm_pairwise_to_samples(obj: Any, *, row_no: int | None = None) -> list[Sample]:
    """RM 偏好对：{"prompt"?, "chosen", "rejected"}（与 dpo_pairwise 同构）。"""
    samples = dpo_pairwise_to_samples(obj, row_no=row_no)
    for smp in samples:
        smp.meta["format"] = "rm_pairwise"
    return samples


@register_format("grpo_prompts")
def grpo_prompts_to_samples(obj: Any, *, row_no: int | None = None) -> list[Sample]:
    """GRPO prompt：{"messages": [...]} 或 {"prompt": str}（meta 透传 answer 等）。"""
    if not isinstance(obj, dict):
        raise _err(row_no, "grpo_prompts needs a dict")
    messages: list[Message] = []
    if isinstance(obj.get("messages"), list):
        messages = [_message_from_dict(m, row_no) for m in obj["messages"]]
    return [Sample(messages=messages, prompt=obj.get("prompt"), meta={"format": "grpo_prompts"})]


# ------------------------------------------------------------- USP 意图解析（Xing 式）
def normalize_usp_schema(schema: list[dict]) -> list[dict]:
    """Schema 规范化：官方（TeleChat-USP / Xing4.0-29B-Intent）与本地键名统一。

    官方 schema_description 条目：{"category", "category_description",
    "args": [{"name", "description"}]}；本地旧式：{"name", "description",
    "args": ["字段名"]}。统一输出本地内部形：
    {"name", "description", "args": [{"name", "description"}]}。
    """
    out: list[dict] = []
    for cat in schema or []:
        if not isinstance(cat, dict):
            continue
        name = cat.get("name") or cat.get("category")
        if not name:
            continue
        args = []
        for a in cat.get("args") or []:
            if isinstance(a, str):
                args.append({"name": a, "description": ""})
            elif isinstance(a, dict) and a.get("name"):
                args.append(
                    {"name": str(a["name"]), "description": str(a.get("description", ""))}
                )
        out.append(
            {
                "name": str(name),
                "description": str(cat.get("description") or cat.get("category_description") or ""),
                "args": args,
            }
        )
    return out


def resolve_usp_schema(
    obj: dict, *, base_dir: str | Path | None = None, row_no: int | None = None
) -> list[dict]:
    """取记录的 USP schema：内嵌 'schema' 优先，否则解析 'schema_path' 外部引用。

    官方 oss 记录可把 schema 放在独立文件里、记录内只留 schema_path
    （相对路径以 base_dir 为基准——load_file 传记录文件所在目录、
    stage 加载路径传数据文件所在目录）。schema_path 存在但无法解析
    （无 base_dir / 文件缺失 / JSON 非法 / 内容不是 schema 列表）一律
    抛 ValueError 明示原因，绝不静默丢 schema。schema 文件内容接受：
    schema 列表本身、{"schema": [...]} 包装、或单个类别条目 dict。
    """
    import json as _json

    embedded = obj.get("schema")
    if isinstance(embedded, list) and embedded:
        return embedded
    sp = obj.get("schema_path")
    if not isinstance(sp, str) or not sp:
        raise _err(row_no, "usp_intent needs 'schema' (embedded) or 'schema_path'")
    if base_dir is None:
        raise _err(
            row_no,
            f"usp_intent 'schema_path'={sp!r} 是外部文件引用，需要 base_dir 才能解析"
            "（请经 load_file / load_samples 加载，或给转换器传 base_dir）",
        )
    p = Path(sp)
    if not p.is_absolute():
        p = Path(base_dir) / p
    if not p.is_file():
        raise _err(row_no, f"usp_intent 'schema_path' 文件不存在: {p}")
    try:
        data = _json.loads(p.read_text(encoding="utf-8"))
    except (OSError, _json.JSONDecodeError) as e:
        raise _err(row_no, f"usp_intent 'schema_path' 读取失败 {p}: {e}") from e
    if isinstance(data, dict) and isinstance(data.get("schema"), list):
        data = data["schema"]
    elif isinstance(data, dict) and (data.get("category") or data.get("name")):
        data = [data]
    if not isinstance(data, list) or not data or not all(isinstance(x, dict) for x in data):
        raise _err(row_no, f"usp_intent 'schema_path' 内容不是 schema 列表: {p}")
    return data


def normalize_usp_results(parsed: Any, schema: list[dict] | None = None) -> list[dict]:
    """解析结果规范化为官方输出形：[{category, args: [实例, ...]}]。

    官方口径（Xing4.0-29B-Intent data/README）：
    - 输出恒为数组；单对象包装成单元素数组；
    - args 是"参数实例"数组（同类多实例多对象），空为 []（不用
      null/{} /省略）；实例只带实际抽到的字段（缺失字段不出现）；
    - 给 schema 时做校验：类别不在 schema 内丢弃、实例只保留 schema
      定义字段、字段值为 None 视为未抽到丢弃。
    输入兼容本地旧形：args 为 dict 时包成单元素实例数组。
    """
    if parsed is None:
        return []
    items = parsed if isinstance(parsed, list) else [parsed]
    fields_of: dict[str, list[str]] | None = None
    if schema is not None:
        fields_of = {
            c["name"]: [a["name"] for a in c["args"]] for c in normalize_usp_schema(schema)
        }
    out: list[dict] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        cat = it.get("category") or it.get("name")
        if not cat or (fields_of is not None and cat not in fields_of):
            continue
        raw = it.get("args")
        if isinstance(raw, dict):
            raw_list = [raw] if raw else []
        elif isinstance(raw, list):
            raw_list = [x for x in raw if isinstance(x, dict)]
        else:
            raw_list = []
        instances = []
        for inst in raw_list:
            if fields_of is not None:
                inst = {
                    f: inst[f] for f in fields_of[cat] if f in inst and inst[f] is not None
                }
            else:
                inst = {k: v for k, v in inst.items() if v is not None}
            if inst:
                instances.append(inst)
        out.append({"category": cat, "args": instances})
    return out


def render_usp_prompt(text: str, schema: list[dict]) -> str:
    """USP（Unified Schema-driven Semantic Parsing）提示渲染。

    Xing4.0-29B-Intent 式统一语义解析：开发者给 Schema（候选类别 +
    类别说明 + 可抽取字段及字段说明），模型输出 [{category, args}]
    的 JSON 数组；意图识别/槽位填充/NER/关系/事件抽取共用同一套格式。
    训练（usp_intent 格式）与服务（serve.intent.IntentParser）共用本渲染，
    保证训推提示完全一致。schema 接受官方键名（category /
    category_description / args[{name, description}]）与本地旧键名，
    进渲染前统一规范化（normalize_usp_schema）。
    """
    lines = [
        "你是意图理解模型。根据给定的模式（Schema）解析用户输入，输出 JSON。",
        "模式（类别: 说明（参数: 字段列表））:",
    ]
    for cat in normalize_usp_schema(schema):
        fields = "、".join(
            a["name"] + (f"（{a['description']}）" if a["description"] else "")
            for a in cat["args"]
        )
        lines.append(f"- {cat['name']}: {cat['description']}（参数: {fields}）")
    lines.append(f"输入: {text}")
    lines.append("输出（只输出 JSON 数组；每项 {category, args}，args 为参数实例数组）:")
    return "\n".join(lines)


def usp_target_json(obj: dict) -> str:
    """训练目标 JSON（官方输出形）：[{category, args: [实例, ...]}] 序列化。

    输入兼容：{"category", "args": {...}} 单意图旧形、{"results": [...]}、
    或官方 {"output": "[...]"} 已序列化字符串（原样透传前先规范化）。
    """
    import json as _json

    if isinstance(obj.get("results"), list):
        return _json.dumps(normalize_usp_results(obj["results"]), ensure_ascii=False)
    return _json.dumps(
        normalize_usp_results([{"category": obj.get("category"), "args": obj.get("args")}]),
        ensure_ascii=False,
    )


@register_format("usp_intent")
def usp_intent_to_samples(
    obj: Any, *, row_no: int | None = None, base_dir: str | Path | None = None
) -> list[Sample]:
    """USP 意图样本，三种输入形：

    - 本地：{"text", "schema", "category", "args"} 或 {"results": [...]}；
    - 官方数据集（Xing4.0-29B-Intent-oss）：{"dialogs": [{role, content}],
      "schema": [官方条目], "output": "[{category, args}]" 序列化字符串}。
      文本取 dialogs 渲染（多轮按 Human/AI 拼接，单轮取 user 内容）。
    schema 内嵌于记录，或以 "schema_path" 指向外部文件——后者经
    resolve_usp_schema 按 base_dir（记录文件所在目录）解析内嵌，
    解析失败抛错不静默丢弃。直接调本转换器且记录只有 schema_path
    时必须显式传 base_dir。
    """
    import json as _json

    if not isinstance(obj, dict) or ("schema" not in obj and "schema_path" not in obj):
        raise _err(row_no, "usp_intent needs {'text'/'dialogs', 'schema'/'schema_path', ...}")
    schema = resolve_usp_schema(obj, base_dir=base_dir, row_no=row_no)
    if not isinstance(schema, list) or not schema:
        raise _err(row_no, "usp_intent needs a non-empty 'schema' list")
    if "dialogs" in obj and "output" in obj:
        turns = []
        for d in obj["dialogs"]:
            role = {"user": "Human", "assistant": "AI"}.get(d.get("role"), d.get("role"))
            turns.append((role, str(d.get("content", ""))))
        if len(turns) == 1 and turns[0][0] == "Human":
            text = turns[0][1]
        else:
            text = "\n".join(f"{r}: {c}" for r, c in turns)
        try:
            target = _json.loads(obj["output"]) if isinstance(obj["output"], str) else obj["output"]
        except _json.JSONDecodeError as e:
            raise _err(row_no, f"usp_intent 'output' 不是合法 JSON: {e}") from e
        target_json = _json.dumps(
            normalize_usp_results(target, schema), ensure_ascii=False
        )
        meta = {"format": "usp_intent"}
        for k in ("task", "source"):
            if obj.get(k):
                meta[k] = obj[k]
    elif "text" in obj and ("category" in obj or "results" in obj):
        text = str(obj["text"])
        target_json = usp_target_json(obj)
        meta = {"format": "usp_intent"}
    else:
        raise _err(
            row_no,
            "usp_intent needs {'text', 'category'/'results'} or official {'dialogs', 'output'}",
        )
    if isinstance(obj.get("schema_path"), str) and obj["schema_path"]:
        meta["schema_path"] = obj["schema_path"]  # schema 来源留痕（外部引用时）
    prompt = render_usp_prompt(text, schema)
    return [
        Sample(
            messages=[
                Message.text(Role.USER, prompt),
                Message.text(Role.ASSISTANT, target_json),
            ],
            meta=meta,
        )
    ]
