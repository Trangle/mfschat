"""USP schema_path 外部引用解析：load_file / stage 加载两条路径、
直接调转换器、错误处理（缺文件/坏 JSON/非 schema 内容/无 base_dir）。"""

from __future__ import annotations

import json

import pytest

_SCHEMA = [
    {
        "category": "查询天气",
        "category_description": "了解某地点某时间的天气情况。",
        "args": [
            {"name": "时间", "description": "时间线索词"},
            {"name": "地点", "description": "目标地理位置"},
        ],
    }
]

_RECORD = {
    "id": "x-1",
    "task": "Intent Recognition",
    "schema_path": "schemas/weather.json",
    "dialogs": [{"role": "user", "content": "明天北京的天气"}],
    "output": '[{"category": "查询天气", "args": [{"时间": "明天", "地点": "北京"}]}]',
}


def _write(path, obj) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, str):
        path.write_text(obj, encoding="utf-8")
    else:
        path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _dataset(tmp_path, schema_obj=_SCHEMA, record=_RECORD):
    """造数据集目录：schemas/weather.json + data.jsonl（记录只带 schema_path）。"""
    _write(tmp_path / "schemas" / "weather.json", schema_obj)
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    return str(data)


def test_load_file_resolves_schema_path(tmp_path):
    from mfschat.data.formats import load_file

    samples = load_file(_dataset(tmp_path))
    assert len(samples) == 1
    prompt = samples[0].messages[0].text_only()
    assert "查询天气" in prompt and "明天北京的天气" in prompt
    target = json.loads(samples[0].messages[1].text_only())
    assert target == [{"category": "查询天气", "args": [{"时间": "明天", "地点": "北京"}]}]
    assert samples[0].meta["schema_path"] == "schemas/weather.json"


def test_stage_loading_path_resolves_schema_path(tmp_path):
    """load_samples 的底层路径（read_records + samples_from_records，auto 识别）。"""
    from mfschat.train.stages._common import read_records, samples_from_records

    samples = samples_from_records(read_records([_dataset(tmp_path)]), "auto")
    assert len(samples) == 1
    assert samples[0].meta.get("format") == "usp_intent"
    assert "查询天气" in samples[0].messages[0].text_only()
    # read_records 的来源标记不得漏进 meta
    assert "__source_file__" not in samples[0].meta


def test_schema_file_wrapper_and_single_entry(tmp_path):
    from mfschat.data.formats.converters import resolve_usp_schema

    # {"schema": [...]} 包装形
    _write(tmp_path / "w.json", {"schema": _SCHEMA})
    out = resolve_usp_schema({"schema_path": "w.json"}, base_dir=tmp_path)
    assert out[0]["category"] == "查询天气"
    # 单个类别条目 dict
    _write(tmp_path / "one.json", _SCHEMA[0])
    out2 = resolve_usp_schema({"schema_path": "one.json"}, base_dir=tmp_path)
    assert out2 == [_SCHEMA[0]]
    # 内嵌优先于 schema_path（schema_path 指向不存在文件也不报错）
    out3 = resolve_usp_schema(
        {"schema": _SCHEMA, "schema_path": "missing.json"}, base_dir=tmp_path
    )
    assert out3 == _SCHEMA


def test_direct_converter_needs_base_dir():
    from mfschat.data.formats.converters import usp_intent_to_samples

    with pytest.raises(ValueError, match="base_dir"):
        usp_intent_to_samples(_RECORD)


def test_direct_converter_with_base_dir(tmp_path):
    from mfschat.data.formats.converters import usp_intent_to_samples

    _write(tmp_path / "schemas" / "weather.json", _SCHEMA)
    samples = usp_intent_to_samples(_RECORD, base_dir=tmp_path)
    assert len(samples) == 1
    assert samples[0].meta["schema_path"] == "schemas/weather.json"


def test_missing_schema_file_is_explicit_error(tmp_path):
    from mfschat.data.formats import load_file

    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps(_RECORD, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="schema_path.*不存在|文件不存在"):
        load_file(str(data))


def test_bad_schema_file_is_explicit_error(tmp_path):
    from mfschat.data.formats import load_file

    # 坏 JSON
    data = _dataset(tmp_path, schema_obj="{not json")
    with pytest.raises(ValueError, match="schema_path"):
        load_file(data)
    # 合法 JSON 但不是 schema 列表
    data2 = _dataset(tmp_path / "d2", schema_obj={"foo": 1})
    with pytest.raises(ValueError, match="不是 schema 列表"):
        load_file(data2)


def test_absolute_schema_path(tmp_path):
    from mfschat.data.formats import load_file

    schema_file = _write(tmp_path / "abs_schema.json", _SCHEMA)
    rec = dict(_RECORD, schema_path=schema_file)
    data = tmp_path / "elsewhere" / "data.jsonl"
    _write(data, json.dumps(rec, ensure_ascii=False) + "\n")
    samples = load_file(str(data))
    assert len(samples) == 1
    assert "查询天气" in samples[0].messages[0].text_only()
