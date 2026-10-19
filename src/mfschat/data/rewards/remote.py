"""远端 reward model：HTTP POST 打分服务.

注册名：
- remote_rm

请求体：{"prompts": [...], "completions": [...], **extra}
响应：{"scores": [...]}（或直接返回 list，或 {"rewards": [...]}）
只用标准库 urllib，无第三方依赖；超时/重试/失败全部显式处理，
重试耗尽后抛错（不静默返回 0，避免污染 RL 训练）。
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from .base import register_reward


def _post(url: str, payload: dict, timeout: float) -> list[float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(
            f"remote RM HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:300]}"
        ) from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"remote RM 连接失败 {url}: {e.reason}") from e
    if isinstance(body, list):
        scores = body
    elif isinstance(body, dict):
        for key in ("scores", "rewards", "values"):
            if key in body:
                scores = body[key]
                break
        else:
            raise RuntimeError(f"remote RM 响应无法解析分数: {str(body)[:300]}")
    else:
        raise RuntimeError(f"remote RM 响应类型异常: {type(body)}")
    return [float(s) for s in scores]


@register_reward("remote_rm")
def remote_rm(
    prompts: list[str],
    completions: list[str],
    rm_url: str | None = None,
    timeout: float = 30.0,
    retries: int = 3,
    backoff: float = 1.0,
    score_key: str = "scores",
    **kwargs,
) -> dict[str, list[float]]:
    """远端 RM 打分.

    kwargs:
        rm_url: 打分服务地址（必填，如 http://host:port/score）
        timeout: 单次请求超时秒（默认 30）
        retries: 失败重试次数（默认 3）
        backoff: 重试退避秒，指数增长（默认 1.0）
        score_key: 响应中分数字段（默认 scores；兼容 rewards/values）
    """
    if not rm_url:
        raise ValueError("remote_rm 需要 kwargs['rm_url'] 指定远端打分服务地址")
    payload = {
        "prompts": prompts,
        "completions": completions,
        **{k: v for k, v in kwargs.items() if k != "score_key"},
    }
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            scores = _post(rm_url, payload, timeout)
            break
        except Exception as e:  # noqa: BLE001 - 重试逻辑需要兜底
            last_err = e
            if attempt < retries:
                time.sleep(backoff * (2**attempt))
    else:
        raise RuntimeError(f"remote RM {retries} 次重试均失败: {last_err}") from last_err
    if len(scores) != len(completions):
        raise RuntimeError(
            f"remote RM 返回分数数 {len(scores)} 与 completions 数 {len(completions)} 不一致"
        )
    return {"remote_rm": scores}
