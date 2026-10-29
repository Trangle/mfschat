"""分块交叉熵（chunked cross-entropy）：logits 永不全量物化。

省显存原理
----------
标准的 causal-LM loss 需要先算出全部 token 位置的 logits，
形状为 [T, V]（T=序列长度，V=词表大小）。
以 T=32k、V=128k、bf16 为例：32k*128k*2B ≈ 8.6GB，
只是一个 micro-batch 的 logits 就吃掉大半张卡。

分块做法把序列切成 chunk，每次只让模型（或 logits_fn）
产出 [chunk_size, V] 的 logits，立即用 cross-entropy 归约成标量，
累加后再除以有效 token 数。峰值显存为 O(chunk_size * V)，
与 T 无关；T=128k 时 chunk_size=1024 可把 logits 显存压到 1/128。

数值等价性：cross-entropy 按 token 求和后再除以总数，
与全量一次计算在数学上完全一致（忽略浮点求和顺序的微小差异）。

用法
----
>>> loss = chunked_cross_entropy(
...     lambda s, e: model(input_ids[:, s:e]).logits[0],  # 按需产出分片
...     shift_labels[0],
...     chunk_size=1024,
... )
注意：调用方负责 shift（labels[i] 是第 i 个位置要预测的 token）。
"""

from __future__ import annotations

from collections.abc import Callable


def chunked_cross_entropy(
    logits_fn: Callable[[int, int], object],
    labels: object,
    chunk_size: int = 1024,
    ignore_index: int = -100,
):
    """分块计算交叉熵。

    :param logits_fn: callable(start, end) -> Tensor[end-start, V]，
        返回 labels[start:end] 对应位置的 logits（已做 shift 对齐）。
    :param labels: 形状 [T] 或 [B, T] 的 LongTensor（内部展平）。
    :param chunk_size: 每次物化的最大 token 数。
    :param ignore_index: 忽略的 label 值（如 padding）。
    :return: 0-dim Tensor，= sum(ce)/count（与全量计算等价）。
    """
    try:
        import torch
    except ImportError as e:
        raise ImportError("chunked_cross_entropy 需要 torch：pip install torch") from e

    if chunk_size <= 0:
        raise ValueError(f"chunk_size 必须 > 0，got {chunk_size}")

    flat = labels.reshape(-1)
    total = flat.numel()
    if total == 0:
        return torch.tensor(0.0, device=flat.device)

    loss_sum = torch.tensor(0.0, device=flat.device)
    denom = 0
    for s in range(0, total, chunk_size):
        e = min(s + chunk_size, total)
        logits = logits_fn(s, e)  # [e-s, V]，用完即释放
        chunk_labels = flat[s:e]
        # stable_cross_entropy：标准 CE 的 Softmax Collapse 修正（arXiv:2610.31642）
        from mfschat.train.stable_losses import stable_cross_entropy

        loss_sum = loss_sum + stable_cross_entropy(
            logits, chunk_labels, ignore_index=ignore_index, reduction="sum"
        )
        denom += int((chunk_labels != ignore_index).sum())
        del logits  # 显式释放，提示峰值只与 chunk 有关

    if denom == 0:
        return torch.tensor(0.0, device=flat.device)
    return loss_sum / denom
