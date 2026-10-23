"""异步 GRPO 的生成后端与 rollout 生产者（train 层）。

后端协议 GenerationBackend.generate_segment(prompt_ids, prefix_ids)：
从已有前缀续写一段，返回 SegmentOutput(new_ids, new_logps, finished)。
partial rollout 的分段/暂停/恢复由 RolloutProducer 驱动，后端只需
支持"给定前缀续写"——vLLM / HF / mock 都可实现这一协议。

- MockBackend：确定性伪生成（CPU 冒烟与单测）。token 流是
  (seed, stream_id, prompt_ids) 的纯函数：任意分段方式下拼出的
  完整轨迹与一次性生成逐 token 一致（分段可复现性）；logp 是自洽
  的伪行为 logp。轨迹目标长度同样由种子决定。
- HFBackend：本地 HF 模型副本（generate + output_scores 取行为
  logp）。CPU/小模型冒烟与单机调试用；权重同步由 stage 调
  sync_from(policy) 完成，同步后 set_policy_version 递增版本戳。
- VllmBackend：TODO(GPU)——本机无 GPU/vLLM，未真机验证。构造即
  报错并给出实现要点（见类注释），不静默降级、不假装可用。

RolloutProducer：后台线程（或同步 run_once 驱动）。以组为调度
单位：每条 prompt 开 group_size 条轨迹，轨迹按 segment_tokens
分段生成；段间未完成的轨迹存 TrajectoryStore（跨 trainer step
复用而非丢弃），完成时打分（stage 注入的 scorer，走 rewards 层）
并入 RolloutBuffer。每段落盘时打 backend.policy_version 版本戳，
轨迹可天然跨版本（partial rollout 的题中之义）。
"""

from __future__ import annotations

import math
import random
import threading
import time
from collections.abc import Callable
from typing import Any, NamedTuple, Protocol

from mfschat.data.samples.rollout_buffer import (
    RolloutBuffer,
    RolloutSample,
    RolloutSegment,
    TrajectoryStore,
)


class SegmentOutput(NamedTuple):
    token_ids: list[int]
    token_logps: list[float]
    finished: bool  # EOS 结束（True）还是段长耗尽待续（False）


class GenerationBackend(Protocol):
    """可插拔生成后端协议。policy_version 由外部（stage）在权重
    同步后递增；后端在每段生成时读当前值打戳。"""

    policy_version: int

    def generate_segment(
        self,
        prompt_ids: list[int],
        prefix_ids: list[int],
        *,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        stream_id: str = "",
    ) -> SegmentOutput: ...

    def set_policy_version(self, v: int) -> None: ...


class _BaseBackend:
    def __init__(self) -> None:
        self.policy_version = 0

    def set_policy_version(self, v: int) -> None:
        self.policy_version = int(v)


class MockBackend(_BaseBackend):
    """确定性伪生成后端：同 (seed, stream_id, prompt) 的轨迹唯一确定。

    token 流按绝对位置回放生成：第 t 个 token 只依赖流键与 t，
    因此分段生成（任意段长组合）拼接结果 == 一次性生成。真实
    后端（采样）不具备此性质，这里的确定性是为单测/冒烟服务。
    """

    def __init__(
        self,
        *,
        vocab_size: int = 64,
        eos_id: int = 2,
        seed: int = 0,
        min_len: int = 8,
        max_len: int = 24,
    ) -> None:
        super().__init__()
        if vocab_size <= 3:
            raise ValueError("vocab_size 需 > 3（避开 pad/unk/eos 特殊 id）")
        self.vocab_size = vocab_size
        self.eos_id = eos_id
        self.seed = seed
        self.min_len = min_len
        self.max_len = max_len

    def _seed_int(self, stream_id: str, prompt_ids: list[int], tag: str) -> int:
        """流键 -> 稳定整数种子（sha256，避免 tuple 种子在新版
        Python 被拒、也避免 hash() 的进程间随机化）。"""
        import hashlib

        h = hashlib.sha256(repr((self.seed, stream_id, tuple(prompt_ids), tag)).encode()).digest()
        return int.from_bytes(h[:8], "little")

    def _target_len(self, prompt_ids: list[int], stream_id: str) -> int:
        rng = random.Random(self._seed_int(stream_id, prompt_ids, "len"))
        return rng.randint(self.min_len, self.max_len)

    def _draw(
        self, prompt_ids: list[int], stream_id: str, upto: int
    ) -> tuple[list[int], list[float]]:
        rng = random.Random(self._seed_int(stream_id, prompt_ids, "tok"))
        toks: list[int] = []
        logps: list[float] = []
        for _ in range(upto):
            toks.append(rng.randrange(3, self.vocab_size))
            # 伪行为 logp：均匀基线附近轻微抖动（自洽、可复现）
            logps.append(-math.log(self.vocab_size) * (0.9 + 0.2 * rng.random()))
        return toks, logps

    def generate_segment(
        self,
        prompt_ids: list[int],
        prefix_ids: list[int],
        *,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        stream_id: str = "",
    ) -> SegmentOutput:
        have = len(prefix_ids)
        target = self._target_len(prompt_ids, stream_id)
        want = min(max_new_tokens, target - have)
        if want <= 0:
            return SegmentOutput([], [], True)
        toks, logps = self._draw(prompt_ids, stream_id, have + want)
        finished = have + want >= target
        return SegmentOutput(toks[have:], logps[have:], finished)


class HFBackend(_BaseBackend):
    """本地 HF 模型后端：持有一份 rollout 专用模型副本。

    trainer 与 rollout 用不同模型对象：trainer 更新 policy 后在
    同步点调 sync_from(policy) 把权重拷入本副本——这正是异步管线
    中"rollout 权重阶段性同步"的单机对应物，同步间隔内 producer
    继续用旧权重采样，staleness 由此真实产生（非模拟）。
    """

    def __init__(self, model: Any, tokenizer: Any) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.model.eval()
        eos = tokenizer.eos_token_id
        self.eos_id = int(eos) if eos is not None else -1

    def sync_from(self, model: Any) -> None:
        """把 trainer 侧 policy 权重同步进 rollout 副本（不递增版本，
        版本由 stage 在同步后统一 set_policy_version）。"""
        self.model.load_state_dict(model.state_dict())

    def generate_segment(
        self,
        prompt_ids: list[int],
        prefix_ids: list[int],
        *,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        stream_id: str = "",
    ) -> SegmentOutput:
        import torch
        import torch.nn.functional as F

        device = next(self.model.parameters()).device
        ids = torch.tensor([list(prompt_ids) + list(prefix_ids)], dtype=torch.long, device=device)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.eos_id if self.eos_id >= 0 else 0
        with torch.no_grad():
            out = self.model.generate(
                ids,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature if temperature > 0 else 1.0,
                top_p=top_p,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=pad_id,
            )
        gen = out.sequences[0, ids.shape[1] :].tolist()
        logps: list[float] = []
        for i, score in enumerate(out.scores[: len(gen)]):
            lp = F.log_softmax(score[0].float(), dim=-1)
            logps.append(float(lp[gen[i]]))
        finished = bool(gen) and gen[-1] == self.eos_id
        return SegmentOutput(gen, logps, finished)


class VllmBackend(_BaseBackend):
    """TODO(GPU)：vLLM 后端骨架——未真机验证，构造即明确报错。

    接真机时的实现要点（按 vLLM 官方 API）：
    - 离线：LLM(model=..., enable_prefix_caching=True)；或服务模式
      走 OpenAI 兼容端点（rollout 与 trainer 异进程/异机时）；
    - 续写：TokensPrompt(prompt_token_ids=prompt_ids+prefix_ids)，
      SamplingParams(max_tokens=段长, temperature, top_p,
      logprobs=0)，从 outputs[0].logprobs 逐 token 取行为 logp；
    - finished：finish_reason == "stop"；"length" 表示段长耗尽，
      轨迹未完成、继续分段（与本协议 finished=False 对应）；
    - 权重同步：按部署形态走 vLLM 权重更新/重新加载 checkpoint，
      同步点由 stage 的 sync_interval 控制，完成后 set_policy_version。
    在 GPU 机器上按以上要点补全并通过与 HFBackend 相同的协议
    测试后，再把构造报错改为真实实现。
    """

    def __init__(self, model_path: str, **kwargs: Any) -> None:
        super().__init__()
        raise RuntimeError(
            "VllmBackend 尚未真机验证（TODO(GPU)，当前环境无 GPU/vLLM）："
            "请先用 backend='hf' 或 'mock' 跑通管线，或在 GPU 机器上"
            "按 VllmBackend 类注释的要点补全实现后再启用"
        )


def make_backend(name: str, **kwargs: Any) -> GenerationBackend:
    """按名构造后端：mock / hf / vllm。"""
    if name == "mock":
        return MockBackend(**kwargs)
    if name == "hf":
        return HFBackend(**kwargs)
    if name == "vllm":
        return VllmBackend(**kwargs)
    raise ValueError(f"unknown rollout backend {name!r}, choose from mock/hf/vllm")


# scorer 签名：(prompt_text, completion_text) -> float（stage 用
# rewards 注册表适配器构造，走 data.rewards 层，不在本模块实现）
Scorer = Callable[[str, str], float]


class RolloutProducer:
    """异步 rollout 生产者：组调度 + 分段生成 + 完成打分入缓冲。

    prompts: [{"prompt_id", "group_id", "text", "prompt_ids"}]，
    stage 用 grpo_rows + tokenizer 准备（prompt_ids 供后端续写；
    mock 后端不依赖真实分词但同样接受）。每条 prompt 每轮（epoch）
    开 group_size 条轨迹，traj_id = f"{group_id}#{epoch}:{slot}"。

    run_once() 同步推进一步：所有活跃轨迹各生成一段——完成者打分
    入 buffer，未完成者回 store 等下一步（可跨 trainer 多个 step、
    跨 policy 多个版本）。start() 起后台线程循环 run_once；
    测试可不起线程、直接调 run_once 精确控制步调与版本切换。
    """

    def __init__(
        self,
        backend: GenerationBackend,
        buffer: RolloutBuffer,
        store: TrajectoryStore,
        prompts: list[dict[str, Any]],
        *,
        group_size: int = 8,
        segment_tokens: int = 64,
        max_total_tokens: int = 512,
        scorer: Scorer | None = None,
        tokenizer: Any = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_epochs: int | None = None,
    ) -> None:
        if not prompts:
            raise ValueError("prompts 不能为空")
        if group_size <= 0 or segment_tokens <= 0 or max_total_tokens <= 0:
            raise ValueError("group_size/segment_tokens/max_total_tokens 必须为正")
        self.backend = backend
        self.buffer = buffer
        self.store = store
        self.prompts = prompts
        self.group_size = group_size
        self.segment_tokens = segment_tokens
        self.max_total_tokens = max_total_tokens
        self.scorer = scorer
        self.tokenizer = tokenizer
        self.temperature = temperature
        self.top_p = top_p
        self.max_epochs = max_epochs
        self.epoch = 0
        self.done = False
        self.n_completed = 0
        self.n_segments = 0
        self._next_prompt = 0  # 下一条待开轨迹的 prompt 下标（当前 epoch 内）
        self._next_slot = 0
        self._active: dict[str, dict[str, Any]] = {}  # traj_id -> prompt dict
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # 恢复的在途轨迹优先于新轨迹调度
        for tid in store.ids():
            traj = store.get(tid)
            if traj is not None:
                self._active[tid] = {
                    "prompt_id": traj.prompt_id,
                    "group_id": traj.group_id,
                    "text": traj.prompt_text,
                    "prompt_ids": traj.prompt_ids,
                }

    # -- 调度 ---------------------------------------------------------------
    def _open_trajectory(self) -> bool:
        """按轮转顺序为下一条 prompt 开一条新轨迹（slot 满则换 prompt）。"""
        if self.max_epochs is not None and self.epoch >= self.max_epochs:
            return False
        p = self.prompts[self._next_prompt]
        slot = self._next_slot
        traj_id = f"{p['group_id']}#{self.epoch}:{slot}"
        self._next_slot += 1
        if self._next_slot >= self.group_size:
            self._next_slot = 0
            self._next_prompt += 1
            if self._next_prompt >= len(self.prompts):
                self._next_prompt = 0
                self.epoch += 1
        traj = RolloutSample(
            prompt_id=p["prompt_id"],
            group_id=p["group_id"],
            prompt_text=p.get("text", ""),
            prompt_ids=list(p.get("prompt_ids", [])),
            traj_id=traj_id,
        )
        self.store.put(traj)
        self._active[traj_id] = p
        return True

    def _step_trajectory(self, traj_id: str) -> None:
        traj = self.store.pop(traj_id)
        if traj is None:
            self._active.pop(traj_id, None)
            return
        out = self.backend.generate_segment(
            traj.prompt_ids,
            traj.token_ids,
            max_new_tokens=self.segment_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            stream_id=traj_id,
        )
        self.n_segments += 1
        total_after = len(traj.token_ids) + len(out.token_ids)
        truncated = False
        ids, logps = out.token_ids, out.token_logps
        if total_after >= self.max_total_tokens:
            keep = self.max_total_tokens - len(traj.token_ids)
            ids, logps = ids[:keep], logps[:keep]
            truncated = not out.finished
        finished = out.finished or total_after >= self.max_total_tokens
        traj.append_segment(
            RolloutSegment(
                token_ids=list(ids),
                token_logps=list(logps),
                policy_version=int(self.backend.policy_version),
                finished=finished,
            )
        )
        if finished:
            traj.truncated = truncated
            self._finish(traj)
            self._active.pop(traj_id, None)
        else:
            self.store.put(traj)

    def _finish(self, traj: RolloutSample) -> None:
        if self.scorer is not None:
            completion_text = self._decode(traj.token_ids)
            traj.reward = float(self.scorer(traj.prompt_text, completion_text))
        self.buffer.put(traj)
        self.n_completed += 1

    def _decode(self, token_ids: list[int]) -> str:
        if self.tokenizer is not None:
            return self.tokenizer.decode(token_ids, skip_special_tokens=True)
        return " ".join(str(t) for t in token_ids)

    def run_once(self) -> bool:
        """推进一步：补开新轨迹至全部 prompt×G 在途，各活跃轨迹走一段。

        返回是否还有后续工作（False 表示 max_epochs 已耗尽且无活跃轨迹）。
        """
        if self.done:
            return False
        target_active = len(self.prompts) * self.group_size
        # epoch 边界：当前轮全部开完且无活跃 -> 下一轮或结束
        while len(self._active) < target_active and self._open_trajectory():
            pass
        if not self._active:
            self.done = True
            return False
        for traj_id in list(self._active):
            self._step_trajectory(traj_id)
        return True

    # -- 线程驱动 -------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="rollout-producer", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not self.run_once():
                break
            # 让出 CPU，避免空转占满（段生成本身即耗时操作时影响可忽略）
            time.sleep(0.001)

    def stop(self, timeout: float | None = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def stats(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "done": self.done,
            "n_active": len(self._active),
            "n_completed": self.n_completed,
            "n_segments": self.n_segments,
            "n_in_store": len(self.store),
            "backend_policy_version": int(self.backend.policy_version),
        }


__all__ = [
    "GenerationBackend",
    "HFBackend",
    "MockBackend",
    "RolloutProducer",
    "SegmentOutput",
    "VllmBackend",
    "make_backend",
]
