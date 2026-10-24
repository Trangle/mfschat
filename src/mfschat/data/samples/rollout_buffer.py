"""异步 rollout 的样本与缓冲状态管理（samples 层）。

为 train/stages/async_grpo（完全异步 GRPO + partial rollout）提供：

- RolloutSegment / RolloutSample：轨迹按段（segment）组织——每段记录
  生成它的 policy 版本戳与逐 token 行为 logp。轨迹能否跨 policy
  版本分段续跑由 producer 的 trajectory_version_mode 门控（见
  train/async_rollout.py：strict/sync/allow，默认 strict），本层
  只负责如实记录；段可选带 train_token_logps（同一行为版本下
  trainer 侧重算的 old logp）——它是 IS 比拆分"训练-推理分布差"
  与"策略过期"两因子的来源（arXiv:2605.12070），无后端填写时
  为 None，两因子纠缠、不可分开计量；
- TrajectoryStore：未完成轨迹的在途存储，段间暂停/恢复，支持
  snapshot/restore（进程重启后继续未完成轨迹）与按版本过期清理；
- RolloutBuffer：线程安全的完成样本缓冲，producer 持续 put，
  trainer 按 GRPO 组（同 group_id 齐 group_size 条）整组取批；
  过陈旧样本与溢出丢弃都有计数，杜绝静默丢样本。

本层只管样本与状态，不感知模型/奖励实现（奖励由 stage 经 rewards
层算好后写入 RolloutSample.reward）。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RolloutSegment:
    """轨迹的一段连续生成（同一 policy 版本内产出）。"""

    token_ids: list[int]
    token_logps: list[float]  # 与 token_ids 等长：生成时的行为（behavior）logp
    policy_version: int
    finished: bool = False  # 本段结束时轨迹是否完结（EOS 或长度上限截断）
    # 同一行为版本下 trainer 侧的 old logp（训练引擎重算），与
    # token_logps（推理引擎产出）之差即"训练-推理分布差"因子；
    # 目前无后端填写（缺失正是 arXiv:2605.12070 的 missing old
    # logits 问题），为 None 时 IS 两因子不可分。
    train_token_logps: list[float] | None = None

    def __post_init__(self) -> None:
        if len(self.token_ids) != len(self.token_logps):
            raise ValueError("segment token_ids 与 token_logps 长度不一致")
        if self.train_token_logps is not None and len(self.train_token_logps) != len(
            self.token_ids
        ):
            raise ValueError("segment token_ids 与 train_token_logps 长度不一致")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "token_ids": list(self.token_ids),
            "token_logps": list(self.token_logps),
            "policy_version": self.policy_version,
            "finished": self.finished,
        }
        if self.train_token_logps is not None:
            d["train_token_logps"] = list(self.train_token_logps)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RolloutSegment:
        ttl = d.get("train_token_logps")
        return cls(
            token_ids=[int(x) for x in d["token_ids"]],
            token_logps=[float(x) for x in d["token_logps"]],
            policy_version=int(d["policy_version"]),
            finished=bool(d.get("finished", False)),
            train_token_logps=None if ttl is None else [float(x) for x in ttl],
        )


@dataclass
class RolloutSample:
    """一条（可能分段生成的）rollout 轨迹 + 奖励。"""

    prompt_id: str
    group_id: str
    prompt_text: str
    prompt_ids: list[int]
    traj_id: str = ""
    segments: list[RolloutSegment] = field(default_factory=list)
    reward: float | None = None
    truncated: bool = False  # 因长度上限截断而结束（非 EOS）
    meta: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    # -- 聚合视图 -----------------------------------------------------------
    @property
    def token_ids(self) -> list[int]:
        return [t for s in self.segments for t in s.token_ids]

    @property
    def token_logps(self) -> list[float]:
        return [x for s in self.segments for x in s.token_logps]

    @property
    def train_token_logps(self) -> list[float] | None:
        """全段的 trainer 侧 old logp；任一段缺失即整体 None（不可分）。"""
        if not self.segments or any(s.train_token_logps is None for s in self.segments):
            return None
        return [x for s in self.segments for x in (s.train_token_logps or [])]

    @property
    def finished(self) -> bool:
        return bool(self.segments) and self.segments[-1].finished

    @property
    def versions(self) -> list[int]:
        return [s.policy_version for s in self.segments]

    @property
    def oldest_version(self) -> int:
        return min(self.versions) if self.versions else -1

    @property
    def newest_version(self) -> int:
        return max(self.versions) if self.versions else -1

    def staleness(self, current_version: int) -> int:
        """相对 current_version 的陈旧度：以最旧一段为准（最坏情形）。"""
        if not self.segments:
            return 0
        return current_version - self.oldest_version

    def append_segment(self, seg: RolloutSegment) -> None:
        if self.finished:
            raise ValueError(f"轨迹 {self.traj_id or self.prompt_id} 已完结，不能再续段")
        self.segments.append(seg)

    # -- 序列化（snapshot/restore 与落盘检查点） ------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "group_id": self.group_id,
            "prompt_text": self.prompt_text,
            "prompt_ids": list(self.prompt_ids),
            "traj_id": self.traj_id,
            "segments": [s.to_dict() for s in self.segments],
            "reward": self.reward,
            "truncated": self.truncated,
            "meta": dict(self.meta),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RolloutSample:
        return cls(
            prompt_id=d["prompt_id"],
            group_id=d["group_id"],
            prompt_text=d.get("prompt_text", ""),
            prompt_ids=[int(x) for x in d.get("prompt_ids", [])],
            traj_id=d.get("traj_id", ""),
            segments=[RolloutSegment.from_dict(s) for s in d.get("segments", [])],
            reward=d.get("reward"),
            truncated=bool(d.get("truncated", False)),
            meta=dict(d.get("meta", {})),
            created_at=float(d.get("created_at", time.time())),
        )


class TrajectoryStore:
    """未完成轨迹的在途存储（partial rollout 的暂停/恢复点）。

    以 traj_id 为键保存分段中的 RolloutSample；线程安全。
    snapshot/restore 用纯 dict（可 JSON 落盘），进程重启后未完成
    轨迹可从检查点继续，而不是整条丢弃重采。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._trajs: dict[str, RolloutSample] = {}

    def put(self, traj: RolloutSample) -> None:
        if not traj.traj_id:
            raise ValueError("TrajectoryStore 要求 traj.traj_id 非空")
        if traj.finished:
            raise ValueError(f"轨迹 {traj.traj_id} 已完结，应入 RolloutBuffer 而非 Store")
        with self._lock:
            self._trajs[traj.traj_id] = traj

    def get(self, traj_id: str) -> RolloutSample | None:
        with self._lock:
            return self._trajs.get(traj_id)

    def pop(self, traj_id: str) -> RolloutSample | None:
        with self._lock:
            return self._trajs.pop(traj_id, None)

    def ids(self) -> list[str]:
        with self._lock:
            return list(self._trajs)

    def __len__(self) -> int:
        with self._lock:
            return len(self._trajs)

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [t.to_dict() for t in self._trajs.values()]

    def restore(self, snaps: list[dict[str, Any]]) -> int:
        n = 0
        with self._lock:
            for d in snaps:
                t = RolloutSample.from_dict(d)
                if t.traj_id and not t.finished:
                    self._trajs[t.traj_id] = t
                    n += 1
        return n

    def expire(self, current_version: int, max_age_versions: int) -> int:
        """丢弃最新段版本落后超过 max_age_versions 的未完成轨迹，返回丢弃数。

        轨迹太旧时续写的意义不大（行为分布已漂移过远），显式过期
        并计数，胜过无限期占用在途存储。
        """
        dropped = 0
        with self._lock:
            for tid in list(self._trajs):
                t = self._trajs[tid]
                if t.segments and current_version - t.newest_version > max_age_versions:
                    del self._trajs[tid]
                    dropped += 1
        return dropped


class RolloutBuffer:
    """完成样本的线程安全缓冲：producer put，trainer 按组取批。

    - 只收 finished 样本（未完成轨迹走 TrajectoryStore）；
    - take_groups 只交出完整组（同 group_id 凑满 group_size 条），
      不完整组留在缓冲里等后续样本补齐；
    - 容量溢出丢最旧、取批时可按 staleness 丢过陈旧样本——两类
      丢弃都有独立计数（n_overflow_dropped / n_stale_dropped）。
    """

    def __init__(self, capacity: int = 4096) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = capacity
        self._cond = threading.Condition()
        self._items: deque[RolloutSample] = deque()
        self.n_put = 0
        self.n_taken = 0
        self.n_overflow_dropped = 0
        self.n_stale_dropped = 0

    def __len__(self) -> int:
        with self._cond:
            return len(self._items)

    def put(self, sample: RolloutSample) -> None:
        if not sample.finished:
            raise ValueError("RolloutBuffer 只收已完成样本；未完成轨迹请走 TrajectoryStore")
        with self._cond:
            self._items.append(sample)
            self.n_put += 1
            while len(self._items) > self.capacity:
                self._items.popleft()
                self.n_overflow_dropped += 1
            self._cond.notify_all()

    # -- 取批 ---------------------------------------------------------------
    def _drop_stale_locked(
        self, current_version: int | None, max_staleness: int | None
    ) -> None:
        if current_version is None or max_staleness is None:
            return
        kept: deque[RolloutSample] = deque()
        for s in self._items:
            if s.staleness(current_version) > max_staleness:
                self.n_stale_dropped += 1
            else:
                kept.append(s)
        self._items = kept

    def _take_groups_locked(self, n_groups: int, group_size: int) -> list[RolloutSample]:
        by_group: dict[str, list[RolloutSample]] = {}
        order: list[str] = []
        for s in self._items:
            if s.group_id not in by_group:
                by_group[s.group_id] = []
                order.append(s.group_id)
            by_group[s.group_id].append(s)
        taken: list[RolloutSample] = []
        taken_ids: set[int] = set()
        n_done = 0
        for gid in order:
            if n_done >= n_groups:
                break
            members = by_group[gid]
            if len(members) < group_size:
                continue
            for s in members[:group_size]:
                taken.append(s)
                taken_ids.add(id(s))
            n_done += 1
        if taken:
            self._items = deque(s for s in self._items if id(s) not in taken_ids)
            self.n_taken += len(taken)
        return taken

    def take_groups(
        self,
        n_groups: int,
        group_size: int,
        *,
        current_version: int | None = None,
        max_staleness: int | None = None,
    ) -> list[RolloutSample]:
        """非阻塞取批：返回已凑齐的完整组（可能少于 n_groups 或为空）。"""
        with self._cond:
            self._drop_stale_locked(current_version, max_staleness)
            return self._take_groups_locked(n_groups, group_size)

    def wait_groups(
        self,
        n_groups: int,
        group_size: int,
        *,
        timeout: float = 30.0,
        current_version: int | None = None,
        max_staleness: int | None = None,
    ) -> list[RolloutSample]:
        """阻塞等待完整组：凑齐 n_groups 立即返回；超时返回已凑齐部分。"""
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                self._drop_stale_locked(current_version, max_staleness)
                out = self._take_groups_locked(n_groups, group_size)
                if out and (len(out) >= n_groups * group_size or timeout <= 0):
                    return out
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return out
                if out:
                    return out  # 已有部分完整组且仍在等更多：先交出已凑齐的
                self._cond.wait(timeout=remaining)

    def stats(self) -> dict[str, Any]:
        with self._cond:
            groups: dict[str, int] = {}
            for s in self._items:
                groups[s.group_id] = groups.get(s.group_id, 0) + 1
            return {
                "n_buffered": len(self._items),
                "n_groups_buffered": len(groups),
                "n_put": self.n_put,
                "n_taken": self.n_taken,
                "n_overflow_dropped": self.n_overflow_dropped,
                "n_stale_dropped": self.n_stale_dropped,
            }


__all__ = [
    "RolloutBuffer",
    "RolloutSample",
    "RolloutSegment",
    "TrajectoryStore",
]
