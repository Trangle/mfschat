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
- VllmBackend / SglangBackend：按 TRL / verl / slime 与两引擎
  官方 RL 文档的既有设计实现完整续写路径（token 前缀续写、逐
  token 行为 logp、finish_reason 映射、权重同步钩子，见各自类
  注释的设计来源）。本机无 GPU、未安装两引擎，**未真机验证**；
  引擎边界以 fake 对象单测覆盖，模块 import 不依赖 vllm/sglang
  （懒加载，缺失时构造抛带安装提示的 ImportError）。

RolloutProducer：后台线程（或同步 run_once 驱动）。以组为调度
单位：每条 prompt 开 group_size 条轨迹，轨迹按 segment_tokens
分段生成；段间未完成的轨迹存 TrajectoryStore（跨 trainer step
复用而非丢弃），完成时打分（stage 注入的 scorer，走 rewards 层）
并入 RolloutBuffer。每段落盘时打 backend.policy_version 版本戳。
轨迹续跑跨版本由 trajectory_version_mode 门控（默认 strict）：
- strict：轨迹钉死单权重版本，已生成段的版本 != 当前后端版本
  时整条丢弃（计数 n_strict_dropped），不续跑；
- sync：续跑前先过一次同步门控（stage 注入的 resume_sync_hook，
  缺省走后端 sync_for_resume 钩子），同步后才用新版本续写；
- allow：旧行为，直接跨版本续跑，靠逐段 IS 兜底。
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


#: 轨迹跨版本续跑的三档模式（stage 配置 async.trajectory_version_mode）。
TRAJECTORY_VERSION_MODES = ("strict", "sync", "allow")


class _BaseBackend:
    def __init__(self) -> None:
        self.policy_version = 0
        self.resume_sync_calls = 0  # sync_for_resume 钩子被调用次数（可测）

    def set_policy_version(self, v: int) -> None:
        self.policy_version = int(v)

    def sync_for_resume(self, traj: Any = None) -> None:
        """sync 模式续跑跨版本轨迹前的同步钩子（默认实现只计数）。

        注意：本钩子本身**不拷贝权重**——真实权重同步需要 trainer
        侧 policy 句柄，走已有的 sync_from(policy) 入口（HF 的
        load_state_dict / vLLM 的 load_weights / SGLang 的 refit
        session），由 stage 在同步点调用、或由 stage 注入
        producer 的 resume_sync_hook 在续跑前调用。无句柄时（如
        MockBackend 本无真实权重）这里只记录门控发生过一次，
        不假装已完成真同步。
        """
        self.resume_sync_calls += 1


_FINISH_REASON_TABLE = {"stop": True, "length": False, "abort": False, "tool_calls": True}


def _segment_finished(finish_reason: Any, *, engine: str) -> bool:
    """引擎 finish_reason -> 本协议的 finished（本段是否终结轨迹）。

    两引擎共用语义（vLLM CompletionOutput.finish_reason 与 SGLang
    meta_info.finish_reason 的 type 取值同名）：
    - "stop"：EOS/停止串命中，轨迹完结 -> True；
    - "length"：段长（max_tokens / max_new_tokens）耗尽 -> False，
      partial rollout 下一段凭前缀续写；
    - "abort"：请求被中止（如权重同步时 abort 在途请求）-> False：
      引擎返回已生成的部分 token，轨迹保留、下一段续写——verl /
      slime 异步 RL 的 abort-and-resume 语义；
    - "tool_calls"：SGLang 在工具调用处停（verl 的
      FinishReasonTypeEnum 将其列为终结型）-> True；本协议无工具
      场景，仅为完备而映射。
    None（引擎未给）按未完结处理；未知取值抛 ValueError——把引擎
    语义变化显性化，不静默吞掉。
    """
    if finish_reason is None:
        return False
    try:
        return _FINISH_REASON_TABLE[finish_reason]
    except KeyError:
        raise ValueError(
            f"{engine} 返回未知 finish_reason {finish_reason!r}，无法映射段完成状态"
        ) from None


def _sglang_finish_type(raw: Any) -> str | None:
    """SGLang finish_reason 归一化：dict 形取 ["type"]，裸字符串原样。

    现行版本 meta_info["finish_reason"] 为 dict（{"type": "stop",
    "matched": ...} / {"type": "length", "length": n} /
    {"type": "abort", "message": ...}）；旧版与 OpenAI 兼容层为
    裸字符串。两者都归一到 type 字符串再走 _segment_finished。
    """
    if raw is None:
        return None
    if isinstance(raw, dict):
        t = raw.get("type")
        return None if t is None else str(t)
    return str(raw)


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
    """vLLM 离线引擎后端（按成熟项目的既有设计实现，**未真机验证**）。

    设计来源（查官方文档/源码后实现，非凭空发明）：
    - 续写：LLM.generate([TokensPrompt(prompt_token_ids=prompt+prefix)],
      SamplingParams(n=1, max_tokens=段长, temperature, top_p,
      logprobs=0, detokenize=False))。TokensPrompt 是 vLLM 官方的
      token-id 输入形态（vllm.inputs）；SamplingParams.logprobs=0
      时每位置返回的 {token_id: Logprob} 恒含采样 token（vLLM
      文档：遵循 OpenAI 语义，采样 token 的 logp 必然返回），
      据此按 token id 逐个取行为 logp。
    - finish 映射：CompletionOutput.finish_reason 取值
      stop/length/abort，映射见 _segment_finished。
    - 权重同步 sync_from：TRL colocate 模式的既有做法（trl 的
      _move_model_to_vllm）——经
      llm.llm_engine.model_executor.driver_worker.model_runner.model
      拿 worker 内模型句柄，逐参数 load_weights([(name, param)])。

    版本差异：上述句柄路径是 vLLM V0 引擎的进程内形态；V1 多进程
    引擎不暴露该句柄，sync_from 会明确报错并指引改用 vLLM 官方
    Weight Transfer 系统（构造 LLM 时传
    weight_transfer_config=WeightTransferConfig(backend="ipc" |
    "nccl")，trainer 侧 WeightTransferTrainerFactory +
    send_weights() 同步，见 vLLM 文档 training/weight_transfer），
    不静默跳过同步。服务器形态另有 /pause、/update_weights 等
    HTTP 端点，本后端不走服务模式。

    同步点语义与 HFBackend 对齐：sync_from 只拷权重、不递增
    版本，版本由 stage 在同步后统一 set_policy_version；
    generate_segment 是阻塞调用，同步发生在段与段之间。

    懒加载：import 本模块不依赖 vllm；构造时未注入 llm 且 vllm
    未安装 -> ImportError 带安装提示。llm= 可注入现成 LLM 对象
    （外部托管引擎，或单测的 fake 对象）。引擎 kwargs 透传给
    LLM(model=..., **engine_kwargs)，如 enable_prefix_caching、
    tensor_parallel_size、gpu_memory_utilization 等按需配置。
    """

    def __init__(
        self, model_path: str | None = None, *, llm: Any = None, **engine_kwargs: Any
    ) -> None:
        super().__init__()
        self.model_path = model_path
        if llm is not None:
            self.llm = llm
            return
        try:
            from vllm import LLM
        except ImportError as e:
            raise ImportError(
                "VllmBackend 需要 vllm（GPU 环境）：pip install 'mfschat[vllm]'，"
                f"原始错误：{e}"
            ) from e
        if model_path is None:
            raise ValueError("VllmBackend 未注入 llm 对象时必须提供 model_path")
        self.llm = LLM(model=model_path, **engine_kwargs)

    # -- 生成 ---------------------------------------------------------------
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
        try:
            from vllm import SamplingParams
            from vllm.inputs import TokensPrompt
        except ImportError as e:
            raise ImportError(
                "VllmBackend 需要 vllm（GPU 环境）：pip install 'mfschat[vllm]'，"
                f"原始错误：{e}"
            ) from e
        params = SamplingParams(
            n=1,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            logprobs=0,
            detokenize=False,
        )
        prompt = TokensPrompt(prompt_token_ids=list(prompt_ids) + list(prefix_ids))
        out = self.llm.generate([prompt], params)[0].outputs[0]
        token_ids = [int(t) for t in out.token_ids]
        if out.logprobs is None:
            raise RuntimeError(
                "vLLM 未返回 logprobs：没有行为 logp 就无法做 staleness 的 "
                "IS 校正，拒绝用伪造 logp 继续"
            )
        if len(out.logprobs) != len(token_ids):
            raise RuntimeError(
                f"vLLM logprobs 长度 {len(out.logprobs)} 与 token 数 "
                f"{len(token_ids)} 不一致，行为 logp 无法对齐"
            )
        logps = [
            self._sampled_logp(lp, tid)
            for lp, tid in zip(out.logprobs, token_ids, strict=True)
        ]
        return SegmentOutput(
            token_ids, logps, _segment_finished(out.finish_reason, engine="vllm")
        )

    @staticmethod
    def _sampled_logp(lp_by_token: Any, token_id: int) -> float:
        """从一位置的 {token_id: Logprob} 中按采样 token id 取行为 logp。"""
        entry = lp_by_token.get(token_id)
        if entry is None:
            raise RuntimeError(
                f"vLLM logprobs 缺少采样 token {token_id} 的 logp"
                "（文档保证恒有返回，缺失说明引擎版本语义变化），"
                "拒绝用 top-1 的 logp 冒充行为 logp"
            )
        return float(entry.logprob)

    # -- 权重同步 -------------------------------------------------------------
    def sync_from(self, model: Any) -> None:
        """把 trainer 侧 policy 权重同步进引擎（TRL colocate 做法）。

        逐参数 load_weights（与 TRL 一致：DTensor 源先
        full_tensor() 物化、CPU 张量在有 GPU 时先上 GPU）。不递增
        版本——与 HFBackend 同语义，版本由 stage 同步后统一递增。
        """
        llm_model = self._resolve_engine_model()
        try:
            import torch
        except ImportError:
            torch = None
        for name, param in model.state_dict().items():
            p = param
            if torch is not None and isinstance(p, torch.Tensor):
                p = p.detach()
                if hasattr(p, "full_tensor"):  # DTensor（FSDP2 等分片源）
                    p = p.full_tensor()
                if p.is_cpu and torch.cuda.is_available():
                    p = p.to(torch.device("cuda"))
            llm_model.load_weights([(name, p)])

    def _resolve_engine_model(self) -> Any:
        """按 TRL colocate 路径解析 vLLM worker 内的模型句柄。"""
        path = ("llm_engine", "model_executor", "driver_worker", "model_runner", "model")
        cur: Any = self.llm
        for attr in path:
            if not hasattr(cur, attr):
                break
            cur = getattr(cur, attr)
        else:
            if hasattr(cur, "load_weights"):
                return cur
        raise RuntimeError(
            "无法从 vLLM 引擎解析进程内模型句柄"
            "（llm_engine.model_executor.driver_worker.model_runner.model "
            "不存在或无 load_weights），常见于 vLLM V1 多进程引擎：请改用 "
            "vLLM 官方 Weight Transfer 系统（构造 LLM 时传 "
            "weight_transfer_config，trainer 侧 send_weights() 同步），"
            "本后端不会静默跳过权重同步"
        )


class SglangBackend(_BaseBackend):
    """SGLang 离线 Engine 后端（按官方 RL 文档与 slime/verl 的既有设计实现，**未真机验证**）。

    与 serve 侧的 sglang 部署门面（serve/engines.py 的
    SGLangEngine）是两回事：那是推理服务，这里是 async_grpo 的
    rollout 生成后端；但构造/导入方式与之保持一致（from sglang
    import Engine，Engine(model_path=..., **engine_kwargs)，如
    tp_size 等按需透传）。

    设计来源（查官方文档/源码后实现，非凭空发明）：
    - 续写：engine.generate(input_ids=prompt+prefix,
      sampling_params={"max_new_tokens": 段长, "temperature": ...,
      "top_p": ...}, return_logprob=True, logprob_start_len=-1,
      top_logprobs_num=0)。input_ids 是 SGLang GenerateReqInput
      的官方 token 输入形态；logprob_start_len=-1 表示只回输出
      token 的 logprob；top_logprobs_num=0 时
      meta_info["output_token_logprobs"] 每项为三元组
      (采样 token 的 logprob, token_id, token 文本|None)——verl
      的 sglang rollout 同款取法（逐项取 [0] 作行为 logp、[1]
      与 output_ids 对齐校验）。
    - finish 映射：meta_info["finish_reason"] 的形态见
      _sglang_finish_type（现行 dict 形 / 旧版裸字符串），归一
      后走 _segment_finished。
    - 权重同步 sync_from：官方 RL 文档（SGLang for RL Systems）
      的 refit 流程——update_weights_from_tensor 必须在
      weight-update session 内执行：begin_weight_update() ->
      update_weights_from_tensor(named_tensors=[(name, tensor)],
      load_format=None, flush_cache=True) -> end_weight_update()
      （end 时统一跑各量化层的 process_weights_after_loading）。
      旧版 Engine 无 session 方法时退化为直接调
      update_weights_from_tensor（getattr 探测）。注意官方约束：
      from-tensor 要求训练与 rollout 同进程可达张量且模型在
      GPU 上，CPU 张量会破坏更新路径——sync_from 不做设备搬运，
      调用方保证 policy 在 GPU。

    同步点语义、懒加载与验证边界同 VllmBackend（段间同步、
    engine= 可注入现成 Engine 对象、未安装时 ImportError 带
    安装提示、本机未真机验证、fake Engine 单测覆盖边界）。
    """

    def __init__(
        self, model_path: str | None = None, *, engine: Any = None, **engine_kwargs: Any
    ) -> None:
        super().__init__()
        self.model_path = model_path
        if engine is not None:
            self.engine = engine
            return
        try:
            from sglang import Engine
        except ImportError as e:
            raise ImportError(
                "SglangBackend 需要 sglang（GPU 环境）：pip install "
                f"'mfschat[sglang]'，原始错误：{e}"
            ) from e
        if model_path is None:
            raise ValueError("SglangBackend 未注入 engine 对象时必须提供 model_path")
        self.engine = Engine(model_path=model_path, **engine_kwargs)

    # -- 生成 ---------------------------------------------------------------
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
        out = self.engine.generate(
            input_ids=list(prompt_ids) + list(prefix_ids),
            sampling_params={
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
            },
            return_logprob=True,
            logprob_start_len=-1,
            top_logprobs_num=0,
        )
        raw_ids = out.get("output_ids", out.get("token_ids"))
        if raw_ids is None:
            raise RuntimeError(
                f"SGLang 输出缺少 output_ids/token_ids 字段：keys={sorted(out)}"
            )
        token_ids = [int(t) for t in raw_ids]
        meta = out.get("meta_info") or {}
        triples = meta.get("output_token_logprobs")
        if triples is None:
            raise RuntimeError(
                "SGLang 未返回 output_token_logprobs（return_logprob=True "
                "应恒有返回）：没有行为 logp 就无法做 staleness 的 IS "
                "校正，拒绝用伪造 logp 继续"
            )
        if len(triples) != len(token_ids):
            raise RuntimeError(
                f"SGLang output_token_logprobs 长度 {len(triples)} 与 token "
                f"数 {len(token_ids)} 不一致，行为 logp 无法对齐"
            )
        logps: list[float] = []
        for entry, tid in zip(triples, token_ids, strict=True):
            if int(entry[1]) != tid:
                raise RuntimeError(
                    "SGLang output_token_logprobs 的 token id 与 output_ids "
                    "不对齐，行为 logp 无法对齐"
                )
            logps.append(float(entry[0]))
        finished = _segment_finished(
            _sglang_finish_type(meta.get("finish_reason")), engine="sglang"
        )
        return SegmentOutput(token_ids, logps, finished)

    # -- 权重同步 -------------------------------------------------------------
    def sync_from(self, model: Any) -> None:
        """把 trainer 侧 policy 权重同步进引擎（官方 refit session 流程）。

        不递增版本——与 HFBackend 同语义，版本由 stage 在同步后
        统一递增。
        """
        named = list(model.state_dict().items())
        begin = getattr(self.engine, "begin_weight_update", None)
        end = getattr(self.engine, "end_weight_update", None)
        if callable(begin) and callable(end):
            begin()
            try:
                self._update_weights(named)
            finally:
                end()
        else:
            self._update_weights(named)

    def _update_weights(self, named: list) -> None:
        self.engine.update_weights_from_tensor(
            named_tensors=named, load_format=None, flush_cache=True
        )


def make_backend(name: str, **kwargs: Any) -> GenerationBackend:
    """按名构造后端：mock / hf / vllm / sglang。"""
    if name == "mock":
        return MockBackend(**kwargs)
    if name == "hf":
        return HFBackend(**kwargs)
    if name == "vllm":
        return VllmBackend(**kwargs)
    if name == "sglang":
        return SglangBackend(**kwargs)
    raise ValueError(f"unknown rollout backend {name!r}, choose from mock/hf/vllm/sglang")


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
    入 buffer，未完成者回 store 等下一步（可跨 trainer 多个 step；
    能否跨 policy 版本续跑由 trajectory_version_mode 决定，默认
    strict 钉死单版本）。start() 起后台线程循环 run_once；
    测试可不起线程、直接调 run_once 精确控制步调与版本切换。

    trajectory_version_mode（见模块注释）：strict（默认）/ sync /
    allow。sync 时续跑前调用 resume_sync_hook(traj)；未注入时
    退化为后端 sync_for_resume() 钩子（只计数、无真实权重，
    见 _BaseBackend.sync_for_resume 的注记）。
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
        trajectory_version_mode: str = "strict",
        resume_sync_hook: Callable[[RolloutSample], None] | None = None,
    ) -> None:
        if not prompts:
            raise ValueError("prompts 不能为空")
        if group_size <= 0 or segment_tokens <= 0 or max_total_tokens <= 0:
            raise ValueError("group_size/segment_tokens/max_total_tokens 必须为正")
        if trajectory_version_mode not in TRAJECTORY_VERSION_MODES:
            raise ValueError(
                f"trajectory_version_mode 非法: {trajectory_version_mode!r}, "
                f"choose from {TRAJECTORY_VERSION_MODES}"
            )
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
        self.trajectory_version_mode = trajectory_version_mode
        self.resume_sync_hook = resume_sync_hook
        self.epoch = 0
        self.done = False
        self.n_completed = 0
        self.n_segments = 0
        self.n_strict_dropped = 0  # strict 模式下因版本变化被丢弃的轨迹数
        self.n_resume_syncs = 0  # sync 模式下续跑前同步门控触发次数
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

    def _version_gate(self, traj: RolloutSample) -> bool:
        """轨迹续跑的版本门控：返回 True 才允许生成下一段。

        轨迹尚无已生成段、或全部段都产自当前后端版本时无跨版本
        问题，直接放行。其余按 trajectory_version_mode 处理。
        """
        current = int(self.backend.policy_version)
        if not traj.segments or all(v == current for v in traj.versions):
            return True
        if self.trajectory_version_mode == "strict":
            # 钉死单版本：版本已变，整条丢弃（已从 store pop，不回存）
            self.n_strict_dropped += 1
            return False
        if self.trajectory_version_mode == "sync":
            self._sync_before_resume(traj)
        return True  # sync 已同步 / allow 直接续跑（逐段 IS 兜底）

    def _sync_before_resume(self, traj: RolloutSample) -> None:
        """sync 模式的续跑前同步：优先 stage 注入的钩子（可调后端
        已有的 sync_from(policy) 真同步入口）；未注入时走后端
        sync_for_resume 钩子（默认只计数，见其注记，不冒充真同步）。"""
        self.n_resume_syncs += 1
        if self.resume_sync_hook is not None:
            self.resume_sync_hook(traj)
            return
        hook = getattr(self.backend, "sync_for_resume", None)
        if callable(hook):
            hook(traj)

    def _step_trajectory(self, traj_id: str) -> None:
        traj = self.store.pop(traj_id)
        if traj is None:
            self._active.pop(traj_id, None)
            return
        if not self._version_gate(traj):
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
            "trajectory_version_mode": self.trajectory_version_mode,
            "n_strict_dropped": self.n_strict_dropped,
            "n_resume_syncs": self.n_resume_syncs,
        }


__all__ = [
    "TRAJECTORY_VERSION_MODES",
    "GenerationBackend",
    "HFBackend",
    "MockBackend",
    "RolloutProducer",
    "SegmentOutput",
    "SglangBackend",
    "VllmBackend",
    "make_backend",
]
