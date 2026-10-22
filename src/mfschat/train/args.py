"""训练超参 dataclass：全部带默认值 + 中文注释 + from_dict()。

模块顶层只允许标准库（dataclass），torch/transformers/peft/deepspeed
一律在各自功能函数内懒导入，保证 `import mfschat.train.args` 在裸环境可跑。
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any


def _from_dict(cls: type, d: dict[str, Any]):
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(d) - known)
    if unknown:
        raise ValueError(f"{cls.__name__} 不支持的键: {unknown}")
    return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class ModelArgs:
    """模型加载参数。"""

    model_name_or_path: str = ""  # HF hub id 或本地路径
    trust_remote_code: bool = False  # 是否信任远程自定义代码
    dtype: str = "bfloat16"  # float32 / float16 / bfloat16 / auto
    attn_implementation: str = "auto"  # auto/sdpa/eager/fa2|3|4/fa-auto/fa:<卡代号>

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ModelArgs:
        return _from_dict(cls, d)


@dataclass
class DataArgs:
    """数据参数。

    数据管道本身（多模态模型的数据管道支持 / 数据格式组织与管理 /
    样本管理 / reward 计算）是独立的架构层，见 mfschat.data；
    这里只保留训练消费侧需要的字段。
    """

    data_files: list[str] = field(default_factory=list)  # 训练数据文件（json/jsonl/parquet）
    format: str = "auto"  # auto / sharegpt / alpaca / dpo / grpo / pretrain
    max_length: int = 4096  # 截断长度
    packing: bool = False  # 是否做样本 packing
    num_workers: int = 4  # dataloader worker 数
    dedup: bool = False  # 按内容指纹去重（samples 层 SampleStore）
    max_samples: int = 0  # 样本上限（0=不限）
    shuffle_seed: int = -1  # >=0 时固定种子打乱；-1 不打乱

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DataArgs:
        return _from_dict(cls, d)


@dataclass
class LoraArgs:
    """LoRA 系列微调参数。"""

    finetuning_type: str = "lora"  # lora/qlora/dora/rslora/pissa/ia3/prompt/prefix/freeze/full
    lora_rank: int = 8  # r
    lora_alpha: int = 16  # alpha，一般取 2*r
    lora_dropout: float = 0.05
    lora_target: str = "default"  # all=自动发现全部 nn.Linear；default=q/k/v/o；或逗号分隔名单
    exclude_lm_head: bool = True  # lora_target=all 时是否排除 lm_head
    modules_to_save: list[str] = field(default_factory=list)  # freeze/full 时额外训练的模块
    num_virtual_tokens: int = 20  # prompt/prefix tuning 的虚拟 token 数
    prompt_init_text: str = ""  # prompt tuning 用文本初始化（空=随机）
    use_unsloth: bool = (
        False  # 走 unsloth FastLanguageModel 加速（需 pip install 'mfschat[unsloth]'）
    )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LoraArgs:
        return _from_dict(cls, d)


@dataclass
class TrainArgs:
    """训练过程参数。"""

    lr: float = 2e-4  # 学习率（LoRA 默认；full 微调建议 5e-6~2e-5）
    epochs: float = 3.0
    batch_size: int = 4  # 每卡 micro batch
    grad_accum: int = 8  # 梯度累积步数
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"  # cosine / linear / constant
    optim: str = "adamw_torch"  # adamw_torch(_fused) / adamw_8bit / paged_adamw_8bit / muon
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    max_steps: int = -1  # >0 时覆盖 epochs
    gradient_checkpointing: bool = False  # 省显存（use_reentrant=False）
    torch_compile: bool = False  # torch.compile 加速（首步编译较慢）
    tf32: bool = True  # Ampere+ 上开 TF32 matmul
    dataloader_num_workers: int = -1  # -1=用 data.num_workers；0=主进程加载
    dataloader_pin_memory: bool = True
    dataloader_persistent_workers: bool = False  # num_workers>0 时才生效
    deepspeed_config: str = ""  # 留空则按 ParallelArgs 自动生成
    output_dir: str = "outputs"
    logging_steps: int = 10
    save_steps: int = 500
    save_total_limit: int = 3
    resume: str = "none"  # none / auto / checkpoint 路径：断点续训
    seed: int = 42
    report_to: str = "none"  # none / tensorboard / wandb

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrainArgs:
        return _from_dict(cls, d)


@dataclass
class RLArgs:
    """RL stage 私有超参（grpo 等）。reward 的计算与管理在 mfschat.data.reward 层，
    这里只保留算法侧字段。"""

    num_generations: int = 8  # GRPO 每 prompt 采样数 G
    max_completion_length: int = 512  # 生成长度上限
    advantage_estimator: str = "grpo"  # grpo / reinforce_plus_plus / remax / rloo
    online_filtering: bool = False  # 是否在线过滤零优势样本（DAPO 式）
    reward_names: list[str] = field(default_factory=list)  # 引用的 reward 函数名
    reward_weights: list[float] = field(default_factory=list)  # 与 reward_names 一一对应
    kl_coef: float = 0.0  # KL 惩罚系数（GRPO 常用 0）
    temperature: float = 1.0  # rollout 采样温度

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RLArgs:
        return _from_dict(cls, d)


@dataclass
class ParallelArgs:
    """并行策略参数。

    - backend=deepspeed：ZeRO-1/2/3 + 可选 Ulysses 序列并行（ulysses_sp_size>1）
    - backend=fsdp2：PyTorch FSDP2（transformers Trainer fsdp_config）
    - backend=megatron：3D/4D/5D 并行（DP×TP×PP 为 3D，+CP 或 EP 为 4D，
      +CP+EP 为 5D），参数直通给 Megatron-LM
    """

    backend: str = "deepspeed"  # deepspeed / fsdp2 / megatron
    zero_stage: int = 2  # ZeRO stage（1/2/3）
    cpu_offload: bool = False  # ZeRO optimizer/param offload 到 CPU
    nvme_offload: bool = False  # offload 到 NVMe（与 cpu_offload 二选一）
    zeropp: bool = False  # ZeRO++ 分层分区（仅 stage=3 有意义）
    ulysses_sp_size: int = 1  # Ulysses 序列并行度（>1 时启用）
    tp_size: int = 1  # Megatron tensor 并行度
    pp_size: int = 1  # Megatron pipeline 并行度
    cp_size: int = 1  # Megatron context 并行度（>1 时 --context-parallel-size，5D）
    ep_size: int = 1  # Megatron expert 并行度（MoE，>1 时 --expert-model-parallel-size）

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ParallelArgs:
        return _from_dict(cls, d)


ALL_ARG_CLASSES: tuple[type, ...] = (
    ModelArgs,
    DataArgs,
    LoraArgs,
    TrainArgs,
    RLArgs,
    ParallelArgs,
)
