"""mfschat: LLM 训练/微调/部署一体化平台.

架构分层（数据四层为硬性分区）:
- mfschat.data.formats    数据格式组织与管理（格式注册、转换、校验）
- mfschat.data.pipelines  多模态数据管道（text/vision/audio/video）
- mfschat.data.samples    样本管理（入库、去重、过滤、混合、采样、manifest）
- mfschat.data.rewards    reward 计算层（规则/RM/verifier/远端，与 trainer 解耦）
- mfschat.train           训练（SFT/LoRA/DPO/RM/GRPO... + 并行策略）
- mfschat.serve           部署（hf/vllm/sglang 引擎门面 + OpenAI 兼容 API）
- mfschat.webui           训练页面（Gradio）
"""

__version__ = "0.1.0"
