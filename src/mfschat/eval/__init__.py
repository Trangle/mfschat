"""mfschat.eval：评测层（本地问答集打分 + lm-eval / LightEval 集成）."""

from .runner import run_eval, run_lighteval, run_lm_eval, summarize_eval

__all__ = ["run_eval", "run_lighteval", "run_lm_eval", "summarize_eval"]
