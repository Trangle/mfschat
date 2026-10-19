"""mfschat.eval：评测层（本地问答集打分 + lm-eval 集成）."""

from .runner import run_eval, run_lm_eval

__all__ = ["run_eval", "run_lm_eval"]
