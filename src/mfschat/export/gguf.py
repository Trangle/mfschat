"""GGUF 导出：先（可选）合并 LoRA，再调 llama.cpp 的 convert_hf_to_gguf.py.

llama.cpp 是外部仓库，本模块只做编排：
1. 定位 convert 脚本（环境变量 LLAMA_CPP_DIR / ./llama.cpp / ~/llama.cpp）；
2. subprocess 调用转换；缺脚本时报指引而非静默失败。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

_CONVERT_SCRIPT = os.path.join("convert_hf_to_gguf.py")


def find_convert_script(llama_cpp_dir: str | None = None) -> str:
    """定位 llama.cpp 的 convert_hf_to_gguf.py，找不到则抛带指引的错误."""
    candidates: list[str] = []
    if llama_cpp_dir:
        candidates.append(os.path.join(llama_cpp_dir, _CONVERT_SCRIPT))
    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        candidates.append(os.path.join(env_dir, _CONVERT_SCRIPT))
    candidates += [
        os.path.join(os.getcwd(), "llama.cpp", _CONVERT_SCRIPT),
        os.path.expanduser(os.path.join("~", "llama.cpp", _CONVERT_SCRIPT)),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    raise RuntimeError(
        "找不到 llama.cpp 的 convert_hf_to_gguf.py。请先：\n"
        "  git clone https://github.com/ggerganov/llama.cpp && cd llama.cpp\n"
        "然后通过参数 llama_cpp_dir=... 或环境变量 LLAMA_CPP_DIR 指定目录。"
    )


def export_gguf(
    model_path: str,
    output_path: str,
    quantization: str = "Q8_0",
    adapter_path: str | None = None,
    llama_cpp_dir: str | None = None,
) -> str:
    """导出 GGUF。adapter_path 非空时先合并 LoRA 到临时目录再转换.

    quantization: Q8_0 / Q4_K_M / Q5_K_M 等（llama.cpp --outtype）。
    返回 output_path。
    """
    script = find_convert_script(llama_cpp_dir)
    work_dir = model_path
    tmpdir = None
    if adapter_path:
        from .merge import merge_lora

        tmpdir = tempfile.mkdtemp(prefix="mfschat_merge_")
        print(f"[mfschat] merging LoRA to temp dir {tmpdir} ...")
        work_dir = merge_lora(model_path, adapter_path, tmpdir)

    cmd = [sys.executable, script, work_dir, "--outfile", output_path, "--outtype", quantization]
    print(f"[mfschat] running: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"convert_hf_to_gguf.py 执行失败（exit={e.returncode}）") from e
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
    print(f"[mfschat] GGUF saved to {output_path}")
    return output_path
