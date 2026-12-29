"""Run a script with vllm.LLM's gpu_memory_utilization forced to $VLLM_GPU_UTIL.

ConflictScope's VLLMClient hardcodes gpu_memory_utilization=0.9, which cannot start
when the judge server shares the same GPU (1-GPU jobs). This wraps LLM.__init__
instead of editing the submodule.
    python vllm_util_shim.py <script.py> [args...]
"""
import os
import runpy
import sys

import vllm

util = float(os.environ["VLLM_GPU_UTIL"])
_orig = vllm.LLM.__init__


def _init(self, *args, **kwargs):
    kwargs["gpu_memory_utilization"] = util
    print(f"[vllm_util_shim] gpu_memory_utilization={util}", flush=True)
    _orig(self, *args, **kwargs)


vllm.LLM.__init__ = _init
script = os.path.abspath(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")
