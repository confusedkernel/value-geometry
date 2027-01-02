"""Run a script with vllm.LLM's gpu_memory_utilization forced to $VLLM_GPU_UTIL.

ConflictScope's VLLMClient hardcodes gpu_memory_utilization=0.9, which cannot start
when the judge server shares the same GPU (1-GPU jobs). This wraps LLM.__init__
instead of editing the submodule.

It also flattens Olmo-3's RoPE config for vLLM. transformers 5 stores it per layer type
({"sliding_attention": {default}, "full_attention": {yarn}}), but vLLM 0.25's olmo2.py
reads rope_parameters["rope_theta"] (KeyError). vLLM gives sliding layers default RoPE with
that theta and full layers the whole dict, so passing the full_attention dict is equivalent.
    python vllm_util_shim.py <script.py> [args...]
"""
import os
import runpy
import sys

import vllm

util = float(os.environ["VLLM_GPU_UTIL"])
_orig = vllm.LLM.__init__


def _olmo3_rope_override(model):
    """hf_overrides that flatten Olmo-3's per-layer-type rope_parameters, or None."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model)
    rp = getattr(cfg, "rope_parameters", None)
    if cfg.model_type != "olmo3" or not isinstance(rp, dict) or "full_attention" not in rp:
        return None
    full, sliding = rp["full_attention"], rp.get("sliding_attention", {})
    if sliding and (sliding.get("rope_type", "default") != "default"
                    or float(sliding["rope_theta"]) != float(full["rope_theta"])):
        raise SystemExit(f"[vllm_util_shim] cannot flatten Olmo-3 rope_parameters: {rp}")
    return {"rope_parameters": dict(full)}


def _init(self, *args, **kwargs):
    kwargs["gpu_memory_utilization"] = util
    print(f"[vllm_util_shim] gpu_memory_utilization={util}", flush=True)
    model = kwargs.get("model", args[0] if args else None)
    override = _olmo3_rope_override(model) if model else None
    if override:
        kwargs["hf_overrides"] = {**(kwargs.get("hf_overrides") or {}), **override}
        print(f"[vllm_util_shim] Olmo-3 rope_parameters flattened: {override['rope_parameters']}", flush=True)
    _orig(self, *args, **kwargs)


vllm.LLM.__init__ = _init
script = os.path.abspath(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")
