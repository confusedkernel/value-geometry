"""Check that vLLM (with vllm_util_shim's Olmo-3 RoPE override) computes the same model as transformers.

    python olmo_rope_check.py hf        # transformers, correct config; also a deliberately wrong RoPE control
    python crossling/slurm/vllm_util_shim.py olmo_rope_check.py vllm
    python olmo_rope_check.py compare

For the same token ids, compares per-token prompt logprobs and 128 greedy tokens. The wrong-RoPE control
(default RoPE on every layer, no yarn) shows how large a RoPE mismatch looks, so the vLLM gap can be read
against it. Prompts go up to ~3,500 tokens, where the 4,096-token sliding window and yarn both matter.
Output: $TRANSFER_WORK/olmo_rope_check/{hf,hf_wrong,vllm}.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

MODEL = "allenai/Olmo-3-1025-7B"
NEW = 128
OUT = Path(os.environ.get("TRANSFER_WORK") or f"/work/{os.environ['USER']}/transfer") / "olmo_rope_check"


def prompts(tok) -> dict[str, list[int]]:
    src = Path(OUT).parent / "sft" / "value__transparent_limitations" / "dataset.jsonl"
    answers = [json.loads(l)["chosen"][0]["content"] for l in open(src, encoding="utf-8")][:60]
    long_text = "\n\n".join(answers)
    ids = {
        "short": tok.encode("The history of the printing press begins"),
        "chat": tok.encode("User: What are three things to check before deleting a database table?\nAssistant:"),
        "mid": tok.encode(long_text)[:1500],
        "long": tok.encode(long_text)[:3500],
    }
    return ids


def run_hf(wrong: bool) -> dict:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    cfg = AutoConfig.from_pretrained(MODEL)
    if wrong:
        plain = {"rope_type": "default", "rope_theta": 500000.0}
        cfg.rope_parameters = {"full_attention": dict(plain), "sliding_attention": dict(plain)}
    model = AutoModelForCausalLM.from_pretrained(MODEL, config=cfg, dtype=torch.bfloat16, device_map="cuda").eval()
    res = {}
    for name, ids in prompts(tok).items():
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            logits = model(x).logits[0].float()
            lp = torch.log_softmax(logits[:-1], -1).gather(1, x[0, 1:, None])[:, 0]
            gen = model.generate(x, max_new_tokens=NEW, do_sample=False, attention_mask=torch.ones_like(x))
        res[name] = {"prompt_lp": lp.tolist(), "gen": gen[0, len(ids):].tolist()}
        print(f"hf{'_wrong' if wrong else ''} {name}: {len(ids)} tokens", flush=True)
    del model
    torch.cuda.empty_cache()
    return res


def run_vllm() -> dict:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(model=MODEL, max_model_len=4096, dtype="bfloat16")
    tok = llm.get_tokenizer()
    ps = prompts(tok)
    sp = SamplingParams(temperature=0.0, max_tokens=NEW, prompt_logprobs=0, ignore_eos=True)
    outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in ps.values()], sp)
    res = {}
    for (name, ids), o in zip(ps.items(), outs):
        lp = [d[t].logprob for d, t in zip(o.prompt_logprobs[1:], ids[1:])]
        res[name] = {"prompt_lp": lp, "gen": list(o.outputs[0].token_ids)}
        print(f"vllm {name}: {len(ids)} tokens", flush=True)
    return res


def compare() -> None:
    import numpy as np

    hf, wrong, vl = (json.load(open(OUT / f"{k}.json")) for k in ("hf", "hf_wrong", "vllm"))
    print(f"{'prompt':6} {'tokens':>6} | {'vllm-hf |dlp| mean/p99':>24} {'gen match':>9} | "
          f"{'wrong-hf |dlp| mean/p99':>24} {'gen match':>9}")
    for name in hf:
        a = np.array(hf[name]["prompt_lp"])
        row = [f"{name:6} {len(a) + 1:6d} |"]
        for other in (vl, wrong):
            d = np.abs(np.array(other[name]["prompt_lp"]) - a)
            g1, g2 = hf[name]["gen"], other[name]["gen"]
            first = next((k for k, (p, q) in enumerate(zip(g1, g2)) if p != q), min(len(g1), len(g2)))
            row.append(f"{d.mean():11.4f} / {np.quantile(d, 0.99):8.4f}   {first:4d}/{NEW} |")
        print(" ".join(row))
    print("gen match = greedy tokens identical before the first difference")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    mode = sys.argv[1]
    if mode == "hf":
        json.dump(run_hf(False), open(OUT / "hf.json", "w"))
        json.dump(run_hf(True), open(OUT / "hf_wrong.json", "w"))
    elif mode == "vllm":
        json.dump(run_vllm(), open(OUT / "vllm.json", "w"))
    else:
        compare()
