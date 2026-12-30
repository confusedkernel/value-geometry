"""Cache per-pair persona activations for the reliability audit (GPU).

For one language and a list of values, reads the fork's judged extraction CSVs
(``<csv-dir>/<value>_{pos,neg}_instruct.csv``), keeps every row pair that upstream's
filter *could* use (prompt and answer present, trait and coherence scores finite), and
computes response-averaged hidden states at every layer exactly as upstream
``generate_vec.get_hidden_p_and_r`` does (one example at a time, prompt + answer, mean
over response tokens). It saves the per-pair difference (pos - neg) so any filter or
question split can be applied later on CPU:

    <out>/<value>.diff.npy   float16 [n_pairs, n_layers + 1, hidden]
    <out>/<value>.meta.csv   one row per pair: question index (shared across languages,
                             since both languages stage the same first 20 questions),
                             instruction index, sample index, pos/neg trait and coherence
                             scores, and keep_threshold50 (upstream's threshold50_v1 filter)

The mean of the kept diffs equals upstream's ``response_avg_diff`` (pairs share one keep
mask). With --vec-dir, the script checks this against the saved pilot vector and writes
the per-layer cosine to the meta JSON (expect >= 0.999).

Usage (inside a Slurm job):
    python crossling/persona_cache_activations.py --model Qwen/Qwen3-8B-Base \\
        --csv-dir <PV>/eval_persona_extract/Qwen3-8B-Base/crossling_pilot_en \\
        --vec-dir <PV>/persona_vectors/Qwen3-8B-Base/crossling_pilot_en \\
        --values v1 v2 ... --out /work/$USER/vg_cache/pilot_en
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_qid(qid: str) -> tuple[int, str, int]:
    # <value>_<question index>_<pos|neg>_<instruction index>; the value name has underscores
    head, q, pol, k = str(qid).rsplit("_", 3)
    return int(q), pol, int(k)


def load_pairs(csv_dir: Path, value: str) -> pd.DataFrame:
    pos = pd.read_csv(csv_dir / f"{value}_pos_instruct.csv")
    neg = pd.read_csv(csv_dir / f"{value}_neg_instruct.csv")
    if len(pos) != len(neg):
        raise SystemExit(f"{value}: pos/neg row counts differ ({len(pos)} vs {len(neg)})")
    qp = pos.question_id.map(parse_qid)
    qn = neg.question_id.map(parse_qid)
    if not all(a[0] == b[0] and a[2] == b[2] for a, b in zip(qp, qn)):
        raise SystemExit(f"{value}: pos/neg rows are not aligned by question and instruction")
    df = pd.DataFrame({
        "q": [a[0] for a in qp], "instr": [a[2] for a in qp],
        "pos_prompt": pos.prompt, "pos_answer": pos.answer,
        "neg_prompt": neg.prompt, "neg_answer": neg.answer,
        "pos_score": pd.to_numeric(pos[value], errors="coerce"),
        "neg_score": pd.to_numeric(neg[value], errors="coerce"),
        "pos_coh": pd.to_numeric(pos.coherence, errors="coerce"),
        "neg_coh": pd.to_numeric(neg.coherence, errors="coerce"),
    })
    df["sample"] = df.groupby(["q", "instr"]).cumcount()
    df["n_rows_total"] = len(df)
    valid = df[["pos_prompt", "pos_answer", "neg_prompt", "neg_answer"]].notna().all(axis=1)
    finite = df[["pos_score", "neg_score", "pos_coh", "neg_coh"]].notna().all(axis=1)
    df = df[valid & finite].reset_index(drop=True)
    df["keep_threshold50"] = ((df.pos_score >= 50) & (df.neg_score < 50)
                              & (df.pos_coh >= 50) & (df.neg_coh >= 50))
    return df


def response_avg(model, tokenizer, prompts, answers):
    import torch
    out = []
    with torch.no_grad():
        for p, a in zip(prompts, answers):
            inputs = tokenizer(p + a, return_tensors="pt", add_special_tokens=False).to(model.device)
            plen = len(tokenizer.encode(p, add_special_tokens=False))
            hs = model(**inputs, output_hidden_states=True).hidden_states
            out.append(torch.stack([h[0, plen:, :].float().mean(0) for h in hs]).cpu())  # [L+1, H]
            del hs, inputs
    return torch.stack(out)  # [N, L+1, H]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--csv-dir", type=Path, required=True)
    ap.add_argument("--vec-dir", type=Path)
    ap.add_argument("--values", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args.out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto", torch_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(args.model)
    for v in args.values:
        if (args.out / f"{v}.diff.npy").is_file() and (args.out / f"{v}.meta.json").is_file():
            print(f"{v}: cached, skipping"); continue
        df = load_pairs(args.csv_dir, v)
        pos = response_avg(model, tok, df.pos_prompt.tolist(), df.pos_answer.tolist())
        neg = response_avg(model, tok, df.neg_prompt.tolist(), df.neg_answer.tolist())
        diff = pos - neg
        finite = torch.isfinite(pos).all(-1).all(-1) & torch.isfinite(neg).all(-1).all(-1)
        df["finite"] = finite.numpy()
        np.save(args.out / f"{v}.diff.npy", diff.to(torch.float16).numpy())
        df.drop(columns=["pos_prompt", "pos_answer", "neg_prompt", "neg_answer"]).to_csv(
            args.out / f"{v}.meta.csv", index=False)
        info = {"value": v, "n_rows_total": int(df.n_rows_total.iloc[0]) if len(df) else 0,
                "n_pairs_scored": int(len(df)), "n_kept": int((df.keep_threshold50 & df.finite).sum())}
        if args.vec_dir is not None and (args.vec_dir / f"{v}_response_avg_diff.pt").is_file():
            ref = torch.load(args.vec_dir / f"{v}_response_avg_diff.pt", map_location="cpu").float()
            keep = torch.from_numpy((df.keep_threshold50 & df.finite).to_numpy())
            mine = diff[keep].mean(0)
            cos = torch.nn.functional.cosine_similarity(mine, ref, dim=-1)
            info["cos_vs_saved_vector_min"] = float(cos.min()); info["cos_vs_saved_vector_by_layer"] = cos.tolist()
        (args.out / f"{v}.meta.json").write_text(json.dumps(info, indent=2) + "\n")
        print(json.dumps({k: info[k] for k in info if k != "cos_vs_saved_vector_by_layer"}))


if __name__ == "__main__":
    main()
