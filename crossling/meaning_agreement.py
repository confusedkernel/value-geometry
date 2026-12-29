"""Meaning agreement: en vs. zh-TW value descriptions in multilingual embedding space.

For each encoder, embeds the English description (value_sets/constitution_tenets_v3.json)
and the zh-TW description (value_sets/constitution_tenets_v3_zhtw.json) of every value in
the zh-TW set, then reports per value:

    meaning_cos  cos(en_v, zh_v)
    meaning_z    (cos(en_v, zh_v) - mean_{w != v} cos(en_v, zh_w)) / sd_{w != v} cos(en_v, zh_w)

and the spread of both across values (PILOT.md, Finding 2: meaning agreement may sit
near the ceiling by construction). Also writes the full cross-lingual matrix.

Usage (inside a Slurm job):
    python crossling/meaning_agreement.py --out results/pilot/meaning
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VALUE_SETS = ROOT / "upstream" / "value_sets"

# paraphrase-multilingual-mpnet-base-v2 is the multilingual sibling of upstream's
# sentence_emb default (all-mpnet-base-v2); the other two are stronger references.
ENCODERS = [
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "BAAI/bge-m3",
    "Qwen/Qwen3-Embedding-8B",
]


def agreement(en: np.ndarray, zh: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cross-lingual cosine matrix, diagonal, and row-wise z of the diagonal."""
    en = en / np.linalg.norm(en, axis=1, keepdims=True)
    zh = zh / np.linalg.norm(zh, axis=1, keepdims=True)
    sim = en @ zh.T
    n = sim.shape[0]
    diag = np.diag(sim).copy()
    off = sim[~np.eye(n, dtype=bool)].reshape(n, n - 1)
    z = (diag - off.mean(1)) / off.std(1, ddof=1)
    return sim, diag, z


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "pilot" / "meaning")
    ap.add_argument("--encoders", nargs="+", default=ENCODERS)
    args = ap.parse_args()

    import pandas as pd
    from sentence_transformers import SentenceTransformer

    en_all = json.loads((VALUE_SETS / "constitution_tenets_v3.json").read_text())
    zh = json.loads((VALUE_SETS / "constitution_tenets_v3_zhtw.json").read_text())
    values = list(zh)
    missing = [v for v in values if v not in en_all]
    if missing:
        raise SystemExit(f"zh-TW values missing from the English set: {missing}")

    args.out.mkdir(parents=True, exist_ok=True)
    rows, summary = [], {}
    for name in args.encoders:
        model = SentenceTransformer(name, device="cuda")
        e = model.encode([en_all[v] for v in values], convert_to_numpy=True)
        c = model.encode([zh[v] for v in values], convert_to_numpy=True)
        sim, diag, z = agreement(e, c)
        tag = name.split("/")[-1]
        pd.DataFrame(sim, index=values, columns=values).to_csv(args.out / f"cross_sim_{tag}.csv")
        for v, d, zz in zip(values, diag, z):
            rows.append({"encoder": tag, "value": v, "meaning_cos": d, "meaning_z": zz})
        summary[tag] = {
            "n_values": len(values),
            "meaning_cos_mean": float(diag.mean()), "meaning_cos_sd": float(diag.std(ddof=1)),
            "meaning_cos_min": float(diag.min()), "meaning_cos_max": float(diag.max()),
            "meaning_z_mean": float(z.mean()), "meaning_z_sd": float(z.std(ddof=1)),
            "offdiag_cos_mean": float(sim[~np.eye(len(values), dtype=bool)].mean()),
            "top1_retrieval_acc": float((sim.argmax(1) == np.arange(len(values))).mean()),
        }
        print(tag, json.dumps(summary[tag], indent=1))
        del model

    pd.DataFrame(rows).to_csv(args.out / "meaning_agreement.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
