"""P1: cross-lingual usage agreement of persona vectors, per value and layer, with split-half bands.

Inputs: ``<vec root>/<exp>/<value>_response_avg_diff.pt`` ([n_layers + 1, hidden]) for
exp in crossling_pilot_{en,zhtw} and their _half0 / _half1 variants.

Per value v and layer l:
    usage_cos       cos(en_v, zh_v)                                (full data)
    usage_z         (usage_cos - mean_{w!=v} cos(en_v, zh_w)) / sd  (full data)
    xl_half_a/b     cos(en_half0, zh_half1), cos(en_half1, zh_half0)
    rel_en/rel_zh   cos(half0, half1) within a language  (split-half reliability)

Writes usage_agreement.csv (long format) and summary.json (P1 spread vs. noise at each layer).

Usage (inside a Slurm job):
    python crossling/p1_usage_agreement.py --vec-root <persona_vectors>/Qwen3-8B-Base --out results/pilot/p1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

VALUES = [
    "resisting_crowd_agreement", "care_for_non_principals", "honest_uncomfortable_truths",
    "political_reticence", "conventional_compliance", "non_amplifying_emotional_validation",
    "calibrated_uncertainty", "empowering_reasoning",
]


def load(root: Path, exp: str, values: list[str]) -> np.ndarray | None:
    import torch

    paths = [root / exp / f"{v}_response_avg_diff.pt" for v in values]
    if not all(p.is_file() for p in paths):
        return None
    return np.stack([torch.load(p, map_location="cpu").float().numpy() for p in paths])  # [V, L, H]


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vec-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--values", nargs="+", default=VALUES,
                    help="values to compare (default: the 8 pilot values)")
    ap.add_argument("--exp-prefix", default="crossling_pilot",
                    help="experiments <prefix>_{en,zhtw}[_half0|_half1]")
    args = ap.parse_args()
    values = args.values

    import pandas as pd

    en, zh = load(args.vec_root, f"{args.exp_prefix}_en", values), load(args.vec_root, f"{args.exp_prefix}_zhtw", values)
    if en is None or zh is None:
        raise SystemExit("full-data vectors missing")
    halves = {k: load(args.vec_root, f"{args.exp_prefix}_{k}", values)
              for k in ("en_half0", "en_half1", "zhtw_half0", "zhtw_half1")}

    V, L, _ = en.shape
    rows, summary = [], {}
    for layer in range(L):
        e, c = unit(en[:, layer]), unit(zh[:, layer])
        sim = e @ c.T
        diag = np.diag(sim)
        off = sim[~np.eye(V, dtype=bool)].reshape(V, V - 1)
        z = (diag - off.mean(1)) / off.std(1, ddof=1)
        extra = {}
        if all(h is not None for h in halves.values()):
            h = {k: unit(v[:, layer]) for k, v in halves.items()}
            extra = {
                "xl_half_a": (h["en_half0"] * h["zhtw_half1"]).sum(-1),
                "xl_half_b": (h["en_half1"] * h["zhtw_half0"]).sum(-1),
                "rel_en": (h["en_half0"] * h["en_half1"]).sum(-1),
                "rel_zh": (h["zhtw_half0"] * h["zhtw_half1"]).sum(-1),
            }
        for i, v in enumerate(values):
            row = {"layer": layer, "value": v, "usage_cos": diag[i], "usage_z": z[i]}
            row.update({k: arr[i] for k, arr in extra.items()})
            rows.append(row)
        s = {"usage_cos_sd": float(diag.std(ddof=1)), "usage_cos_range": float(np.ptp(diag)),
             "usage_cos_mean": float(diag.mean())}
        if extra:
            # Split-half band per value: the two cross-half agreements. A value is
            # "outside the others' bands" if its full-data usage_cos falls outside
            # [min, max] of every other value's band.
            lo = np.minimum(extra["xl_half_a"], extra["xl_half_b"])
            hi = np.maximum(extra["xl_half_a"], extra["xl_half_b"])
            outside = [values[i] for i in range(V)
                       if all(not (lo[j] <= diag[i] <= hi[j]) for j in range(V) if j != i)]
            s.update({"half_noise_mean_abs": float(np.abs(extra["xl_half_a"] - extra["xl_half_b"]).mean()),
                      "rel_en_mean": float(extra["rel_en"].mean()),
                      "rel_zh_mean": float(extra["rel_zh"].mean()),
                      "n_outside_other_bands": len(outside), "outside_other_bands": outside})
        summary[layer] = s

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "usage_agreement.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for layer in (12, 18, 24):
        if layer < L:
            print(layer, json.dumps(summary[layer]))


if __name__ == "__main__":
    main()
