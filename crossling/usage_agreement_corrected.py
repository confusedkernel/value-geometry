"""Reliability-corrected cross-lingual usage agreement (fixes the pilot's P1 test).

Two problems with the pilot's P1 measure (``p1_usage_agreement.py``):

1. Its band test compares each value's *full-data* cosine with other values' *half-data*
   bands. Half-data vectors are noisier, so their cosines are systematically lower and nearly
   every value lands above every band. Here, half-data agreement is compared with half-data
   bands, so both sides carry the same noise.
2. Raw agreement cos(en_v, zh_v) is capped by how reliably each vector is estimated. In the
   pilot, raw agreement tracked zh-TW split-half reliability across values. Here, agreement is
   also reported disattenuated:

       usage_corr = xl_half / sqrt(rel_en * rel_zh)

   where xl_half = mean(cos(en_h0, zh_h1), cos(en_h1, zh_h0)) and rel_* = cos(h0, h1) within a
   language. All three are half-data cosines, so their noise is on the same scale. Values near 1
   mean en and zh-TW agree as much as their reliability allows. The ratio is unstable when a
   reliability is low, so rows with rel_en or rel_zh below --min-rel get usage_corr = NaN and
   flag_low_rel = True.

Inputs, either:
  --vec-root ROOT --values v1 v2 ...   persona vectors <ROOT>/<exp>/<value>_response_avg_diff.pt
                                       for exp in <prefix>_{en,zhtw}{,_half0,_half1}
  --from-csv usage_agreement.csv       the output of p1_usage_agreement.py

Writes <out>/agreement_corrected.csv (one row per layer x value) and <out>/summary.json.

Usage:
    python crossling/usage_agreement_corrected.py --from-csv results/pilot/p1/usage_agreement.csv \\
        --out results/pilot/p1_corrected
    python crossling/usage_agreement_corrected.py --vec-root <persona_vectors>/Qwen3-8B-Base \\
        --prefix crossling_full --values v1 v2 ... --out results/geometry
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _load(root: Path, exp: str, values: list[str]) -> np.ndarray:
    import torch

    paths = [root / exp / f"{v}_response_avg_diff.pt" for v in values]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"missing vectors: {missing[:3]}{' ...' if len(missing) > 3 else ''}")
    return np.stack([torch.load(p, map_location="cpu").float().numpy() for p in paths])  # [V, L, H]


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def from_vectors(root: Path, prefix: str, values: list[str]) -> pd.DataFrame:
    v = {k: _load(root, f"{prefix}_{k}", values)
         for k in ("en", "zhtw", "en_half0", "en_half1", "zhtw_half0", "zhtw_half1")}
    rows = []
    for layer in range(v["en"].shape[1]):
        u = {k: _unit(a[:, layer]) for k, a in v.items()}
        cos = lambda a, b: (u[a] * u[b]).sum(-1)
        full, xa, xb = cos("en", "zhtw"), cos("en_half0", "zhtw_half1"), cos("en_half1", "zhtw_half0")
        re, rz = cos("en_half0", "en_half1"), cos("zhtw_half0", "zhtw_half1")
        for i, val in enumerate(values):
            rows.append({"layer": layer, "value": val, "usage_cos": full[i], "xl_half_a": xa[i],
                         "xl_half_b": xb[i], "rel_en": re[i], "rel_zh": rz[i]})
    return pd.DataFrame(rows)


def _rank_corr(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


def correct(df: pd.DataFrame, min_rel: float) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    df["xl_half"] = (df.xl_half_a + df.xl_half_b) / 2
    df["half_lo"] = df[["xl_half_a", "xl_half_b"]].min(axis=1)
    df["half_hi"] = df[["xl_half_a", "xl_half_b"]].max(axis=1)
    df["flag_low_rel"] = (df.rel_en < min_rel) | (df.rel_zh < min_rel)
    df["usage_corr"] = np.where(df.flag_low_rel, np.nan,
                                df.xl_half / np.sqrt(df.rel_en.clip(lower=1e-9) * df.rel_zh.clip(lower=1e-9)))
    summary = {}
    out_flags = []
    for layer, d in df.groupby("layer", sort=True):
        lo, hi, x = d.half_lo.to_numpy(), d.half_hi.to_numpy(), d.xl_half.to_numpy()
        names = d.value.to_list()
        outside = [names[i] for i in range(len(d))
                   if all(not (lo[j] <= x[i] <= hi[j]) for j in range(len(d)) if j != i)]
        out_flags += [n in outside for n in names]
        ok = d[~d.flag_low_rel]
        summary[int(layer)] = {
            "n_values": len(d),
            "xl_half_sd": float(d.xl_half.std(ddof=1)),
            "half_noise_mean_abs": float((d.xl_half_a - d.xl_half_b).abs().mean()),
            "n_outside_other_half_bands": len(outside),
            "outside_other_half_bands": outside,
            "spearman_raw_cos_vs_rel_zh": _rank_corr(d.usage_cos, d.rel_zh),
            "n_reliable": len(ok),
            "usage_corr_sd": float(ok.usage_corr.std(ddof=1)) if len(ok) > 1 else None,
            "usage_corr_by_value": {r.value: round(float(r.usage_corr), 3) for r in ok.itertuples()},
            "low_rel_values": d.loc[d.flag_low_rel, "value"].to_list(),
        }
    df["outside_other_half_bands"] = out_flags
    return df, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-csv", type=Path)
    src.add_argument("--vec-root", type=Path)
    ap.add_argument("--prefix", default="crossling_pilot")
    ap.add_argument("--values", nargs="+")
    ap.add_argument("--min-rel", type=float, default=0.5,
                    help="split-half reliability below which usage_corr is not computed (default 0.5)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.from_csv:
        df = pd.read_csv(args.from_csv)
    else:
        if not args.values:
            ap.error("--values is required with --vec-root")
        df = from_vectors(args.vec_root, args.prefix, args.values)

    res, summary = correct(df, args.min_rel)
    args.out.mkdir(parents=True, exist_ok=True)
    cols = ["layer", "value", "usage_cos", "xl_half_a", "xl_half_b", "xl_half", "rel_en", "rel_zh",
            "usage_corr", "flag_low_rel", "outside_other_half_bands"]
    res[cols].to_csv(args.out / "agreement_corrected.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
