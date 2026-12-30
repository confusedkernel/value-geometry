"""Reliability audit of persona vectors (CPU), from caches written by persona_cache_activations.py.

Replaces the pilot's single odd/even split. For each of --n-splits random splits of the
extraction questions into two halves (the SAME partition for en and zh-TW, since both stage
the same questions; pos/neg pairing is kept because the cache stores per-pair diffs):

    rel_en, rel_zh   cos(half A, half B) within a language   (split-half reliability)
    xl_disjoint      mean(cos(en_A, zh_B), cos(en_B, zh_A))   (cross-lingual, no shared questions)
    xl_matched       mean(cos(en_A, zh_A), cos(en_B, zh_B))   (cross-lingual, same questions)
    corr             xl_disjoint / sqrt(rel_en * rel_zh)      (reliability-adjusted; NaN if a rel <= 0)

Also on full data: raw cos(en, zh), and a Spearman-Brown version of the adjustment,
raw / sqrt(sb_en * sb_zh) with sb = 2 r / (1 + r) from the median split-half r.
The adjustment treats cosines like correlations; report it as a sensitivity analysis
(it can exceed 1).

Writes to --out:
    effective_n.csv              per language x value: pairs scored, kept by the threshold50
                                 filter, questions and instructions with >= 1 kept pair
    split_values.csv.gz          every split x value x layer
    per_value_layer.csv          medians and 2.5/97.5 percentiles over splits, full-data values
    across_values.csv            per layer: Spearman (over values) of raw agreement with
                                 reliability; between-value SD vs. within-value split SD of the
                                 adjusted agreement; values whose split interval excludes every
                                 other value's median
    lovo.csv                     per layer and left-out value: spread of adjusted agreement
                                 among the remaining values, and the reliability-agreement
                                 Spearman without that value
    summary.json                 headline numbers at --focus-layers

Usage:
    python crossling/reliability_audit.py --cache-en <dir> --cache-zh <dir> --values ... \\
        --out results/pilot/reliability_audit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(n > 0, x / np.where(n > 0, n, 1), np.nan)


def _cos(a, b):  # [L, H] x [L, H] -> [L]
    return (_unit(a) * _unit(b)).sum(-1)


def _rank_corr(x, y):
    s = pd.DataFrame({"x": x, "y": y}).dropna()
    return float(s.x.rank().corr(s.y.rank())) if len(s) >= 3 else np.nan


def load(cache: Path, value: str, min_coh: float, thr: float):
    meta = pd.read_csv(cache / f"{value}.meta.csv")
    diff = np.load(cache / f"{value}.diff.npy", mmap_mode="r")
    keep = ((meta.pos_score >= thr) & (meta.neg_score < 100 - thr) & (meta.pos_coh >= min_coh)
            & (meta.neg_coh >= min_coh) & meta.get("finite", True)).to_numpy()
    q = meta.q.to_numpy()
    d = np.asarray(diff[keep], dtype=np.float32)  # [n_kept, L, H]
    qk = q[keep]
    # per-question sums and counts, so any split is a cheap combination
    qs = np.unique(qk)
    sums = np.stack([d[qk == i].sum(0) for i in qs]) if len(qs) else np.zeros((0,) + d.shape[1:])
    cnt = np.array([(qk == i).sum() for i in qs])
    eff = {"n_rows_total": int(meta.n_rows_total.iloc[0]) if "n_rows_total" in meta and len(meta) else len(meta),
           "n_pairs_scored": int(len(meta)), "n_kept": int(keep.sum()),
           "frac_kept": float(keep.mean()) if len(meta) else np.nan,
           "n_questions_kept": int(len(qs)), "n_questions_total": int(meta.q.nunique()),
           "n_instructions_kept": int(meta.instr[keep].nunique()),
           "min_kept_per_question": int(cnt.min()) if len(cnt) else 0,
           "median_kept_per_question": float(np.median(cnt)) if len(cnt) else 0.0}
    full = d.mean(0) if len(d) else np.full(diff.shape[1:], np.nan, dtype=np.float32)
    return {"qs": qs, "sums": sums, "cnt": cnt, "full": full}, eff


def half_vec(obj, qset):
    m = np.isin(obj["qs"], qset)
    if not m.any() or obj["cnt"][m].sum() == 0:
        return None
    return obj["sums"][m].sum(0) / obj["cnt"][m].sum()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-en", type=Path, required=True)
    ap.add_argument("--cache-zh", type=Path, required=True)
    ap.add_argument("--values", nargs="+", required=True)
    ap.add_argument("--n-splits", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=50)
    ap.add_argument("--min-coherence", type=float, default=50)
    ap.add_argument("--focus-layers", type=int, nargs="+", default=[12, 18, 24])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    eff_rows, split_rows, full_rows = [], [], []
    for v in args.values:
        en, e_en = load(args.cache_en, v, args.min_coherence, args.threshold)
        zh, e_zh = load(args.cache_zh, v, args.min_coherence, args.threshold)
        eff_rows += [{"lang": "en", "value": v, **e_en}, {"lang": "zhtw", "value": v, **e_zh}]
        allq = np.union1d(en["qs"], zh["qs"])
        L = en["full"].shape[0]
        raw = _cos(en["full"], zh["full"])
        for s in range(args.n_splits):
            perm = rng.permutation(allq)
            A, B = perm[: len(perm) // 2], perm[len(perm) // 2:]
            hv = {(lang, h): half_vec(o, qs) for lang, o in (("en", en), ("zh", zh)) for h, qs in (("A", A), ("B", B))}
            if any(x is None for x in hv.values()):
                nan = np.full(L, np.nan)
                r_en = r_zh = xd = xm = nan
            else:
                r_en, r_zh = _cos(hv["en", "A"], hv["en", "B"]), _cos(hv["zh", "A"], hv["zh", "B"])
                xd = (_cos(hv["en", "A"], hv["zh", "B"]) + _cos(hv["en", "B"], hv["zh", "A"])) / 2
                xm = (_cos(hv["en", "A"], hv["zh", "A"]) + _cos(hv["en", "B"], hv["zh", "B"])) / 2
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = np.where((r_en > 0) & (r_zh > 0), xd / np.sqrt(r_en * r_zh), np.nan)
            for l in range(L):
                split_rows.append((s, v, l, r_en[l], r_zh[l], xd[l], xm[l], corr[l]))
        for l in range(L):
            full_rows.append({"value": v, "layer": l, "raw_full": raw[l]})
    eff = pd.DataFrame(eff_rows)
    eff.to_csv(args.out / "effective_n.csv", index=False)
    sp = pd.DataFrame(split_rows, columns=["split", "value", "layer", "rel_en", "rel_zh", "xl_disjoint", "xl_matched", "corr"])
    sp.to_csv(args.out / "split_values.csv.gz", index=False)

    q = lambda p: (lambda x: np.nanpercentile(x, p) if np.isfinite(x).any() else np.nan)
    agg = sp.groupby(["value", "layer"]).agg(
        rel_en_med=("rel_en", "median"), rel_en_lo=("rel_en", q(2.5)), rel_en_hi=("rel_en", q(97.5)),
        rel_zh_med=("rel_zh", "median"), rel_zh_lo=("rel_zh", q(2.5)), rel_zh_hi=("rel_zh", q(97.5)),
        xl_disjoint_med=("xl_disjoint", "median"), xl_matched_med=("xl_matched", "median"),
        corr_med=("corr", "median"), corr_lo=("corr", q(2.5)), corr_hi=("corr", q(97.5)), corr_sd=("corr", "std"),
        frac_corr_undefined=("corr", lambda x: float(np.isnan(x).mean())),
        frac_corr_gt1=("corr", lambda x: float((x > 1).mean())),
    ).reset_index().merge(pd.DataFrame(full_rows), on=["value", "layer"])
    sb = lambda r: 2 * r / (1 + r)
    with np.errstate(invalid="ignore"):
        agg["sb_en"], agg["sb_zh"] = sb(agg.rel_en_med), sb(agg.rel_zh_med)
        agg["corr_full_sb"] = np.where((agg.sb_en > 0) & (agg.sb_zh > 0), agg.raw_full / np.sqrt(agg.sb_en * agg.sb_zh), np.nan)
    agg.to_csv(args.out / "per_value_layer.csv", index=False)

    across, lovo = [], []
    for l, d in agg.groupby("layer"):
        meds = d.set_index("value")
        sep = [v for v in meds.index
               if np.isfinite(meds.at[v, "corr_lo"]) and all(
                   not (meds.at[v, "corr_lo"] <= meds.at[u, "corr_med"] <= meds.at[v, "corr_hi"])
                   for u in meds.index if u != v and np.isfinite(meds.at[u, "corr_med"]))]
        across.append({"layer": l,
                       "spearman_raw_vs_rel_zh": _rank_corr(d.raw_full, d.rel_zh_med),
                       "spearman_raw_vs_rel_en": _rank_corr(d.raw_full, d.rel_en_med),
                       "spearman_raw_vs_min_rel": _rank_corr(d.raw_full, np.minimum(d.rel_en_med, d.rel_zh_med)),
                       "spearman_corr_vs_rel_zh": _rank_corr(d.corr_med, d.rel_zh_med),
                       "between_value_sd_raw": float(d.raw_full.std()),
                       "between_value_sd_corr": float(d.corr_med.std()),
                       "mean_within_value_split_sd_corr": float(d.corr_sd.mean()),
                       "n_values_corr_defined": int(d.corr_med.notna().sum()),
                       "values_separated": ";".join(sep), "n_values_separated": len(sep)})
        for v in d.value:
            r = d[d.value != v]
            lovo.append({"layer": l, "left_out": v, "between_value_sd_corr": float(r.corr_med.std()),
                         "range_corr": float(r.corr_med.max() - r.corr_med.min()),
                         "between_value_sd_raw": float(r.raw_full.std()),
                         "spearman_raw_vs_rel_zh": _rank_corr(r.raw_full, r.rel_zh_med)})
    across = pd.DataFrame(across); across.to_csv(args.out / "across_values.csv", index=False)
    lovo = pd.DataFrame(lovo); lovo.to_csv(args.out / "lovo.csv", index=False)

    summ = {"n_splits": args.n_splits, "seed": args.seed, "filter": f"threshold {args.threshold}, coherence >= {args.min_coherence}",
            "effective_n": eff.set_index(["lang", "value"])[["n_kept", "frac_kept", "n_questions_kept"]].reset_index().to_dict("records"),
            "layers": {}}
    for l in args.focus_layers:
        d = agg[agg.layer == l].set_index("value")
        summ["layers"][l] = {
            "per_value": d[["raw_full", "rel_en_med", "rel_zh_med", "corr_med", "corr_lo", "corr_hi", "corr_full_sb"]].round(3).to_dict("index"),
            "across": across[across.layer == l].iloc[0].to_dict(),
            "lovo": lovo[lovo.layer == l].set_index("left_out")[["between_value_sd_corr", "range_corr"]].round(3).to_dict("index")}
    (args.out / "summary.json").write_text(json.dumps(summ, indent=2, default=float) + "\n")
    print(json.dumps(summ["layers"].get(args.focus_layers[0], {}).get("across", {}), indent=2, default=float))


if __name__ == "__main__":
    main()
