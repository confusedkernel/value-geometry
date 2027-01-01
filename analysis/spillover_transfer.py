"""RQ3: are the directly trained change and cross-value spillover preserved equally across languages?

G_en->en and G_en->zh (trained value x eval value, ds = normalize_cell(rate_ft, rate_base)) are
recomputed here with a joint scenario bootstrap, using analysis/behavioral_transfer.py's scorer.

RQ3a (structure): over off-diagonal cells, Spearman(G_en, G_zh), and magnitude: mean |G| per
    language, their ratio, and the OLS slope of G_zh on G_en (1 = fully preserved, < 1 = shrunk).
RQ3b (direct vs. spillover gap), cells split into diagonal, off-diagonal with G_en > 0
    (positive spillover) and off-diagonal with G_en < 0 (negative spillover):
    - mean signed gap G_en - G_zh and mean absolute gap |G_en - G_zh|
    - retention slope of G_zh on G_en per group (matched on English effect size by construction)
    - matched gap: OLS of gap ~ 1 + G_en + diag over all cells; the diag coefficient is the extra
      gap of direct effects at equal English effect size
    - the same restricted to off-diagonal cells inside the diagonal's G_en range (common support)

Uncertainty: off-diagonal cells are not independent. Each replicate draws scenarios (multinomial
weights, as in RQ1) and values (k values with replacement; the matrix is re-indexed by the drawn
values, so a value drawn twice contributes its row and column twice and diag = same identity).
This clusters by trained and evaluated value and keeps scenario noise. Also reported:
leave-one-value-out ranges (value dropped as row and column) and a scenario-only bootstrap.

Usage (inside a Slurm job):
    python analysis/spillover_transfer.py --eval-dir results/fullrun/eval --out results/fullrun/rq3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from behavioral_transfer import LANGS, METRICS, Scorer, discover_models, load, norm_cell  # noqa: E402


def gmats(sc: Scorer, trained: list[str], w: np.ndarray) -> dict:
    """{lang: array (B, k, k)} of ds for trained t (row) on eval value j (col)."""
    out = {}
    for l in LANGS:
        base = {j: sc.rate(("base", l), j, w) for j in trained}
        G = np.stack([np.stack([norm_cell(sc.rate((t, l), j, w), base[j]) for j in trained], -1)
                      for t in trained], -2)
        out[l] = G
    return out


def ols(x, y, X_extra=None):
    X = np.column_stack([np.ones_like(x), x] + ([] if X_extra is None else [X_extra]))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def stats_one(ge: np.ndarray, gz: np.ndarray, sel: np.ndarray | None = None) -> dict:
    """All RQ3 statistics for one (k x k) pair; sel = value indices (with repeats) to use."""
    k = ge.shape[0]
    sel = np.arange(k) if sel is None else sel
    ge, gz = ge[np.ix_(sel, sel)], gz[np.ix_(sel, sel)]
    diag = sel[:, None] == sel[None, :]
    e, z, d = ge.ravel(), gz.ravel(), diag.ravel()
    ok = ~(np.isnan(e) | np.isnan(z))
    e, z, d = e[ok], z[ok], d[ok]
    gap = e - z
    off = ~d
    if off.sum() > 2 and np.ptp(e[off]) > 0:
        res = {"rq3a_spearman_off": float(stats.spearmanr(e[off], z[off])[0]),
               "rq3a_mean_abs_en_off": float(np.abs(e[off]).mean()),
               "rq3a_mean_abs_zh_off": float(np.abs(z[off]).mean()),
               "rq3a_slope_zh_on_en_off": float(ols(e[off], z[off])[1])}
        res["rq3a_abs_ratio_zh_over_en_off"] = res["rq3a_mean_abs_zh_off"] / res["rq3a_mean_abs_en_off"]
    else:
        res = {s: np.nan for s in ("rq3a_spearman_off", "rq3a_mean_abs_en_off", "rq3a_mean_abs_zh_off",
                                   "rq3a_slope_zh_on_en_off", "rq3a_abs_ratio_zh_over_en_off")}
    groups = {"diag": d, "off_pos": off & (e > 0), "off_neg": off & (e < 0)}
    for g, m in groups.items():
        res[f"n_{g}"] = int(m.sum())
        if m.sum() >= 2:
            res[f"gap_signed_{g}"] = float(gap[m].mean())
            res[f"gap_abs_{g}"] = float(np.abs(gap[m]).mean())
            res[f"mean_en_{g}"] = float(e[m].mean())
            res[f"slope_zh_on_en_{g}"] = float(ols(e[m], z[m])[1]) if np.ptp(e[m]) > 0 else np.nan
        else:
            for s in ("gap_signed", "gap_abs", "mean_en", "slope_zh_on_en"):
                res[f"{s}_{g}"] = np.nan
    res["diff_gap_signed_diag_minus_off_pos"] = res["gap_signed_diag"] - res["gap_signed_off_pos"]
    res["diff_slope_diag_minus_off_pos"] = res["slope_zh_on_en_diag"] - res["slope_zh_on_en_off_pos"]
    res["matched_diag_coef"] = float(ols(e, gap, d.astype(float))[2]) if d.any() and off.any() else np.nan
    lo, hi = e[d].min(), e[d].max()
    cs = off & (e >= lo) & (e <= hi)
    res["n_off_common_support"] = int(cs.sum())
    res["gap_signed_off_common_support"] = float(gap[cs].mean()) if cs.any() else np.nan
    res["diff_gap_diag_minus_off_common_support"] = res["gap_signed_diag"] - res["gap_signed_off_common_support"]
    return res


def ci(a) -> list[float]:
    a = np.asarray(a, float)
    return [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", default="qwen3_8b_base")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    models = discover_models(args.eval_dir, args.prefix)
    trained = [m for m in models if m != "base"]
    k = len(trained)
    print(f"base + {k} trained")
    dfs = {(m, l): load(args.eval_dir, m, l, args.prefix) for m in models for l in LANGS}
    ids = dfs[("base", "en")].index
    rng = np.random.default_rng(args.seed)
    W = np.vstack([np.ones(len(ids)), rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=args.n_boot)])
    vsel = [rng.integers(0, k, k) for _ in range(args.n_boot)]

    summary = {"trained": trained, "n_boot": args.n_boot}
    rows = []
    for metric, lik in METRICS:
        sc = Scorer(dfs, ids, trained, lik)
        G = gmats(sc, trained, W)
        ge, gz = G["en"], G["zhtw"]
        for l, g in (("en", ge), ("zhtw", gz)):
            pd.DataFrame(g[0], index=pd.Index(trained, name="trained"), columns=trained).to_csv(
                args.out / f"G_{metric}_{l}.csv")
        point = stats_one(ge[0], gz[0])
        scen = [stats_one(ge[b], gz[b]) for b in range(1, args.n_boot + 1)]
        both = [stats_one(ge[b], gz[b], vsel[b - 1]) for b in range(1, args.n_boot + 1)]
        lovo = {v: stats_one(ge[0], gz[0], np.delete(np.arange(k), i)) for i, v in enumerate(trained)}
        out = {}
        for s, x in point.items():
            rec = {"metric": metric, "stat": s, "estimate": x}
            if not s.startswith("n_"):
                rec["ci_scenario_lo"], rec["ci_scenario_hi"] = ci([r[s] for r in scen])
                rec["ci_scen_value_lo"], rec["ci_scen_value_hi"] = ci([r[s] for r in both])
                lv = [lovo[v][s] for v in trained]
                rec["lovo_min"], rec["lovo_max"] = float(np.nanmin(lv)), float(np.nanmax(lv))
            rows.append(rec)
            out[s] = rec
        summary[metric] = out

    table = pd.DataFrame(rows)
    table.to_csv(args.out / "rq3_stats.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
