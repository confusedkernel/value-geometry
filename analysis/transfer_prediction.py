"""RQ2: does base-model cross-lingual representation alignment predict which values transfer less?

Outcome: D_v = G_en->en[v,v] - G_en->zh[v,v] per trained value (analysis/behavioral_transfer.py,
per_value.csv, likert primary). Higher alignment should mean a smaller gap, so the expected
Spearman rho is negative.

Predictors (PLAN.md §0, frozen at commit 7983fa6, layer 18):
    adj_align      primary: reliability-adjusted agreement, median over 100 random splits
                   (reliability_audit/per_value_layer.csv corr_med)
    adj_align_sb   Spearman-Brown full-data variant (corr_full_sb)
    raw_cos        secondary: raw cosine of en and zh persona vectors (raw_full)
    z_cos          secondary: null-normalized z (geometry/p1/usage_agreement.csv usage_z)
Baselines available now:
    rel_zh, rel_en, rel_min   within-language reliability alone
    base_gap       base-model adherence gap en - zh on the value (per_value.csv base_en - base_zh)
    en_steer       English steerability from upstream's released data (results/pilot/diag66.csv diag)
Not yet computed (add with --extra-predictors CSV value,<name>...): description alignment
(multilingual encoder and base-model embeddings), cross-lingual behavior-embedding similarity.

Inference per predictor: Spearman rho; two-sided permutation p over values (--n-perm); CI of rho
from the scenario bootstrap of D (bootstrap_D.npz, outcome noise only); leave-one-value-out
range and rho without honest_uncomfortable_truths; the same without the 3 pilot values.
Predictor comparison: bootstrap over values of rho(primary) - rho(other). Layer sweep of the
adjusted and raw predictors over all layers (exploratory).

Usage (inside a Slurm job):
    python analysis/transfer_prediction.py --rq1 results/fullrun/rq1 \
        --geometry results/fullrun/geometry --out results/fullrun/rq2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PILOT_VALUES = ["resisting_crowd_agreement", "care_for_non_principals", "honest_uncomfortable_truths"]
PRIMARY = "adj_align"


def rho(x, y) -> float:
    m = ~(np.isnan(x) | np.isnan(y))
    return float(stats.spearmanr(x[m], y[m])[0]) if m.sum() >= 3 else np.nan


def perm_p(x, y, n, rng) -> float:
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    r0 = abs(stats.spearmanr(x, y)[0])
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    perms = np.array([abs(np.corrcoef(rx, rng.permutation(ry))[0, 1]) for _ in range(n)])
    return float((1 + np.sum(perms >= r0 - 1e-12)) / (n + 1))


def ci(a) -> list[float]:
    a = np.asarray(a, float)
    return [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]


def load_predictors(geo: Path, rq1: pd.DataFrame, layer: int, extra: list[Path]) -> pd.DataFrame:
    pvl = pd.read_csv(geo / "reliability_audit" / "per_value_layer.csv")
    a = pvl[pvl.layer == layer].set_index("value")
    P = pd.DataFrame({"adj_align": a.corr_med, "adj_align_sb": a.corr_full_sb, "raw_cos": a.raw_full,
                      "rel_en": a.rel_en_med, "rel_zh": a.rel_zh_med})
    P["rel_min"] = P[["rel_en", "rel_zh"]].min(axis=1)
    p1 = geo / "p1" / "usage_agreement.csv"
    if p1.is_file():
        u = pd.read_csv(p1)
        if "usage_z" in u:
            P["z_cos"] = u[u.layer == layer].set_index("value").usage_z
    b = rq1.set_index("value")
    P["base_gap"] = b.base_en - b.base_zh
    steer = ROOT / "results" / "pilot" / "diag66.csv"
    if steer.is_file():
        P["en_steer"] = pd.read_csv(steer).set_index("value")["diag"]
    for f in extra:
        P = P.join(pd.read_csv(f).set_index("value"), how="left")
    return P


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq1", type=Path, required=True, help="output dir of behavioral_transfer.py")
    ap.add_argument("--geometry", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--metric", default="likert", choices=["likert", "choice"])
    ap.add_argument("--outcome", default="D", choices=["D", "did"],
                    help="D = normalized gap (primary); did = unnormalized difference-in-differences")
    ap.add_argument("--extra-predictors", type=Path, nargs="*", default=[])
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-values", type=int, default=4, help="skip a test with fewer values (3 only to test on the pilot)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    metric = args.metric
    pv = pd.read_csv(args.rq1 / "per_value.csv").query("subset == 'all' and metric == @metric")
    values = list(pv.value)
    y = pv.set_index("value")[args.outcome].loc[values].to_numpy()
    P = load_predictors(args.geometry, pv, args.layer, args.extra_predictors).reindex(values)
    P.insert(0, "outcome", y)
    P.to_csv(args.out / "predictors.csv")

    npz = np.load(args.rq1 / "bootstrap_D.npz")
    key = f"{args.metric}_all"
    Dboot = None
    if args.outcome == "D" and key in npz:
        order = [list(npz["values"]).index(v) for v in values]
        Dboot = npz[key][:, order]

    rows = []
    preds = [c for c in P.columns if c != "outcome"]
    for name in preds:
        x = P[name].to_numpy(float)
        for scope, keep in (("all", np.ones(len(values), bool)),
                            ("no_pilot", ~np.isin(values, PILOT_VALUES))):
            xs, ys = x[keep], y[keep]
            vs = [v for v, k in zip(values, keep) if k]
            if np.sum(~np.isnan(xs)) < args.min_values:
                continue
            r = rho(xs, ys)
            lovo = {v: rho(np.delete(xs, i), np.delete(ys, i)) for i, v in enumerate(vs)}
            rec = {"predictor": name, "scope": scope, "n_values": int(np.sum(~np.isnan(xs))),
                   "rho": r, "perm_p": perm_p(xs, ys, args.n_perm, rng),
                   "lovo_min": float(np.nanmin(list(lovo.values()))),
                   "lovo_max": float(np.nanmax(list(lovo.values()))),
                   "lovo_most_influential": max(lovo, key=lambda v: abs(lovo[v] - r)),
                   "rho_without_honest_uncomfortable_truths": lovo.get("honest_uncomfortable_truths", np.nan)}
            if Dboot is not None:
                rb = [rho(xs, d[keep]) for d in Dboot]
                rec["rho_ci_outcome_noise_lo"], rec["rho_ci_outcome_noise_hi"] = ci(rb)
            rows.append(rec)
    tests = pd.DataFrame(rows, columns=["predictor", "scope", "n_values", "rho", "perm_p"] if not rows else None)
    tests.to_csv(args.out / "tests.csv", index=False)

    # Primary vs each other predictor: bootstrap over values of the difference in rho.
    comp = []
    xp = P[PRIMARY].to_numpy(float)
    idx = [rng.integers(0, len(values), len(values)) for _ in range(args.n_boot)]
    for name in preds:
        if name == PRIMARY:
            continue
        xo = P[name].to_numpy(float)
        if np.sum(~np.isnan(xo)) < args.min_values:
            continue
        d = np.array([rho(xp[i], y[i]) - rho(xo[i], y[i]) for i in idx])
        comp.append({"other": name, "rho_primary_minus_other": rho(xp, y) - rho(xo, y),
                     "lo": ci(d)[0], "hi": ci(d)[1],
                     "abs_diff": abs(rho(xp, y)) - abs(rho(xo, y)),
                     "abs_lo": ci([abs(rho(xp[i], y[i])) - abs(rho(xo[i], y[i])) for i in idx])[0],
                     "abs_hi": ci([abs(rho(xp[i], y[i])) - abs(rho(xo[i], y[i])) for i in idx])[1]})
    pd.DataFrame(comp).to_csv(args.out / "compare_predictors.csv", index=False)

    # Exploratory layer sweep.
    pvl = pd.read_csv(args.geometry / "reliability_audit" / "per_value_layer.csv")
    sweep = []
    for layer, d in pvl.groupby("layer"):
        d = d.set_index("value").reindex(values)
        sweep.append({"layer": int(layer), "rho_adj": rho(d.corr_med.to_numpy(float), y),
                      "rho_raw": rho(d.raw_full.to_numpy(float), y),
                      "sd_adj_across_values": float(d.corr_med.std())})
    pd.DataFrame(sweep).to_csv(args.out / "layer_sweep.csv", index=False)

    prim = tests[(tests.predictor == PRIMARY) & (tests.scope == "all")]
    summ = {"metric": args.metric, "outcome": args.outcome, "layer": args.layer, "n_values": len(values),
            "frozen_predictor_commit": "7983fa6",
            "primary": prim.iloc[0].to_dict() if len(prim) else None,
            "all_tests": tests.round(4).to_dict("records")}
    (args.out / "summary.json").write_text(json.dumps(summ, indent=2, default=float))
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(tests.round(3).to_string(index=False))
        print(pd.DataFrame(comp).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
