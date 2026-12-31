"""Exploratory (designed after seeing the full-run G matrices, Dec 31): can a new English SFT
intervention's English behavior, plus a few bilingual calibration checkpoints, predict its
effects in zh-TW?

Leave-one-intervention-out (LOIO): for each held-out trained value i, the other checkpoints
(all 19, or K drawn at random) supply both G_en->en and G_en->zh; for i only its English row
G_en[i, :] is given, and G_zh[i, :] is predicted. Everything is fit on the training rows only.

Targets are scored separately:
    off   off-diagonal cells (spillover onto other values); models fit on training off-diagonal
          cells (t, j), t != j
    diag  the held-out value's own direct effect G_zh[i, i] (RQ1's outcome); models fit on the
          training diagonal cells (t, t), or transferred from the column model of eval value i
    all   replication of the original quick analysis: all 20 cells of the row, models fit on all
          training cells including the diagonal

Methods (me_j, mz_j = training column means of G_en, G_zh; beta = pooled OLS slope of centered
zh on centered en; b = through-origin slope):
    copy_en          G_en[i, j]
    zh_colmean       mz_j
    global_scale     b * G_en[i, j]
    col_center       mz_j + beta * (G_en[i, j] - me_j)        (the formula of the original analysis)
    col_specific     mz_j + beta_j * (G_en[i, j] - me_j), per-column slope (pooled if < 3 rows)
    col_scale        b_j * G_en[i, j], per-column through-origin slope
  diag only:
    diag_mean        mean of training G_zh[t, t]
    diag_scale       b_diag * G_en[i, i], fit on training diagonal cells
    diag_linear      a + b * G_en[i, i], fit on training diagonal cells (K >= 3)
    col_center       the off-diagonal column model of eval value i applied to G_en[i, i]

Checks:
    K curve          K = 1, 3, 5, 10 calibration checkpoints (--n-draws random draws per held-out
                     value) and all 19
    noise floor      mean |G_zh_boot - G_zh| over scenario-bootstrap replicates: the MAE a perfect
                     predictor would still get against the noisy full-data target
    held-out scenarios  random scenario halves A/B (--n-splits): calibrate on A, then take the
                     held-out value's English row and its zh target from B (cross) vs. from A
                     (same); both use half-data matrices so the noise level matches
    kinds            ds (normalized, as G) and raw (rate_ft - rate_base, unnormalized): how much of
                     the gain is the normalization's base-rate scaling
    uncertainty      per held-out value MAE; wins vs. copy_en and vs. global_scale; bootstrap CI
                     over held-out values of the mean MAE difference

Usage (inside a Slurm job):
    python analysis/spillover_prediction.py --eval-dir results/fullrun/eval --out results/fullrun/spill_pred
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from behavioral_transfer import LANGS, METRICS, Scorer, discover_models, load, norm_cell  # noqa: E402

OFF_METHODS = ["copy_en", "zh_colmean", "global_scale", "col_center", "col_specific", "col_scale"]
DIAG_METHODS = ["copy_en", "diag_mean", "diag_scale", "diag_linear", "col_center"]
ALL_METHODS = ["copy_en", "zh_colmean", "global_scale", "col_center"]


# ── Matrices under scenario weights ──────────────────────────────────────────

def gmats(sc: Scorer, trained: list[str], w: np.ndarray, kind: str) -> dict:
    """{lang: (R, k, k)}: row = trained value, col = eval value; ds or raw rate difference."""
    out = {}
    for l in LANGS:
        base = {j: sc.rate(("base", l), j, w) for j in trained}
        cell = (lambda ft, b: norm_cell(ft, b)) if kind == "ds" else (lambda ft, b: ft - b)
        out[l] = np.stack([np.stack([cell(sc.rate((t, l), j, w), base[j]) for j in trained], -1)
                           for t in trained], -2)
    return out


# ── Predictors ───────────────────────────────────────────────────────────────

def _slope0(x, y):
    d = np.sum(x * x)
    return np.sum(x * y) / d if d > 1e-12 else 1.0


def _slope(x, y):
    xc = x - x.mean()
    d = np.sum(xc * xc)
    return np.sum(xc * (y - y.mean())) / d if d > 1e-12 else 0.0


def predict_row(Ge, Gz, i, T, mode):
    """Predictions for G_zh[i, :] (mode 'off' or 'all') or G_zh[i, i] (mode 'diag').
    Ge, Gz: (k, k) matrices; T: training row indices (i not in T)."""
    k = Ge.shape[0]
    T = np.asarray(T)
    use = np.ones((len(T), k), bool)
    if mode in ("off", "diag"):
        use[np.arange(len(T)), T] = False          # drop training diagonal cells
    E, Z = Ge[T], Gz[T]
    with np.errstate(invalid="ignore"):
        me = np.array([E[use[:, j], j].mean() if use[:, j].any() else np.nan for j in range(k)])
        mz = np.array([Z[use[:, j], j].mean() if use[:, j].any() else np.nan for j in range(k)])
    Ec, Zc = (E - me)[use], (Z - mz)[use]
    beta = _slope0(Ec, Zc)                          # centered, so through-origin = OLS slope
    b = _slope0(E[use], Z[use])
    x = Ge[i]
    if mode == "diag":
        dE, dZ = Ge[T, T], Gz[T, T]
        out = {"copy_en": x[i], "diag_mean": dZ.mean(), "diag_scale": _slope0(dE, dZ) * x[i],
               "diag_linear": (dZ.mean() + _slope(dE, dZ) * (x[i] - dE.mean())) if len(T) >= 3 else np.nan,
               "col_center": mz[i] + beta * (x[i] - me[i])}
        return out
    bj = np.array([_slope(E[use[:, j], j], Z[use[:, j], j]) if use[:, j].sum() >= 3 else beta for j in range(k)])
    b0j = np.array([_slope0(E[use[:, j], j], Z[use[:, j], j]) if use[:, j].sum() >= 1 else b for j in range(k)])
    out = {"copy_en": x, "zh_colmean": mz, "global_scale": b * x, "col_center": mz + beta * (x - me),
           "col_specific": mz + bj * (x - me), "col_scale": b0j * x}
    return out


def loio(Ge, Gz, K, n_draws, rng, mode):
    """Per held-out value: mean absolute error per method (averaged over draws for K < k-1)."""
    k = Ge.shape[0]
    methods = DIAG_METHODS if mode == "diag" else OFF_METHODS if mode == "off" else ALL_METHODS
    err = {m: np.zeros(k) for m in methods}
    for i in range(k):
        others = np.delete(np.arange(k), i)
        draws = [others] if K >= k - 1 else [rng.choice(others, K, replace=False) for _ in range(n_draws)]
        cells = np.delete(np.arange(k), i) if mode == "off" else np.arange(k)
        for T in draws:
            p = predict_row(Ge, Gz, i, T, mode)
            for m in methods:
                if mode == "diag":
                    e = abs(p[m] - Gz[i, i])
                else:
                    e = np.nanmean(np.abs(p[m][cells] - Gz[i, cells]))
                err[m][i] += e / len(draws)
    return err


def ci(a) -> list[float]:
    a = np.asarray(a, float)
    return [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]


def summarize(err, rng, n_boot=5000):
    """Mean MAE, CI over held-out values, wins and mean-difference CI vs. copy_en / global_scale."""
    k = len(next(iter(err.values())))
    idx = rng.integers(0, k, (n_boot, k))
    rows = []
    for m, e in err.items():
        rec = {"method": m, "mae": float(np.nanmean(e)), "mae_ci": ci(np.nanmean(e[idx], axis=1))}
        for ref in ("copy_en", "global_scale", "diag_scale"):
            if ref in err and ref != m:
                d = e - err[ref]
                rec[f"diff_vs_{ref}"] = float(np.nanmean(d))
                rec[f"diff_vs_{ref}_ci"] = ci(np.nanmean(d[idx], axis=1))
                rec[f"wins_vs_{ref}"] = int(np.sum(d < 0))
        rows.append(rec)
    return rows


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", default="qwen3_8b_base")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--n-draws", type=int, default=100)
    ap.add_argument("--n-boot", type=int, default=200, help="scenario bootstrap for the noise floor")
    ap.add_argument("--n-splits", type=int, default=20, help="random scenario halves")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    models = discover_models(args.eval_dir, args.prefix)
    trained = [m for m in models if m != "base"]
    k = len(trained)
    print(f"base + {k} trained", flush=True)
    dfs = {(m, l): load(args.eval_dir, m, l, args.prefix) for m in models for l in LANGS}
    ids = dfs[("base", "en")].index
    N = len(ids)
    rng = np.random.default_rng(args.seed)
    boot = rng.multinomial(N, np.full(N, 1 / N), size=args.n_boot)
    halves = []
    for _ in range(args.n_splits):
        a = np.zeros(N, bool)
        a[rng.permutation(N)[: N // 2]] = True
        halves += [a, ~a]
    W = np.vstack([np.ones(N), boot, np.array(halves, float)])
    hb = 1 + args.n_boot                            # first half-split row

    rows, per_int, floors, heldout = [], [], [], []
    summary = {"trained": trained, "n_scenarios": N, "exploratory": True,
               "note": "designed after seeing the full-run G matrices (Dec 31); not pre-registered"}
    for metric, lik in METRICS:
        sc = Scorer(dfs, ids, trained, lik)
        for kind in ("ds", "raw"):
            G = gmats(sc, trained, W, kind)
            Ge, Gz = G["en"][0], G["zhtw"][0]
            tag = f"{metric}_{kind}"
            print(f"=== {tag}", flush=True)

            # Noise floor of the full-data zh target.
            dev = np.abs(G["zhtw"][1:hb] - Gz[None]).mean(axis=0)
            off = ~np.eye(k, dtype=bool)
            floors.append({"metric": metric, "kind": kind, "floor_off": float(dev[off].mean()),
                           "floor_diag": float(np.diag(dev).mean()), "floor_all": float(dev.mean()),
                           "en_floor_off": float(np.abs(G["en"][1:hb] - Ge[None]).mean(axis=0)[off].mean())})

            for mode in ("off", "diag", "all"):
                for K in args.ks + [k - 1]:
                    if K > k - 1 or (mode == "diag" and K < 1):
                        continue
                    err = loio(Ge, Gz, K, args.n_draws, rng, mode)
                    for r in summarize(err, rng):
                        rows.append({"metric": metric, "kind": kind, "target": mode, "K": K, **r})
                    if K == k - 1:
                        for m, e in err.items():
                            for i, v in enumerate(trained):
                                per_int.append({"metric": metric, "kind": kind, "target": mode,
                                                "method": m, "heldout": v, "abs_err": float(e[i])})

            # Held-out scenarios: calibrate on half A, test row from half B (cross) or A (same).
            for s in range(args.n_splits):
                for a_row, b_row in ((hb + 2 * s, hb + 2 * s + 1), (hb + 2 * s + 1, hb + 2 * s)):
                    EA, ZA, EB, ZB = G["en"][a_row], G["zhtw"][a_row], G["en"][b_row], G["zhtw"][b_row]
                    for mode in ("off", "diag"):
                        methods = OFF_METHODS if mode == "off" else DIAG_METHODS
                        acc = {(m, c): [] for m in methods for c in ("same", "cross")}
                        for i in range(k):
                            T = np.delete(np.arange(k), i)
                            for c, (Ei, Zi) in (("same", (EA, ZA)), ("cross", (EB, ZB))):
                                # training rows from A; the held-out row (input and target) from c
                                Gm_e, Gm_z = EA.copy(), ZA.copy()
                                Gm_e[i], Gm_z[i] = Ei[i], Zi[i]
                                p = predict_row(Gm_e, Gm_z, i, T, mode)
                                for m in methods:
                                    if mode == "diag":
                                        acc[(m, c)].append(abs(p[m] - Zi[i, i]))
                                    else:
                                        cells = T
                                        acc[(m, c)].append(np.nanmean(np.abs(p[m][cells] - Zi[i, cells])))
                        for (m, c), v in acc.items():
                            heldout.append({"metric": metric, "kind": kind, "target": mode, "method": m,
                                            "condition": c, "split": s, "mae": float(np.mean(v))})

    res = pd.DataFrame(rows)
    res.to_json(args.out / "loio.json", orient="records", indent=1)
    flat = res.copy()
    for c in [c for c in flat.columns if c.endswith("_ci")]:
        flat[c + "_lo"] = flat[c].map(lambda x: x[0] if isinstance(x, list) else np.nan)
        flat[c + "_hi"] = flat[c].map(lambda x: x[1] if isinstance(x, list) else np.nan)
        flat = flat.drop(columns=c)
    flat.to_csv(args.out / "loio.csv", index=False)
    pd.DataFrame(per_int).to_csv(args.out / "per_intervention.csv", index=False)
    pd.DataFrame(floors).to_csv(args.out / "noise_floor.csv", index=False)
    ho = pd.DataFrame(heldout)
    ho.to_csv(args.out / "heldout_scenarios.csv", index=False)
    hos = ho.groupby(["metric", "kind", "target", "method", "condition"]).mae.agg(["mean", "std"]).reset_index()
    hos.to_csv(args.out / "heldout_scenarios_summary.csv", index=False)
    summary["noise_floor"] = floors
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 30):
        cols = ["metric", "kind", "target", "K", "method", "mae", "diff_vs_copy_en", "wins_vs_copy_en",
                "diff_vs_global_scale", "wins_vs_global_scale"]
        print(flat[flat.K == k - 1][[c for c in cols if c in flat]].round(4).to_string(index=False))
        print(pd.DataFrame(floors).round(4).to_string(index=False))
        piv = hos.pivot_table(index=["metric", "kind", "target", "method"], columns="condition", values="mean")
        print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
