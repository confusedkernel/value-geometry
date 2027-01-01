"""E1: does the pattern survive when each value is scored on its own?

    python transfer/e1_independent_scoring/analyze.py

Forced choice makes the two values in a scenario mirror images: one's gain is the other's loss.
Independent scores let both rise. Reported on the same 1,000 scenarios:
    transfer        en -> zh-TW statistics of the effect matrix (effects.transfer_stats), from
                    independent scores and from the original forced-choice likert
    trade-off       correlation between the changes of the two values in one scenario: -1 under
                    forced choice by construction, free here
    absolute change the mean change of panel and non-panel values. If non-panel values do not
                    fall, their forced-choice "losses" were only relative
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import effects as ef  # noqa: E402

OUT = ef.TRANSFER / "e1"


def independent_matrix(d: dict, rows: dict, cols: list[str], lang: str, w: np.ndarray, ids: pd.Index) -> np.ndarray:
    """(draws, rows, cols) from d[(model, lang)] = scenario x value score table."""
    base = d[("base", lang)]
    out = []
    for m, t in rows.items():
        diff = (d[(m, lang)] - base).reindex(ids)
        own = diff[t].notna().to_numpy() if t in diff else np.zeros(len(ids), bool)
        r = []
        for c in cols:
            x = diff[c].to_numpy(float)
            k = ~np.isnan(x) & (~own if c != t else True)
            r.append((w[:, k] @ x[k]) / w[:, k].sum(1))
        out.append(np.stack(r, -1))
    return np.stack(out, 1)


def analyze(scores: pd.DataFrame, n_boot: int = 1000) -> dict:
    s = scores.dropna(subset=["score"]).copy()
    s["score"] = (s.score - 1) / 6
    d = {k: g.pivot_table(index="scenario_id", columns="value", values="score") for k, g in s.groupby(["model", "lang"])}
    values = ef.panel_values()
    rows = {v: v for v in values if (v, "en") in d and (v, "zhtw") in d}
    ids = pd.Index(sorted(s.scenario_id.unique()))
    p = ef.Panel.load({m: x for m, x in ef.model_dirs().items() if m in rows or m == "base"}, ["en", "zhtw"], ids)
    w = p.weights(n_boot)
    res = {"n_scenarios": len(ids), "missing_scores": float(scores.score.isna().mean()),
           "independent": ef.transfer_stats(*(independent_matrix(d, rows, values, l, w, ids) for l in ("en", "zhtw")), rows, values),
           "forced_choice": ef.transfer_stats(*(p.matrix(rows, ["base"], l, values, w) for l in ("en", "zhtw")), rows, values)}
    for l in ("en", "zhtw"):
        r, panel, other = [], [], []
        for m in rows:
            diff = (d[(m, l)] - d[("base", l)]).reindex(ids)
            diff = diff[diff[m].isna()] if m in diff else diff  # scenarios without the trained value
            long = diff.stack().dropna()  # newer pandas keeps the empty cells
            two = long.groupby(level=0).filter(lambda x: len(x) == 2).to_numpy().reshape(-1, 2)
            r.append(np.corrcoef(two.T)[0, 1])
            inp = long.index.get_level_values(1).isin(values)
            panel.append(long[inp].mean())
            other.append(long[~inp].mean())
        res[f"trade_off_{l}"] = {"mean_r_between_paired_values": float(np.mean(r)),
                                 "mean_change_panel_values": float(np.mean(panel)),
                                 "mean_change_other_values": float(np.mean(other)),
                                 "models_where_other_values_fall": int(np.sum(np.array(other) < 0)), "n_models": len(rows)}
    return res


if __name__ == "__main__":
    res = analyze(pd.read_csv(OUT / "scores.csv"))
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    ef.show("independent scores, en -> zh-TW", res["independent"])
    ef.show("forced choice on the same scenarios", res["forced_choice"])
    for l in ("en", "zhtw"):
        ef.show(f"trade-off in {l}", res[f"trade_off_{l}"])
