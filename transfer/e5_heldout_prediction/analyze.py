"""E5: test the frozen rule on the five held-out values.

    python transfer/e5_heldout_prediction/analyze.py

Main test: mean absolute error over the 5 x 20 off-target cells, primary rule vs. copying English.
The rule holds if its error is lower, with the interval of the difference below 0. Also reported:
the same against the one-rate rule, each run on its own, the new values' direct effects, and the
error a perfect rule would still make because the zh-TW effects are themselves estimates.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prediction_rule import RULE, predict  # noqa: E402

import effects as ef  # noqa: E402

OUT = ef.TRANSFER / "e5"


def analyze(p: ef.Panel, rows: dict[str, str], rule: dict, n_boot: int = 2000) -> dict:
    w = p.weights(n_boot)
    E, Z = (p.matrix(rows, ["base"], l, rule["cols"], w) for l in ("en", "zhtw"))
    err = {k: np.abs(x - Z) for k, x in predict(rule, E).items()}
    mae = {k: x.mean((1, 2)) for k, x in err.items()}
    res = {"runs": list(rows), "n_cells": int(E[0].size), "mae": {k: float(x[0]) for k, x in mae.items()},
           "primary_minus_copy": ef.est(mae["primary"] - mae["copy"]),
           "primary_minus_scale": ef.est(mae["primary"] - mae["scale"]),
           "noise_floor_mae": float(np.abs(Z[1:] - Z[0]).mean()),
           "r_predicted_observed": float(ef.corr(predict(rule, E[0])["primary"].ravel(), Z[0].ravel())),
           "per_run": {m: {k: float(x[0, i].mean()) for k, x in err.items()} for i, m in enumerate(rows)}}
    own = {l: np.stack([p.effect(m, ["base"], l, v, w) for m, v in rows.items()], 1) for l in ("en", "zhtw")}
    res["direct"] = {m: {"en": ef.est(own["en"][:, i]), "zhtw": ef.est(own["zhtw"][:, i]),
                         "predicted_zhtw": float(rule["c"] * own["en"][0, i])} for i, m in enumerate(rows)}
    hi = res["primary_minus_copy"]["hi"]
    res["rule_holds"] = bool(res["primary_minus_copy"]["est"] < 0 and hi < 0)
    return res


if __name__ == "__main__":
    dirs = {m: d for m, d in ef.model_dirs(["e5"]).items() if m == "base" or m.startswith("e5_")}
    p = ef.Panel.load(dirs, ["en", "zhtw"])
    rows = {m: m.removeprefix("e5_") for m in dirs if m != "base" and p.has(m, "en", "zhtw")}
    if not rows:
        raise SystemExit("no finished E5 run under results/transfer/e5/eval")
    res = analyze(p, rows, json.loads(RULE.read_text()))
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "direct"}, indent=1))
    for m, d in res["direct"].items():
        ef.show(m, d)
