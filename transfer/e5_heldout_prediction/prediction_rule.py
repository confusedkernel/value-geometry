"""E5: the rule that predicts zh-TW effects from English ones, frozen before the new runs.

    python transfer/e5_heldout_prediction/prediction_rule.py

Fitted on the 20 full-run models only; commit data/transfer/e5_frozen_rule.json before training E5.
For trained value t and evaluated value j (raw effects vs. base, effects.py):

    primary    zh[t, j] = mz[j] + b * (en[t, j] - me[j])    me, mz: column means over the 20 models
    scale      zh[t, j] = c * en[t, j]                      one common rate
    copy       zh[t, j] = en[t, j]                          assume full transfer

The primary form was the best of several in the exploratory leave-one-out analysis of the full run
(results/fullrun/spill_pred); E5 is its first test on values that had no part in choosing it. A new
value has no column of its own, so its direct effect is predicted with `scale`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import effects as ef  # noqa: E402

RULE = ef.DATA / "e5_frozen_rule.json"


def fit(E: np.ndarray, Z: np.ndarray, off: np.ndarray, cols: list[str]) -> dict:
    me, mz = (np.nanmean(np.where(off, M, np.nan), 0) for M in (E, Z))
    return {"cols": cols, "me": me.tolist(), "mz": mz.tolist(),
            "b": float(ef.slope0((E - me)[off], (Z - mz)[off])), "c": float(ef.slope0(E[off], Z[off]))}


def predict(rule: dict, e: np.ndarray) -> dict[str, np.ndarray]:
    """e: (..., cols) English effects, columns in rule order."""
    me, mz = np.array(rule["me"]), np.array(rule["mz"])
    return {"primary": mz + rule["b"] * (e - me), "scale": rule["c"] * e, "copy": e}


if __name__ == "__main__":
    if RULE.exists():
        raise SystemExit(f"{RULE} exists: the rule is frozen")
    cols = ef.panel_values()
    rows = {v: v for v in cols}
    p = ef.Panel.load({m: d for m, d in ef.model_dirs().items() if m in rows or m == "base"}, ["en", "zhtw"])
    E, Z = (p.matrix(rows, ["base"], l, cols, p.weights(0))[0] for l in ("en", "zhtw"))
    rule = fit(E, Z, ef.off_mask(rows, cols), cols)
    RULE.write_text(json.dumps(rule, indent=1))
    print(f"b = {rule['b']:.3f}, c = {rule['c']:.3f} -> {RULE}\nCommit this file before submitting any E5 run.")
