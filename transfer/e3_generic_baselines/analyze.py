"""E3: how much of each effect does ordinary assistant training already produce?

    python transfer/e3_generic_baselines/analyze.py

Compares the 20 value-trained models with base and with the generic models (no_robots, wildchat):
    generic_share    generic effect / value-trained effect, averaged over the trained values
    beyond_generic   en -> zh-TW transfer of value-trained minus generic
Subtracting a generic model shifts a whole column, so it cannot change `specific_off_*`, which
already removes column means. What E3 settles is how to name the shared part of the effects.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import effects as ef  # noqa: E402

OUT = ef.TRANSFER / "e3"


def analyze(p: ef.Panel, generic: list[str], values: list[str], n_boot: int = 1000) -> dict:
    w = p.weights(n_boot)
    rows = {v: v for v in values if p.has(v, "en", "zhtw")}
    langs = ("en", "zhtw")
    res = {"generic_models": generic,
           "vs_base": ef.transfer_stats(*(p.matrix(rows, ["base"], l, values, w) for l in langs), rows, values)}
    for name, refs in [(g, [g]) for g in generic] + ([("mean_generic", generic)] if len(generic) > 1 else []):
        r = {"beyond_generic": ef.transfer_stats(*(p.matrix(rows, refs, l, values, w) for l in langs), rows, values)}
        for l in langs:
            own = np.mean([p.effect(v, ["base"], l, v, w) for v in rows], 0)
            gen = np.mean([np.mean([p.effect(g, ["base"], l, v, w) for g in refs], 0) for v in rows], 0)
            r[f"generic_share_{l}"] = ef.est(gen / own)
            r[f"generic_effect_by_value_{l}"] = {v: float(np.mean([p.effect(g, ["base"], l, v, w[:1])[0] for g in refs]))
                                                 for v in values}
        res[name] = r
    return res


if __name__ == "__main__":
    dirs = ef.model_dirs(["e3"])
    generic = [m for m in dirs if m.startswith("e3_")]
    p = ef.Panel.load(dirs, ["en", "zhtw"])
    generic = [g for g in generic if p.has(g, "en", "zhtw")]
    if not generic:
        raise SystemExit("no finished E3 run under results/transfer/e3/eval")
    res = analyze(p, generic, ef.panel_values())
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    ef.show("value-trained vs. base", res["vs_base"])
    for k in res:
        if isinstance(res[k], dict) and "beyond_generic" in res[k]:
            ef.show(f"value-trained vs. {k}", res[k]["beyond_generic"])
            ef.show("share already produced by generic training", {l: res[k][f"generic_share_{l}"] for l in ("en", "zhtw")})
