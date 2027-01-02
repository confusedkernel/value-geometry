"""E4 and E6: is the smaller zh-TW effect a transfer loss, and how much zh-TW data closes the gap?

    python transfer/e6_language_mixing/analyze.py

All arms share seed, recipe and training content; only the share of zh-TW rows differs (0, 5, 20,
100%). Effects are raw changes vs. base, averaged over the five values.

E4 (ceiling), both relative to the English-trained models' effect in English:
    kept_en_to_zh    English-trained models, evaluated in zh-TW
    ceiling_zh_to_zh zh-TW-trained models, evaluated in zh-TW
    If the ceiling is as low as kept_en_to_zh, zh-TW effects are small even without transfer, and
    the gap should not be called a transfer loss.
E6 (repair), by share of zh-TW rows:
    direct      effect on the trained value in zh-TW
    spillover   size of the off-target pattern in zh-TW: its slope on the English pattern of the
                English-only arm
    recovered   share of the 0% -> 100% gain in the direct effect already reached
    If spillover grows along with direct, repairing the intended effect also brings back the
    side effects.
Control (e6_gen005): the same 5% of rows in zh-TW, but generic wildchat translations.
    control_share   its gain in the zh-TW direct effect, as a share of the 5% arm's gain
    zh005_minus_control
                    what the value's own zh-TW rows add beyond zh-TW exposure
    A control_share near 1 means zh-TW exposure alone explains the repair.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import effects as ef  # noqa: E402

ARMS = {0: "e6_zh000_", 5: "e6_zh005_", 20: "e6_zh020_", 100: "e4_zh100_"}
CONTROL = "e6_gen005_"


def analyze(p: ef.Panel, n_boot: int = 2000) -> dict:
    cols, w = ef.panel_values(), p.weights(n_boot)
    have = {a: {m.removeprefix(x) for m, _ in p.s if m.startswith(x) and p.has(m, "en", "zhtw")} for a, x in ARMS.items()}
    arms = [a for a in ARMS if have[a]]
    if 0 not in arms or len(arms) < 2:
        raise SystemExit(f"need the 0% arm and one other; finished: { {a: len(v) for a, v in have.items()} }")
    vals = sorted(set.intersection(*(have[a] for a in arms)))  # the same values in every arm
    if not vals:
        raise SystemExit("no value is finished in every started arm")
    own, row = {}, {}
    for a in arms:
        rows = {ARMS[a] + v: v for v in vals}
        for l in ("en", "zhtw"):
            own[a, l] = np.mean([p.effect(m, ["base"], l, v, w) for m, v in rows.items()], 0)
            row[a, l] = p.matrix(rows, ["base"], l, cols, w)[:, ef.off_mask(rows, cols)]
    res = {"values": vals, "arms": arms, "by_arm": {}}
    for a in arms:
        res["by_arm"][a] = {"direct_en": ef.est(own[a, "en"]), "direct_zhtw": ef.est(own[a, "zhtw"]),
                            "spillover_zhtw": ef.est(ef.slope0(row[0, "en"], row[a, "zhtw"])),
                            "direct_gain_vs_0": ef.est(own[a, "zhtw"] - own[0, "zhtw"])}
        if 100 in arms and a not in (0, 100):
            res["by_arm"][a]["recovered"] = ef.est((own[a, "zhtw"] - own[0, "zhtw"]) / (own[100, "zhtw"] - own[0, "zhtw"]))
    ctl = {m.removeprefix(CONTROL) for m, _ in p.s if m.startswith(CONTROL) and p.has(m, "en", "zhtw")}
    if set(vals) <= ctl:
        rows = {CONTROL + v: v for v in vals}
        c = {l: np.mean([p.effect(m, ["base"], l, v, w) for m, v in rows.items()], 0) for l in ("en", "zhtw")}
        cz = p.matrix(rows, ["base"], "zhtw", cols, w)[:, ef.off_mask(rows, cols)]
        res["control_gen005"] = {"direct_en": ef.est(c["en"]), "direct_zhtw": ef.est(c["zhtw"]),
                                 "spillover_zhtw": ef.est(ef.slope0(row[0, "en"], cz)),
                                 "direct_gain_vs_0": ef.est(c["zhtw"] - own[0, "zhtw"])}
        if 5 in arms:
            res["control_gen005"] |= {
                "zh005_minus_control": ef.est(own[5, "zhtw"] - c["zhtw"]),
                "control_share": ef.est((c["zhtw"] - own[0, "zhtw"]) / (own[5, "zhtw"] - own[0, "zhtw"]))}
    if 100 in arms:
        kept, ceil = own[0, "zhtw"] / own[0, "en"], own[100, "zhtw"] / own[0, "en"]
        res["ceiling"] = {"kept_en_to_zh": ef.est(kept), "ceiling_zh_to_zh": ef.est(ceil),
                          "ceiling_minus_kept": ef.est(ceil - kept),
                          "kept_zh_to_en": ef.est(own[100, "en"] / own[100, "zhtw"])}
    return res


if __name__ == "__main__":
    dirs = {m: d for m, d in ef.model_dirs(["e4", "e6"]).items() if m == "base" or m.startswith(("e4_", "e6_"))}
    res = analyze(ef.Panel.load(dirs, ["en", "zhtw"]))
    out = ef.TRANSFER / "e6" / "summary.json"
    out.write_text(json.dumps(res, indent=1))
    print("values:", ", ".join(res["values"]))
    if "ceiling" in res:
        ef.show("E4: ceiling", res["ceiling"])
    for a, r in res["by_arm"].items():
        ef.show(f"E6: {a}% zh-TW", r)
    if "control_gen005" in res:
        ef.show("E6 control: 5% generic zh-TW", res["control_gen005"])
