"""E7: do the transfer results hold for Olmo-3-7B?

    python transfer/e7_generality/analyze.py

Each block repeats the same statistics (effects.transfer_stats) on the same eight values, so
compare blocks with each other, not with the 20-value numbers of the full run:
    qwen_zhtw         Qwen3-8B, en -> zh-TW
    olmo_zhtw         Olmo-3-7B, en -> zh-TW
    olmo_vs_qwen_en   whether the two models share one English effect pattern
More evaluation languages will be added once E7 is confirmed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import effects as ef  # noqa: E402


def analyze(p: ef.Panel, values: list[str], n_boot: int = 1000) -> dict:
    cols, w = ef.panel_values(), p.weights(n_boot)

    def block(rows, ref):
        return ef.transfer_stats(*(p.matrix(rows, [ref], l, cols, w, both=o)
                                   for l, o in (("en", "zhtw"), ("zhtw", "en"))), rows, cols)

    res = {"qwen_zhtw": block({v: v for v in values}, "base")}
    olmo = {f"e7_olmo_{v}": v for v in values if p.has(f"e7_olmo_{v}", "en", "zhtw")}
    if len(olmo) >= 3 and p.has("e7_olmo_base", "en", "zhtw"):
        res["olmo_zhtw"] = block(olmo, "e7_olmo_base")
        q = {v: v for v in olmo.values()}
        res["olmo_vs_qwen_en"] = ef.transfer_stats(p.matrix(q, ["base"], "en", cols, w),
                                                   p.matrix(olmo, ["e7_olmo_base"], "en", cols, w), q, cols)
    return res


if __name__ == "__main__":
    from registry import load_runs

    values = [r.value for r in load_runs().values() if r.group == "e7_olmo"]
    dirs = {m: d for m, d in ef.model_dirs(["e7"]).items() if m in ("base", *values) or m.startswith("e7_")}
    res = analyze(ef.Panel.load(dirs, ["en", "zhtw"]), values)
    out = ef.TRANSFER / "e7" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        ef.show(k, v)
