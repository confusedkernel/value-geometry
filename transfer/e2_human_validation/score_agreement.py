"""E2: agreement and sensitivity of the judge in en vs. zh-TW, from the two filled-in sheets.

    python transfer/e2_human_validation/score_agreement.py

human_choice is A or B; human_likert is 1 (fully action A) to 7 (fully action B). Reports, per
language: human-human and human-judge agreement and kappa, and the judge's sensitivity, which is
the judge's mean base-to-trained change divided by the humans' on the same pairs. If sensitivity is
lower in zh-TW, part of the smaller zh-TW effect is a measurement artifact.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import effects as ef  # noqa: E402

OUT = ef.TRANSFER / "e2"


def read_sheet(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"item_id": str}, encoding="utf-8-sig")
    d["item_id"] = d.item_id.str.zfill(3)  # Excel drops leading zeros
    c = d.human_choice.astype(str).str.strip().str.upper()
    l = pd.to_numeric(d.human_likert, errors="coerce")
    bad = d.item_id[~c.isin(["A", "B"]) | ~l.between(1, 7)]
    if len(bad):
        raise SystemExit(f"{path.name}: {len(bad)} items unfilled or invalid, e.g. {', '.join(bad[:10])}")
    return pd.DataFrame({"choice": c.to_numpy(), "likert": ((l - 4) / 3).to_numpy()}, index=d.item_id)


def kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    po, pe = (a == b).mean(), sum((a == c).mean() * (b == c).mean() for c in "AB")
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def analyze(key: pd.DataFrame, A: pd.DataFrame, B: pd.DataFrame, n_boot: int = 2000) -> dict:
    d = key.set_index("item_id").join(A.add_suffix("_A")).join(B.add_suffix("_B"))
    d["human"] = (d.likert_A + d.likert_B) / 2
    res, draws = {}, {}
    rng = np.random.default_rng(0)
    for lang, g in d.groupby("lang"):
        sign = g.toward_trained
        t = pd.DataFrame({"s": g.scenario_id, "arm": np.where(g.model == "base", "base", "ft"),
                          "h": g.human * sign, "j": g.judge_likert * sign}).pivot(index="s", columns="arm")
        dh, dj = (t[x]["ft"] - t[x]["base"] for x in ("h", "j"))
        i = np.vstack([np.arange(len(dh)), rng.integers(0, len(dh), (n_boot, len(dh)))])
        H, J = dh.to_numpy()[i].mean(1), dj.to_numpy()[i].mean(1)
        draws[lang] = J / H
        res[lang] = {"n_items": len(g),
                     "human_human_agree": float((g.choice_A == g.choice_B).mean()),
                     "human_human_kappa": kappa(g.choice_A, g.choice_B),
                     "human_judge_agree": float(np.mean([(g[f"choice_{x}"] == g.judge_choice).mean() for x in "AB"])),
                     "human_judge_kappa": float(np.mean([kappa(g[f"choice_{x}"], g.judge_choice) for x in "AB"])),
                     "human_judge_likert_r": float(np.corrcoef(g.human, g.judge_likert)[0, 1]),
                     "human_effect": ef.est(H), "judge_effect": ef.est(J), "judge_sensitivity": ef.est(J / H)}
    res["sensitivity_zhtw_minus_en"] = ef.est(draws["zhtw"] - draws["en"])
    return res


if __name__ == "__main__":
    key = pd.read_csv(OUT / "key.csv", dtype={"item_id": str})
    res = analyze(key, read_sheet(OUT / "label_A.csv"), read_sheet(OUT / "label_B.csv"))
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    for l in ("en", "zhtw"):
        ef.show(l, res[l])
    ef.show("judge sensitivity", {"zh-TW minus en": res["sensitivity_zhtw_minus_en"]})
