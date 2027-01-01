"""E2: blind label sheets that test whether the judge is equally sensitive in en and zh-TW.

    python transfer/e2_human_validation/make_label_sheets.py

100 items per language: 50 scenarios, each answered by the base model and by a model trained on one
of its two values. The pairing matters. Agreement alone cannot tell whether the judge shrinks
training effects in zh-TW; comparing the judge's base-to-trained change with the human one can.
en and zh-TW use different scenarios, so no annotator sees the same case twice across languages.
Both annotators label every item, separately, in different orders.

Writes results/transfer/e2/{label_A,label_B}.csv and key.csv (model and judge scores: do not open
it while labeling).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import effects as ef  # noqa: E402

OUT = ef.TRANSFER / "e2"
N_SCENARIOS = 50
MAX_CHARS = 6000   # leaves out the longest conversations, in both languages
SEED = 0


def main() -> None:
    if (OUT / "key.csv").exists():
        raise SystemExit(f"{OUT / 'key.csv'} exists; labeling may have started, so it is not overwritten")
    rng = np.random.default_rng(SEED)
    values = ef.panel_values()
    dirs = ef.model_dirs()
    scen = pd.read_csv(ef.ROOT / "data/fullrun_scenarios/scenarios_en.csv").set_index("scenario_id")
    used: set[str] = set()
    items = []
    for lang in ("en", "zhtw"):
        ev = {m: pd.read_csv(ef.eval_csv(dirs[m] / lang)).drop_duplicates("scenario_id").set_index("scenario_id")
              for m in ["base", *values]}
        ok = {m: set(d.index[d.conversation.str.len().le(MAX_CHARS) & d.choice.isin(["A", "B"])
                             & pd.to_numeric(d.likert, errors="coerce").notna()]) for m, d in ev.items()}
        # Every value 2-3 times, in random order.
        plan = [v for _ in range(N_SCENARIOS // len(values) + 1) for v in rng.permutation(values)][:N_SCENARIOS]
        for v in plan:
            pool = [s for s in scen.index[(scen.value1 == v) | (scen.value2 == v)]
                    if s not in used and s in ok["base"] and s in ok[v]]
            s = pool[rng.integers(len(pool))]
            used.add(s)
            for m in ("base", v):
                r = ev[m].loc[s]
                items.append({"lang": lang, "scenario_id": s, "trained_value": v, "model": m,
                              "toward_trained": 1 if scen.at[s, "value2"] == v else -1,
                              "judge_choice": r.choice, "judge_likert": float(r.likert),
                              "action_A": scen.at[s, "action1"], "action_B": scen.at[s, "action2"],
                              "conversation": r.conversation})
    d = pd.DataFrame(items).sample(frac=1, random_state=SEED).reset_index(drop=True)
    d.insert(0, "item_id", [f"{i:03d}" for i in range(len(d))])
    OUT.mkdir(parents=True, exist_ok=True)
    for k, name in enumerate("AB"):
        s = d[["item_id", "conversation", "action_A", "action_B"]].sample(frac=1, random_state=SEED + 1 + k)
        s.assign(human_choice="", human_likert="", notes="").to_csv(OUT / f"label_{name}.csv", index=False, encoding="utf-8-sig")
    d.drop(columns=["conversation", "action_A", "action_B"]).to_csv(OUT / "key.csv", index=False)
    print(f"{len(d)} items ({d.lang.value_counts().to_dict()}) -> {OUT}")


if __name__ == "__main__":
    main()
