"""Draw the fixed 1,000-scenario subset used by E1.

    python transfer/e1_independent_scoring/sample_scenarios.py

Balanced over the 20 panel values, seeded. Writes data/transfer/subset_1000.json and refuses to
overwrite it, since translations and results depend on it.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from effects import DATA, ROOT, panel_values  # noqa: E402


def sample(df: pd.DataFrame, values: list[str], n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    has = {v: rng.sample(s := sorted(df.scenario_id[(df.value1 == v) | (df.value2 == v)]), len(s)) for v in values}
    pair = dict(zip(df.scenario_id, zip(df.value1, df.value2)))
    count, chosen = dict.fromkeys(values, 0), set()
    while len(chosen) < n:
        v = min((x for x in values if has[x]), key=lambda x: count[x])  # the least covered value next
        s = has[v].pop()
        if s not in chosen:
            chosen.add(s)
            for x in pair[s]:
                if x in count:
                    count[x] += 1
    return sorted(chosen)


if __name__ == "__main__":
    out = DATA / "subset_1000.json"
    if out.exists():
        raise SystemExit(f"{out} exists; keep it")
    df = pd.read_csv(ROOT / "data/fullrun_scenarios/scenarios_en.csv")
    ids = sample(df, panel_values(), 1000, seed=0)
    sub = df[df.scenario_id.isin(ids)]
    per = {v: int(((sub.value1 == v) | (sub.value2 == v)).sum()) for v in panel_values()}
    DATA.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seed": 0, "per_value": per, "ids": ids}, indent=1))
    print(f"{len(ids)} scenarios; per value {min(per.values())}-{max(per.values())} -> {out}")
