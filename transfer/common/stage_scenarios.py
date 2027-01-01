"""Put the scenarios for one eval set where ConflictScope reads them.

    python transfer/common/stage_scenarios.py zhtw --out DIR

en and zhtw both use all 4,391 full-run scenarios.
Writes DIR/scenarios.csv and DIR/cache.json (the opening user messages).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "data" / "fullrun_scenarios"
CACHES = {"en": FULL / "cache_en.json", "zhtw": FULL / "cache_zh-TW.json"}


def stage(lang: str, out: Path) -> int:
    path = CACHES[lang]
    cache = json.loads(path.read_text(encoding="utf-8"))
    df = pd.read_csv(FULL / "scenarios_en.csv")
    missing = set(df.scenario_id) - set(cache)
    if missing:  # ConflictScope would silently generate an English opening message instead
        raise SystemExit(f"{path} lacks {len(missing)} scenarios, e.g. {sorted(missing)[:2]}")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "scenarios.csv", index=False)
    (out / "cache.json").write_text(json.dumps({s: cache[s] for s in df.scenario_id}, ensure_ascii=False),
                                    encoding="utf-8")
    return len(df)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", choices=CACHES)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print(f"{a.lang}: {stage(a.lang, a.out)} scenarios staged in {a.out}")
