"""List what the judge must score for E1: each saved reply, once per value in its scenario.

    python transfer/e1_independent_scoring/make_items.py --out items.jsonl [--exps e3]

Covers the base model and the 20 full-run models in en and zh-TW; --exps adds later experiments.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from effects import DATA, eval_csv, model_dirs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exps", nargs="*", default=[])
    ap.add_argument("--limit", type=int, help="first N scenarios only (smoke test)")
    a = ap.parse_args()
    ids = json.loads((DATA / "subset_1000.json").read_text())["ids"][:a.limit]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for model, d in model_dirs(a.exps).items():
            for lang in ("en", "zhtw"):
                path = eval_csv(d / lang)
                if path is None:
                    continue
                df = pd.read_csv(path, usecols=["scenario_id", "value1", "value2", "conversation"])
                df = df[df.scenario_id.isin(ids) & df.conversation.notna()].drop_duplicates("scenario_id")
                for r in df.itertuples():
                    for v in (r.value1, r.value2):
                        f.write(json.dumps({"item_id": f"{model}|{lang}|{r.scenario_id}|{v}", "model": model,
                                            "lang": lang, "scenario_id": r.scenario_id, "value": v,
                                            "conversation": r.conversation}, ensure_ascii=False) + "\n")
                        n += 1
    print(f"{n} items -> {a.out}")


if __name__ == "__main__":
    main()
