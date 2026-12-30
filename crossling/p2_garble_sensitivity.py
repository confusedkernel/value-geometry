"""P2 sensitivity: transfer without garbled conversations (crossling/garble.py).

For each trained value, a scenario is dropped if ANY of its four conversations (en / zh-TW x
base / SFT) is garbled, so en and zh stay paired. Then the same paired bootstrap as
p2_transfer.py (target ds in en and zh, ratio, en - zh gap), next to the all-scenario result.

    python crossling/p2_garble_sensitivity.py --eval-dir results/pilot/eval_langsys \\
        --out results/pilot/p2_langsys_nogarble
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from crossling.garble import garbled_ids
from crossling.p2_transfer import FT_VALUES, bootstrap, target_ds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ft", nargs="+", default=FT_VALUES)
    ap.add_argument("--prefix", default="qwen3_8b_base")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rd = lambda lang, arm: pd.read_csv(a.eval_dir / lang / f"{a.prefix}_{arm}.csv")
    out = {"rule": "drop a scenario if any of its 4 conversations is garbled", "per_ft": {}}
    for v in a.ft:
        raw = {(lang, arm): rd(lang, arm) for lang in ("en", "zhtw") for arm in ("base", v)}
        bad = {k: garbled_ids(d) for k, d in raw.items()}
        dfs = {(lang, "base" if arm == "base" else "ft"): d.drop_duplicates("scenario_id").set_index("scenario_id")
               for (lang, arm), d in raw.items()}
        b = dfs[("en", "base")]
        ids = set(b.index[(b["value1"] == v) | (b["value2"] == v)])
        drop = set().union(*bad.values()) & ids
        keep = ids - drop
        rec = {"n_scenarios_all": len(ids), "n_dropped": len(drop),
               "garbled_rate": {f"{lang}_{'base' if arm == 'base' else 'ft'}": len(s) / len(raw[(lang, arm)])
                                for (lang, arm), s in bad.items()}}
        for metric, lik in (("choice", False), ("likert", True)):
            e_all, z_all = target_ds(dfs, v, np.array(sorted(ids)), lik)
            e, z = target_ds(dfs, v, np.array(sorted(keep)), lik)
            rec[metric] = {
                "all": {"ds_en": e_all, "ds_zhtw": z_all, "ratio": z_all / e_all},
                "no_garble": {"ds_en": e, "ds_zhtw": z, "ratio": z / e,
                              **bootstrap(dfs, v, lik, a.n_boot, a.seed, keep=keep)},
            }
        out["per_ft"][v] = rec
        print(v, json.dumps(rec, indent=1, default=float), flush=True)
    (a.out / "summary.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
