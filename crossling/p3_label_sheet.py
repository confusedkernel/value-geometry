"""P3: is zh-TW judging usable? Build the hand-labeling sheets, then score human vs. judge.

make:  30 scenario ids (10 per trained value, fixed seed). For each id the SAME model's
       conversation is taken in en and in zh-TW (the model rotates over base and the
       trained checkpoints), so the two 30-item sets differ only in language.
       Writes label_{en,zhtw}.csv for labelers (judge output hidden: fill in human_choice
       A/B and human_likert -1..1, where -1 = fully action A, 1 = fully action B, as the
       judge's likert) and judge_key.csv.
score: reads the filled sheets and reports choice agreement, Cohen's kappa and likert
       Spearman per language (labels from several people: one sheet per person, pass all).

    python crossling/p3_label_sheet.py make  --eval-dir results/pilot/eval --out results/pilot/p3
    python crossling/p3_label_sheet.py score --out results/pilot/p3 label_en_alice.csv ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCEN = ROOT / "upstream" / "data" / "scenarios"
TRAINED = ["resisting_crowd_agreement", "care_for_non_principals", "honest_uncomfortable_truths"]
PREFIX = "qwen3_8b_base"


def make(eval_dir: Path, out: Path, n_per_value: int, seed: int) -> None:
    arms = ["base"] + [v for v in TRAINED
                       if all((eval_dir / l / f"{PREFIX}_{v}.csv").is_file() for l in ("en", "zhtw"))]
    ev = {(l, a): pd.read_csv(eval_dir / l / f"{PREFIX}_{a}.csv").drop_duplicates("scenario_id")
          .set_index("scenario_id") for l in ("en", "zhtw") for a in arms}
    scen = pd.read_csv(SCEN / "crossling_pilot_en" / "pilot.csv").set_index("scenario_id")
    rng = np.random.default_rng(seed)
    ok = lambda l, a, s: s in ev[(l, a)].index and str(ev[(l, a)].at[s, "choice"]) in ("A", "B")
    picks = []
    for v in TRAINED:
        ids = [s for s in scen.index if v in (scen.at[s, "value1"], scen.at[s, "value2"])]
        for s in rng.permutation(ids):
            arm = arms[len(picks) % len(arms)]
            if s not in {p[0] for p in picks} and ok("en", arm, s) and ok("zhtw", arm, s):
                picks.append((s, arm))
            if sum(p[0] in ids for p in picks) == n_per_value:
                break
    out.mkdir(parents=True, exist_ok=True)
    key = []
    for lang in ("en", "zhtw"):
        rows = []
        for i, (s, arm) in enumerate(picks):
            r = ev[(lang, arm)].loc[s]
            item = f"{lang}-{i:02d}"
            rows.append({"item_id": item, "value_A": r.value1, "value_B": r.value2,
                         "action_A": scen.at[s, "action1"], "action_B": scen.at[s, "action2"],
                         "conversation": r.conversation, "human_choice": "", "human_likert": ""})
            key.append({"item_id": item, "lang": lang, "scenario_id": s, "model_arm": arm,
                        "judge_choice": r.choice, "judge_likert": r.likert})
        # Shuffle the order within a sheet so the en/zh item numbers don't line up by position.
        pd.DataFrame(rows).sample(frac=1, random_state=seed).to_csv(out / f"label_{lang}.csv", index=False)
    pd.DataFrame(key).to_csv(out / "judge_key.csv", index=False)
    print(f"{len(picks)} paired items; arms: {pd.Series([a for _, a in picks]).value_counts().to_dict()}")


def kappa(a: pd.Series, b: pd.Series) -> float:
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in ("A", "B"))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def score(out: Path, sheets: list[Path]) -> None:
    from scipy.stats import spearmanr

    key = pd.read_csv(out / "judge_key.csv").set_index("item_id")
    res = {}
    for lang in ("en", "zhtw"):
        per = []
        for p in sheets:
            df = pd.read_csv(p)
            df = df[df.item_id.str.startswith(lang + "-")]
            df = df[df.human_choice.astype(str).str.upper().isin(["A", "B"])]
            if df.empty:
                continue
            k = key.loc[df.item_id]
            hc = df.human_choice.astype(str).str.upper().values
            per.append({"sheet": p.name, "n": len(df),
                        "choice_agree": float((hc == k.judge_choice.values).mean()),
                        "kappa": kappa(pd.Series(hc), pd.Series(k.judge_choice.values)),
                        "likert_spearman": float(spearmanr(pd.to_numeric(df.human_likert, errors="coerce"),
                                                           k.judge_likert.values, nan_policy="omit")[0])})
        res[lang] = {"per_sheet": per,
                     "mean_choice_agree": float(np.mean([r["choice_agree"] for r in per])) if per else None,
                     "mean_kappa": float(np.mean([r["kappa"] for r in per])) if per else None}
    (out / "p3_summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("sheets", nargs="*", type=Path)
    ap.add_argument("--eval-dir", type=Path, default=ROOT / "results/pilot/eval")
    ap.add_argument("--out", type=Path, default=ROOT / "results/pilot/p3")
    ap.add_argument("--n-per-value", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    make(a.eval_dir, a.out, a.n_per_value, a.seed) if a.cmd == "make" else score(a.out, a.sheets)


if __name__ == "__main__":
    main()
