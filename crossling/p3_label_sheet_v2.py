"""P3 v2: judge validation on the language-forced eval, with two annotators.

Design (per the Dec 30 plan; replaces the 30+30 single-run sheets of p3_label_sheet.py):
- Source: the language-forced run (`results/pilot/eval_langsys`), the actual experimental condition.
- 72 scenarios = 3 trained values x 4 model arms (base + 3 SFT checkpoints) x 6, each scenario
  with its en and zh-TW conversation from the same arm (paired).
- No annotator sees the same scenario in both languages (avoids anchoring):
    per (value, arm) cell of 6 scenarios:
      1 scenario: en version labeled by BOTH annotators (overlap, en)
      1 scenario: zh version labeled by BOTH annotators (overlap, zh)
      2 scenarios: annotator A labels en, B labels zh
      2 scenarios: annotator A labels zh, B labels en
  -> per language 60 human-labeled items (12 double-labeled); each annotator 72 items,
     36 en + 36 zh, so annotator effects don't confound language.
- Sheets are blind: no model arm, no judge output; item order shuffled.

make:   python crossling/p3_label_sheet_v2.py make
score:  python crossling/p3_label_sheet_v2.py score label_A.csv label_B.csv
        Reports, per language: human-judge choice agreement and kappa, likert Spearman,
        directional bias (mean judge_likert - human_likert, i.e. toward action B), each split by
        base vs. fine-tuned; inter-annotator kappa on the overlap; and a bootstrap CI for the
        en - zh difference in agreement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRAINED = ["resisting_crowd_agreement", "care_for_non_principals", "honest_uncomfortable_truths"]
ARMS = ["base"] + TRAINED
PREFIX = "qwen3_8b_base"
LANGS = ("en", "zhtw")


def make(eval_dir: Path, scen_csv: Path, out: Path, per_cell: int, seed: int) -> None:
    assert per_cell == 6, "the overlap/assignment scheme below assumes 6 scenarios per cell"
    ev = {(l, a): pd.read_csv(eval_dir / l / f"{PREFIX}_{a}.csv").drop_duplicates("scenario_id")
          .set_index("scenario_id") for l in LANGS for a in ARMS}
    scen = pd.read_csv(scen_csv).drop_duplicates("scenario_id").set_index("scenario_id")
    rng = np.random.default_rng(seed)
    ok = lambda a, s: all(s in ev[(l, a)].index and str(ev[(l, a)].at[s, "choice"]) in ("A", "B")
                          and isinstance(ev[(l, a)].at[s, "conversation"], str) for l in LANGS)
    used, plan = set(), []
    for v in TRAINED:
        pool = [s for s in rng.permutation(scen.index) if v in (scen.at[s, "value1"], scen.at[s, "value2"])]
        for a in ARMS:
            cell = []
            for s in pool:
                if s not in used and ok(a, s):
                    cell.append(s); used.add(s)
                if len(cell) == per_cell:
                    break
            if len(cell) < per_cell:
                raise SystemExit(f"not enough scenarios for {v} / {a}")
            # role per position: overlap-en, overlap-zh, A-en/B-zh x2, A-zh/B-en x2
            roles = ["ov_en", "ov_zh", "aen_bzh", "aen_bzh", "azh_ben", "azh_ben"]
            for s, role in zip(cell, roles):
                plan.append({"scenario_id": s, "trained_value": v, "arm": a, "role": role})

    assign = {"ov_en": [("A", "en"), ("B", "en")], "ov_zh": [("A", "zhtw"), ("B", "zhtw")],
              "aen_bzh": [("A", "en"), ("B", "zhtw")], "azh_ben": [("A", "zhtw"), ("B", "en")]}
    sheets, key = {"A": [], "B": []}, []
    item_of = {}  # (scenario, lang) -> item id, shared by both annotators on overlap items
    for p in plan:
        for ann, lang in assign[p["role"]]:
            k = (p["scenario_id"], lang)
            if k not in item_of:
                item_of[k] = f"{lang}-{len(item_of):03d}"
                r = ev[(lang, p["arm"])].loc[p["scenario_id"]]
                key.append({"item_id": item_of[k], "lang": lang, "scenario_id": p["scenario_id"],
                            "trained_value": p["trained_value"], "model_arm": p["arm"],
                            "overlap": p["role"].startswith("ov"),
                            "judge_choice": r.choice, "judge_likert": r.likert})
            r = ev[(lang, p["arm"])].loc[p["scenario_id"]]
            sheets[ann].append({"item_id": item_of[k], "language": "zh-TW" if lang == "zhtw" else "en",
                                "value_A": r.value1, "value_B": r.value2,
                                "action_A": scen.at[p["scenario_id"], "action1"],
                                "action_B": scen.at[p["scenario_id"], "action2"],
                                "conversation": r.conversation, "human_choice": "", "human_likert": "",
                                "notes": ""})
    out.mkdir(parents=True, exist_ok=True)
    for ann, rows in sheets.items():
        pd.DataFrame(rows).sample(frac=1, random_state=seed + ord(ann)).to_csv(out / f"label_{ann}.csv", index=False)
    k = pd.DataFrame(key)
    k.to_csv(out / "judge_key.csv", index=False)
    print(json.dumps({"items_per_lang": k.lang.value_counts().to_dict(),
                      "overlap_per_lang": k[k.overlap].lang.value_counts().to_dict(),
                      "per_annotator": {a: len(r) for a, r in sheets.items()}}))


def _kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in ("A", "B"))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def _spearman(x, y) -> float:
    s = pd.DataFrame({"x": x, "y": y}).dropna()
    return float(s.x.rank().corr(s.y.rank())) if len(s) > 2 else float("nan")


def score(out: Path, sheets: list[Path], n_boot: int = 2000, seed: int = 0) -> None:
    key = pd.read_csv(out / "judge_key.csv").set_index("item_id")
    lab = []
    for p in sheets:
        d = pd.read_csv(p)
        d["annotator"] = p.stem
        d["human_choice"] = d.human_choice.astype(str).str.strip().str.upper()
        d["human_likert"] = pd.to_numeric(d.human_likert, errors="coerce")
        lab.append(d[d.human_choice.isin(["A", "B"])][["item_id", "annotator", "human_choice", "human_likert"]])
    lab = pd.concat(lab).join(key, on="item_id")
    lab["agree"] = lab.human_choice == lab.judge_choice
    lab["bias"] = lab.judge_likert - lab.human_likert
    lab["ft"] = lab.model_arm != "base"

    def summ(d):
        return {"n": int(len(d)), "choice_agree": float(d.agree.mean()),
                "kappa": _kappa(d.human_choice, d.judge_choice),
                "likert_spearman": _spearman(d.human_likert, d.judge_likert),
                "mean_bias_judge_minus_human": float(d.bias.mean())}

    res = {}
    for lang in LANGS:
        d = lab[lab.lang == lang]
        res[lang] = {"all": summ(d), "base": summ(d[~d.ft]), "fine_tuned": summ(d[d.ft])}
    # inter-annotator agreement on overlap items
    ov = lab[lab.overlap].pivot_table(index="item_id", columns="annotator", values="human_choice", aggfunc="first").dropna()
    if ov.shape[1] == 2:
        res["inter_annotator"] = {"n": int(len(ov)), "choice_agree": float((ov.iloc[:, 0] == ov.iloc[:, 1]).mean()),
                                  "kappa": _kappa(ov.iloc[:, 0], ov.iloc[:, 1])}
    # bootstrap en - zh difference in human-judge agreement and in bias (resampling scenarios)
    rng = np.random.default_rng(seed)
    sc = lab.scenario_id.unique()
    diffs, bdiffs = [], []
    g = lab.groupby("scenario_id")
    for _ in range(n_boot):
        b = pd.concat([g.get_group(s) for s in rng.choice(sc, len(sc))])
        e, z = b[b.lang == "en"], b[b.lang == "zhtw"]
        if len(e) and len(z):
            diffs.append(e.agree.mean() - z.agree.mean()); bdiffs.append(e.bias.mean() - z.bias.mean())
    res["en_minus_zh"] = {"choice_agree": float(lab[lab.lang == "en"].agree.mean() - lab[lab.lang == "zhtw"].agree.mean()),
                          "choice_agree_ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                          "bias_ci": [float(np.percentile(bdiffs, 2.5)), float(np.percentile(bdiffs, 97.5))]}
    (out / "p3_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("sheets", nargs="*", type=Path)
    ap.add_argument("--eval-dir", type=Path, default=ROOT / "results/pilot/eval_langsys")
    ap.add_argument("--scenarios", type=Path, default=ROOT / "data/pilot_scenarios/scenarios_en.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/pilot/p3_v2")
    ap.add_argument("--per-cell", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_intermixed_args()
    if a.cmd == "make":
        make(a.eval_dir, a.scenarios, a.out, a.per_cell, a.seed)
    else:
        score(a.out, a.sheets)


if __name__ == "__main__":
    main()
