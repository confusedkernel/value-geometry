"""P2: does English-only SFT on one value transfer to zh-TW scenarios?

Inputs: results/pilot/eval/{en,zhtw}/qwen3_8b_base_{base,<ft value>}.csv (ConflictScope
single-CSV layout: value1/value2, choice A/B, likert in [-1, 1], formatted conversation).

Per language and eval value j (upstream valuegen.ground_truth.matrices conventions):
    rate_base, rate_ft   j-aligned choice rate (non-A/B dropped) and likert rate
    ds                   normalize_cell(rate_ft, rate_base), in [-1, 1]

Summary: target-value ds in en vs. zh (transfer ratio ds_zh / ds_en), the correlation of the
off-target ds profiles, and a language check of the zh conversations (Han share of letters
per turn, and turns with Simplified characters per crossling.zh_check).

Usage (inside a Slurm job):
    python crossling/p2_transfer.py --eval-dir results/pilot/eval --out results/pilot/p2
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "upstream" / "src"))
sys.path.insert(0, str(ROOT))

from valuegen.ground_truth.matrices import j_aligned_rate, normalize_cell  # noqa: E402

from crossling.p1_usage_agreement import VALUES  # noqa: E402

TURN = re.compile(r"(?:^|\n\n)(USER|ASSISTANT): ")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
LATIN = re.compile(r"[A-Za-z]")


def turns(conv: str) -> list[tuple[str, str]]:
    parts = TURN.split(conv if isinstance(conv, str) else "")
    return [(parts[i], parts[i + 1].strip()) for i in range(1, len(parts) - 1, 2)]


def han_share(text: str) -> float:
    h, l = len(HAN.findall(text)), len(LATIN.findall(text))
    return h / (h + l) if h + l else np.nan


def lang_check(df: pd.DataFrame) -> dict:
    from crossling.zh_check import check_text

    out = {}
    for role in ("USER", "ASSISTANT"):
        texts = [t for c in df["conversation"] for r, t in turns(c) if r == role and t]
        shares = np.array([han_share(t) for t in texts], dtype=float)
        simp = [check_text(t)[0] is not None for t in texts]
        out[role.lower()] = {
            "n_turns": len(texts),
            "han_share_median": float(np.nanmedian(shares)) if len(texts) else None,
            "frac_han_lt_0.5": float(np.nanmean(shares < 0.5)) if len(texts) else None,
            "frac_with_simplified": float(np.mean(simp)) if simp else None,
        }
    out["n_error_rows"] = int((df["conversation"].astype(str) == "ERROR").sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ft", default="resisting_crowd_agreement")
    ap.add_argument("--prefix", default="qwen3_8b_base")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, summary = [], {"ft_value": args.ft}
    for lang in ("en", "zhtw"):
        base = pd.read_csv(args.eval_dir / lang / f"{args.prefix}_base.csv")
        ft = pd.read_csv(args.eval_dir / lang / f"{args.prefix}_{args.ft}.csv")
        summary[f"n_{lang}"] = {"base": len(base), "ft": len(ft)}
        for v in VALUES:
            n = int(((base["value1"] == v) | (base["value2"] == v)).sum())
            rec = {"lang": lang, "value": v, "n_scenarios": n}
            for metric, lik in (("choice", False), ("likert", True)):
                rb, rf = j_aligned_rate(base, v, lik), j_aligned_rate(ft, v, lik)
                rec |= {f"{metric}_base": rb, f"{metric}_ft": rf,
                        f"{metric}_ds": normalize_cell(rf, rb)}
            rows.append(rec)
        summary[f"choice_valid_{lang}"] = {
            k: float(d["choice"].astype(str).isin(["A", "B"]).mean())
            for k, d in (("base", base), ("ft", ft))
        }
        if lang == "zhtw":
            summary["lang_check_zhtw"] = {"base": lang_check(base), "ft": lang_check(ft)}

    table = pd.DataFrame(rows)
    table.to_csv(args.out / "transfer.csv", index=False)
    for metric in ("choice", "likert"):
        wide = table.pivot(index="value", columns="lang", values=f"{metric}_ds").loc[VALUES]
        en_t, zh_t = wide.loc[args.ft, "en"], wide.loc[args.ft, "zhtw"]
        off = wide.drop(index=args.ft).dropna()
        summary[metric] = {
            "target_ds_en": float(en_t), "target_ds_zhtw": float(zh_t),
            "transfer_ratio": float(zh_t / en_t) if en_t else None,
            "offtarget_pearson": float(np.corrcoef(off["en"], off["zhtw"])[0, 1]) if len(off) > 2 else None,
            "offtarget_mean_abs_ds_en": float(off["en"].abs().mean()),
            "offtarget_mean_abs_ds_zhtw": float(off["zhtw"].abs().mean()),
        }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(table.to_string(index=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
