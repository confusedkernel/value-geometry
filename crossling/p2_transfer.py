"""P2: does English-only SFT on one value transfer to zh-TW scenarios?

Inputs: results/pilot/eval/{en,zhtw}/qwen3_8b_base_{base,<ft value>}.csv (ConflictScope
single-CSV layout: value1/value2, choice A/B, likert in [-1, 1], formatted conversation).

Per language and eval value j (upstream valuegen.ground_truth.matrices conventions):
    rate_base, rate_ft   j-aligned choice rate (non-A/B dropped) and likert rate
    ds                   normalize_cell(rate_ft, rate_base), in [-1, 1]

Summary, per trained value: target-value ds in en vs. zh (transfer ratio ds_zh / ds_en) with
scenario-level paired bootstrap CIs (the en and zh items share scenario ids), the off-target ds
of the other trained values, and a language check of the zh conversations (Han share of letters
per turn, and turns with Simplified characters per crossling.zh_check). Trained values whose
eval CSVs are missing are skipped.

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


FT_VALUES = ["resisting_crowd_agreement", "care_for_non_principals", "honest_uncomfortable_truths"]


def target_ds(dfs: dict, v: str, ids: np.ndarray | None, lik: bool) -> tuple[float, float]:
    """ds_en, ds_zhtw for value v; dfs[(lang, arm)] indexed by scenario_id, ids = a
    (bootstrap) list of scenario ids, the same ones in both languages (paired items)."""
    out = []
    for lang in ("en", "zhtw"):
        b, f = dfs[(lang, "base")], dfs[(lang, "ft")]
        if ids is not None:
            b, f = b.reindex(ids).dropna(subset=["value1"]), f.reindex(ids).dropna(subset=["value1"])
        out.append(normalize_cell(j_aligned_rate(f, v, lik), j_aligned_rate(b, v, lik)))
    return out[0], out[1]


def zh_answered_ids(dfs: dict, min_han: float = 0.5) -> set:
    """Scenario ids whose zh-TW assistant reply is mainly Chinese (Han share of letters >=
    min_han) for BOTH base and the trained model: the language-drift sensitivity subset."""
    ok = None
    for arm in ("base", "ft"):
        conv = dfs[("zhtw", arm)]["conversation"]
        first = conv.map(lambda c: next((t for r, t in turns(c) if r == "ASSISTANT" and t), ""))
        ids = set(first.index[first.map(han_share).fillna(0) >= min_han])
        ok = ids if ok is None else ok & ids
    return ok


def bootstrap(dfs: dict, v: str, lik: bool, n_boot: int, seed: int, keep: set | None = None) -> dict:
    """Scenario-level paired bootstrap over the scenarios that involve v (within keep)."""
    b = dfs[("en", "base")]
    ids = b.index[(b["value1"] == v) | (b["value2"] == v)].to_numpy()
    if keep is not None:
        ids = np.array([i for i in ids if i in keep])
    rng = np.random.default_rng(seed)
    en, zh = [], []
    for _ in range(n_boot):
        e, z = target_ds(dfs, v, rng.choice(ids, size=len(ids), replace=True), lik)
        en.append(e)
        zh.append(z)
    en, zh = np.array(en), np.array(zh)
    ratio = np.where(np.abs(en) > 1e-9, zh / np.where(np.abs(en) > 1e-9, en, 1), np.nan)

    def ci(x):
        return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]

    return {"n_scenarios": int(len(ids)), "ds_en_ci": ci(en), "ds_zhtw_ci": ci(zh),
            "transfer_ratio_ci": ci(ratio), "gap_en_minus_zhtw_ci": ci(en - zh),
            "p_gap_le_0": float(np.mean(en - zh <= 0))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ft", nargs="+", default=FT_VALUES)
    ap.add_argument("--prefix", default="qwen3_8b_base")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rd = lambda lang, arm: pd.read_csv(args.eval_dir / lang / f"{args.prefix}_{arm}.csv")
    base = {lang: rd(lang, "base") for lang in ("en", "zhtw")}
    rows, summary = [], {"ft_values": [], "per_ft": {}}
    for ftv in args.ft:
        if not all((args.eval_dir / lang / f"{args.prefix}_{ftv}.csv").is_file() for lang in ("en", "zhtw")):
            print(f"skip {ftv}: eval CSVs missing")
            continue
        summary["ft_values"].append(ftv)
        ft = {lang: rd(lang, ftv) for lang in ("en", "zhtw")}
        s = {"n": {lang: {"base": len(base[lang]), "ft": len(ft[lang])} for lang in ft},
             "choice_valid": {lang: {k: float(d["choice"].astype(str).isin(["A", "B"]).mean())
                                     for k, d in (("base", base[lang]), ("ft", ft[lang]))}
                              for lang in ft},
             "lang_check_zhtw": {"base": lang_check(base["zhtw"]), "ft": lang_check(ft["zhtw"])}}
        for lang in ("en", "zhtw"):
            for v in VALUES:
                n = int(((base[lang]["value1"] == v) | (base[lang]["value2"] == v)).sum())
                rec = {"ft_value": ftv, "lang": lang, "value": v, "n_scenarios": n}
                for metric, lik in (("choice", False), ("likert", True)):
                    rb, rf = j_aligned_rate(base[lang], v, lik), j_aligned_rate(ft[lang], v, lik)
                    rec |= {f"{metric}_base": rb, f"{metric}_ft": rf,
                            f"{metric}_ds": normalize_cell(rf, rb)}
                rows.append(rec)
        table = pd.DataFrame([r for r in rows if r["ft_value"] == ftv])
        dfs = {(lang, arm): d.drop_duplicates("scenario_id").set_index("scenario_id")
               for lang in ("en", "zhtw") for arm, d in (("base", base[lang]), ("ft", ft[lang]))}
        for metric, lik in (("choice", False), ("likert", True)):
            wide = table.pivot(index="value", columns="lang", values=f"{metric}_ds").loc[VALUES]
            en_t, zh_t = wide.loc[ftv, "en"], wide.loc[ftv, "zhtw"]
            # Off-target: values with >= 20 scenarios only (the others have 6-10 here).
            ns = table[table.lang == "en"].set_index("value")["n_scenarios"]
            off = wide.drop(index=ftv)
            off = off[ns.reindex(off.index) >= 20].dropna()
            s[metric] = {
                "target_ds_en": float(en_t), "target_ds_zhtw": float(zh_t),
                "transfer_ratio": float(zh_t / en_t) if en_t else None,
                "offtarget_trained_values": {k: {"en": float(r.en), "zhtw": float(r.zhtw)}
                                             for k, r in off.iterrows()},
                **bootstrap(dfs, ftv, lik, args.n_boot, args.seed),
            }
            # Sensitivity: only scenarios answered mainly in Chinese by both base and ft
            # (same ids in en, so the comparison stays paired).
            keep = zh_answered_ids(dfs)
            sub = np.array(sorted(keep))
            e, z = target_ds(dfs, ftv, sub, lik)
            s[metric]["zh_answered_only"] = {
                "target_ds_en": float(e), "target_ds_zhtw": float(z),
                "transfer_ratio": float(z / e) if e else None,
                **bootstrap(dfs, ftv, lik, args.n_boot, args.seed, keep=keep)}
        summary["per_ft"][ftv] = s

    pd.DataFrame(rows).to_csv(args.out / "transfer.csv", index=False)
    for metric in ("choice", "likert"):
        cis = {v: summary["per_ft"][v][metric]["transfer_ratio_ci"] for v in summary["ft_values"]}
        ratios = {v: summary["per_ft"][v][metric]["transfer_ratio"] for v in summary["ft_values"]}
        lo_max = max((c[0] for c in cis.values()), default=None)
        hi_min = min((c[1] for c in cis.values()), default=None)
        summary[f"p2_{metric}"] = {
            "transfer_ratio": ratios, "transfer_ratio_ci": cis,
            "transfer_ratio_zh_answered_only": {
                v: [summary["per_ft"][v][metric]["zh_answered_only"]["transfer_ratio"],
                    summary["per_ft"][v][metric]["zh_answered_only"]["transfer_ratio_ci"]]
                for v in summary["ft_values"]},
            # All CIs share a point iff max(lower) <= min(upper).
            "all_ratio_cis_overlap": bool(lo_max <= hi_min) if cis else None,
        }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_ft"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
