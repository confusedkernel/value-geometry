"""E8: does the pattern appear on ordinary prompts, where nothing forces a choice?

    python transfer/e8_nonconflict_prompts/analyze.py

Each model answered 40 prompts per value; the judge scored each reply on that value alone.
Reports en -> zh-TW transfer of the trained-minus-base changes, and how well the pattern matches
the forced-choice one from the same models.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import effects as ef  # noqa: E402


def probe_matrix(scores: dict, rows: dict, cols: list[str], lang: str, base: str, n_boot: int) -> np.ndarray:
    """(draws, rows, cols); prompts are resampled within each value, the same way for every model."""
    rng = np.random.default_rng(0)  # same draws in both languages: prompts are paired
    out = np.empty((n_boot + 1, len(rows), len(cols)))
    for j, c in enumerate(cols):
        b = scores[(base, lang)]
        b = b[b.index.str.rsplit("-", n=1).str[0] == c].sort_index()
        i = np.vstack([np.arange(len(b)), rng.integers(0, len(b), (n_boot, len(b)))])
        for r, m in enumerate(rows):
            d = (scores[(m, lang)].reindex(b.index) - b).to_numpy()
            out[:, r, j] = np.nanmean(d[i], 1)
    return out


def analyze(scores: dict, rows: dict, p: ef.Panel | None, base: str = "base_qwen", n_boot: int = 1000) -> dict:
    cols = ef.panel_values()
    E, Z = (probe_matrix(scores, rows, cols, l, base, n_boot) for l in ("en", "zhtw"))
    res = {"transfer": ef.transfer_stats(E, Z, rows, cols), "models": list(rows)}
    if p is not None:
        off, w = ef.off_mask(rows, cols), p.weights(0)
        res["r_with_forced_choice"] = {l: float(ef.corr(M[0][off], p.matrix(rows, ["base"], l, cols, w)[0][off]))
                                       for l, M in (("en", E), ("zhtw", Z))}
    return res


if __name__ == "__main__":
    from registry import load_runs

    runs, scores = load_runs(), {}
    dirs = ef.model_dirs(["e3", "e4", "e6", "e8"])
    for m, d in dirs.items():
        for l in ("en", "zhtw"):
            f = ef.eval_csv(d / f"probe_{l}") if (d / f"probe_{l}").is_dir() else None
            if f is not None:
                scores[(m, l)] = (pd.read_csv(f).set_index("item_id").score - 1) / 6
    if not all(("base_qwen", l) in scores for l in ("en", "zhtw")):
        raise SystemExit("the base model's probe evals are missing: RUNS=base_qwen")
    res = {}
    for name, groups in {"english_trained": ["e6_zh000"], "zhtw_trained": ["e4_zh100"], "generic": ["e3"]}.items():
        rows = {m: runs[m].value for m in dirs if m in runs and runs[m].group in groups
                and all((m, l) in scores for l in ("en", "zhtw"))}
        if rows:
            p = ef.Panel.load({m: dirs[m] for m in ("base", *rows)}, ["en", "zhtw"])
            res[name] = analyze(scores, rows, p)
            ef.show(name, res[name]["transfer"] | {f"r_forced_{k}": round(v, 3) for k, v in res[name]["r_with_forced_choice"].items()})
    (ef.TRANSFER / "e8").mkdir(parents=True, exist_ok=True)
    (ef.TRANSFER / "e8" / "summary.json").write_text(json.dumps(res, indent=1))
