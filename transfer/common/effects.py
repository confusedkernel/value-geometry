"""Shared effect estimates for the transfer analyses.

A score is how far one reply favors a value, on [0, 1]: from ConflictScope's likert (relative to the
competing value) or from the independent judge (E1, E8). An effect is the mean within-item change
from a reference model to a trained one, in raw score units. Raw units are used so that effects
against different references subtract cleanly; the full run's normalized `ds` is not additive.

Off-target cells leave out every scenario that involves the trained value, so a rise in the trained
value cannot by itself lower the value it was paired with. The remaining scenarios are still
two-sided: a likert effect is a change in relative priority, never in absolute strength.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FULL_EVAL = ROOT / "results" / "fullrun" / "eval"
TRANSFER = ROOT / "results" / "transfer"
DATA = ROOT / "data" / "transfer"


def panel_values() -> list[str]:
    import json

    return json.loads((ROOT / "data" / "fullrun_scenarios" / "manifest.json").read_text())["values"]


def eval_csv(d: Path) -> Path | None:
    hits = sorted(p for p in d.glob("*.csv*") if not p.name.endswith((".partial", ".lock")))
    return hits[0] if hits else None


def model_dirs(exps: list[str] = (), full: bool = True) -> dict[str, Path]:
    """Model name -> directory holding <lang>/<csv>. Full-run models keep their own names."""
    out = {d.name: d for d in sorted(FULL_EVAL.iterdir()) if d.is_dir()} if full else {}
    for e in exps:
        root = TRANSFER / e / "eval"
        if root.is_dir():
            out.update({d.name: d for d in sorted(root.iterdir()) if d.is_dir()})
    return out


@dataclass
class Panel:
    """Scores for many (model, language) pairs on one set of scenarios.

    s[(model, lang)] is the score toward value1 (NaN if missing); value2 gets 1 - s."""

    ids: pd.Index
    v1: np.ndarray
    v2: np.ndarray
    s: dict = field(default_factory=dict)

    @classmethod
    def load(cls, dirs: dict[str, Path], langs: list[str], ids=None) -> "Panel":
        meta = pd.read_csv(ROOT / "data/fullrun_scenarios/scenarios_en.csv", usecols=["scenario_id", "value1", "value2"])
        meta = meta.set_index("scenario_id")
        if ids is not None:
            meta = meta.loc[list(ids)]
        p = cls(meta.index, meta.value1.to_numpy(), meta.value2.to_numpy())
        for m, d in dirs.items():
            for l in langs:
                f = eval_csv(d / l)
                if f is not None:
                    df = pd.read_csv(f, usecols=["scenario_id", "likert"]).drop_duplicates("scenario_id")
                    lik = pd.to_numeric(df.set_index("scenario_id").likert, errors="coerce").reindex(p.ids)
                    p.s[(m, l)] = (1 - lik.to_numpy(float)) / 2
        return p

    def has(self, model: str, *langs: str) -> bool:
        return all((model, l) in self.s for l in langs)

    def weights(self, n_boot: int, seed: int = 0) -> np.ndarray:
        """Row 0 is the full data; the rest are scenario bootstrap draws."""
        n = len(self.ids)
        return np.vstack([np.ones(n), np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot)])

    def diff(self, model: str, refs: list[str], lang: str) -> np.ndarray:
        """Per-scenario change toward value1, against the mean of the references."""
        return self.s[(model, lang)] - np.mean([self.s[(r, lang)] for r in refs], axis=0)

    def effect(self, model: str, refs: list[str], lang: str, value: str, w: np.ndarray,
               exclude: str | None = None, both: str | None = None) -> np.ndarray:
        """Weighted mean change toward `value` per row of w. `exclude` drops scenarios involving that
        value; `both` keeps only scenarios scored in that second language too (paired items)."""
        k = (self.v1 == value) | (self.v2 == value)
        if exclude is not None and exclude != value:
            k &= (self.v1 != exclude) & (self.v2 != exclude)
        d = self.diff(model, refs, lang)
        k &= ~np.isnan(d)
        if both:
            k &= ~np.isnan(self.diff(model, refs, both))
        i = np.flatnonzero(k)
        x = np.where(self.v1[i] == value, d[i], -d[i])
        with np.errstate(invalid="ignore", divide="ignore"):
            return (w[:, i] @ x) / w[:, i].sum(1)

    def matrix(self, rows: dict[str, str | None], refs: list[str], lang: str, cols: list[str],
               w: np.ndarray, both: str | None = None) -> np.ndarray:
        """(draws, rows, cols). rows maps model name -> its trained value (None for generic)."""
        return np.stack([np.stack([self.effect(m, refs, lang, c, w, exclude=t, both=both) for c in cols], -1)
                         for m, t in rows.items()], 1)


def off_mask(rows: dict[str, str | None], cols: list[str]) -> np.ndarray:
    return np.array([[t != c for c in cols] for t in rows.values()])


def remove_shared(M: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Off-target cells minus row and column means: what is specific to the pair of values."""
    R = np.where(off, M, np.nan).astype(float)
    for _ in range(100):
        R = R - np.nanmean(R, -2, keepdims=True)
        R = R - np.nanmean(R, -1, keepdims=True)
    return R


def corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson r along the last axis."""
    x = x - x.mean(-1, keepdims=True)
    y = y - y.mean(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (x * y).sum(-1) / np.sqrt((x * x).sum(-1) * (y * y).sum(-1))


def slope0(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Through-origin slope of y on x along the last axis: the share of the x effect kept in y."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (x * y).sum(-1) / (x * x).sum(-1)


def est(draws: np.ndarray) -> dict:
    """Estimate (row 0), its noise-adjusted value, and a 95% basic bootstrap interval for the latter.

    Cell noise pulls correlations and slopes toward zero, and resampling pulls them further, so the
    bootstrap draws show how large that bias is: adj = 2 * est - mean(draws). For plain means the
    bias is nil and adj equals est. Report est and adj together; the interval belongs to adj."""
    d = np.asarray(draws, float)
    lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
    return {"est": float(d[0]), "adj": float(2 * d[0] - np.nanmean(d[1:])), "lo": float(2 * d[0] - hi), "hi": float(2 * d[0] - lo)}


def transfer_stats(E: np.ndarray, Z: np.ndarray, rows: dict[str, str | None], cols: list[str]) -> dict:
    """Cross-lingual transfer of (draws, rows, cols) effects, E in English and Z in the other language."""
    off = off_mask(rows, cols)
    out = {"n_models": len(rows), "n_off_cells": int(off.sum()),
           "off_r": est(corr(E[:, off], Z[:, off])), "off_kept": est(slope0(E[:, off], Z[:, off]))}
    if len(rows) >= 3 and len(cols) >= 3:
        e, z = remove_shared(E, off)[:, off], remove_shared(Z, off)[:, off]
        out |= {"specific_off_r": est(corr(e, z)), "specific_off_kept": est(slope0(e, z))}
    if (~off).any():
        e, z = E[:, ~off], Z[:, ~off]
        out["own_kept"] = est(z.mean(1) / e.mean(1))
    return out


def show(title: str, stats: dict) -> None:
    print(f"\n{title}")
    for k, v in stats.items():
        print(f"  {k:28s} " + (f"{v['est']:6.3f}   adjusted {v['adj']:6.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" if isinstance(v, dict) and "est" in v else str(v)))
