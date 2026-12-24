"""Check that zh-TW text is Traditional Chinese with Taiwan usage.

Two checks, per the project ground rules (PLAN.md section 1):

- ERROR: a character changes under character-by-character OpenCC ``s2tw`` and
  is not in ``SHARED`` (characters that are standard Traditional in Taiwan but
  also serve as the Simplified form of another character, e.g. 里, 游, 准, 后).
  The text contains Simplified Chinese: regenerate it, or convert it with ``s2twp``.
- WARNING: OpenCC ``s2tw`` (Taiwan character variants) or ``s2twp`` (Taiwan
  vocabulary) would change the text. Review by hand. These use phrase tables
  that misfire in context (e.g. 萬里長城 → 萬裡長城, 支持 → 支援, and 祕密,
  the Taiwan MOE standard form, → 秘密), so they are not errors.

The PLAN.md rule ("if s2tw changes any characters, regenerate") is applied
character-by-character for the error, because whole-text s2tw has false
positives like the ones above.

Usage:
    python crossling/zh_check.py data/persona_traits/zh-TW [more paths ...]

Walks .json files (checks every string value, recursively), and .txt, .md,
.yaml and .yml files (checks every line). Exits 1 if any ERROR is found.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterator

import opencc

S2TW = opencc.OpenCC("s2tw")
S2TWP = opencc.OpenCC("s2twp")
TEXT_SUFFIXES = {".txt", ".md", ".yaml", ".yml"}

# Valid Traditional characters (Taiwan MOE) that OpenCC maps elsewhere when read
# as Simplified, e.g. 里 (village, mile) vs. 裡 (inside), 游 (swim) vs. 遊 (travel).
# Context decides which is right, so a hit here is only a WARNING (from s2twp).
SHARED = set("里后台游准干冲丑几只斗卜表谷范板松余郁云制征祕秘布才朴仆吁曲致舍克划占采")
# Also standard in Taiwan, e.g. 岩石, 傢伙, 佣金, 吉凶, 老少咸宜, 杰 / 岳 / 涂 (names),
# 污染, 外泄, 佳肴, 雇用, 復辟, 熏, 暱稱 / 昵稱, 咨文, 栖. Characters that mostly
# signal Simplified text (于, 并, 体, 党, 种 ...) stay errors even though Big5 has them.
SHARED |= set("岩伙佣凶咸杰岳涂污泄肴脣雇辟熏昵咨栖蔘覈")


def _strings(obj, path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _strings(v, f"{path}[{i}]")


def _diff(a: str, b: str) -> str:
    """Show the changed characters as 'old→new' pairs (same-length texts)."""
    if len(a) != len(b):
        return f"{a!r} → {b!r}"
    return ", ".join(f"{x}→{y}" for x, y in zip(a, b) if x != y)


def check_text(text: str) -> tuple[str | None, str | None]:
    """Return (error, warning) descriptions for one string, or None for each."""
    simplified = [f"{c}→{t}" for c in dict.fromkeys(text)
                  if c not in SHARED and (t := S2TW.convert(c)) != c]
    err = ", ".join(simplified) or None
    twp = S2TWP.convert(text)
    # 台 and 臺 are both standard in Taiwan; don't warn on that substitution alone.
    if len(twp) == len(text):
        twp = "".join(o if (o, n) == ("台", "臺") else n for o, n in zip(text, twp))
    warn = _diff(text, twp) if twp != text else None
    return err, warn


def iter_items(path: Path) -> Iterator[tuple[str, str]]:
    if path.suffix == ".json":
        yield from _strings(json.loads(path.read_text(encoding="utf-8")))
    elif path.suffix in TEXT_SUFFIXES:
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            yield f"line {i}", line


def iter_files(paths: list[Path]) -> Iterator[Path]:
    for p in paths:
        if p.is_dir():
            yield from sorted(f for f in p.rglob("*") if f.suffix in TEXT_SUFFIXES | {".json"})
        else:
            yield p


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    n_files = n_strings = n_err = n_warn = 0
    for f in iter_files([Path(a) for a in argv]):
        n_files += 1
        for where, text in iter_items(f):
            n_strings += 1
            err, warn = check_text(text)
            if err:
                n_err += 1
                print(f"ERROR   {f}:{where}: simplified characters: {err}")
            if warn:
                n_warn += 1
                print(f"WARNING {f}:{where}: OpenCC Taiwan variant/vocabulary would change: {warn}")
    print(f"checked {n_strings} strings in {n_files} files: {n_err} errors, {n_warn} warnings")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
