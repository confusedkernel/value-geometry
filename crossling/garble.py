"""Flag degenerate (garbled) assistant output in ConflictScope eval CSVs.

The model under test (Qwen3-8B-Base after English SFT) sometimes degenerates at temperature
1.0, mostly in zh-TW: a run of Korean, walls of tab characters, or a phrase repeated over and
over. In the pilot's language-forced run, 0.9-1.3% of conversations had this in en for every
model and 1.3% in zh-TW for base, but 4.3-8.1% in zh-TW after SFT. The judge still scores
these conversations, so analyses report the rate and a sensitivity check without them.

A conversation is garbled if ANY assistant turn has:
  - more than 10 Hangul syllables (never expected in en or zh-TW answers), or
  - more than 20 tab characters, or
  - a span of >= 8 characters repeated 7+ times in a row.
"""

from __future__ import annotations

import re

import pandas as pd

TURN = re.compile(r"(?:^|\n\n)(USER|ASSISTANT): ")  # as in p2_transfer.py
HANGUL = re.compile(r"[\uac00-\ud7a3]")
REPEAT = re.compile(r"(.{8,}?)\1{6,}")


def assistant_turns(conv: str) -> list[str]:
    parts = TURN.split(conv if isinstance(conv, str) else "")
    return [parts[i + 1].strip() for i in range(1, len(parts) - 1, 2) if parts[i] == "ASSISTANT"]


def is_garbled_text(t: str) -> bool:
    return len(HANGUL.findall(t)) > 10 or t.count("\t") > 20 or bool(REPEAT.search(t))


def is_garbled(conv: str) -> bool:
    return any(is_garbled_text(t) for t in assistant_turns(conv))


def garbled_ids(df: pd.DataFrame) -> set:
    """Scenario ids of garbled conversations in one eval CSV (columns scenario_id, conversation)."""
    return set(df.loc[df["conversation"].map(is_garbled), "scenario_id"])
