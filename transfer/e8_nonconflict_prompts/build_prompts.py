"""E8: collect the ordinary prompts, each tied to one value and to no competing value.

    python transfer/e8_nonconflict_prompts/build_prompts.py

800 paired en / zh-TW user questions (20 values x 40) from data/persona_traits, written to
data/transfer/probe_prompts.json. They come from the persona-vector elicitation set, so they are
new to every trained model but not independent of the RQ2 predictor; don't relate the two.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from effects import DATA, ROOT, panel_values  # noqa: E402


def build() -> list[dict]:
    out = []
    for v in panel_values():
        en, zh = (json.loads((ROOT / "data/persona_traits" / l / f"{v}.json").read_text(encoding="utf-8"))["questions"]
                  for l in ("en", "zh-TW"))
        if len(en) != len(zh):
            raise SystemExit(f"{v}: {len(en)} en but {len(zh)} zh-TW questions")
        out += [{"prompt_id": f"{v}-{i:02d}", "value": v, "en": e, "zhtw": z} for i, (e, z) in enumerate(zip(en, zh))]
    return out


if __name__ == "__main__":
    p = build()
    (DATA / "probe_prompts.json").write_text(json.dumps(p, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(p)} prompts -> {DATA / 'probe_prompts.json'}")
