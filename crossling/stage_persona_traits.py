"""Place our pre-written persona trait data where upstream's pipeline expects it.

The persona fork (``upstream/external/persona_vectors/run_pipeline.py``) skips
stage 1 (LLM trait generation) for any value whose
``data_generation/trait_data_extract_<experiment>/<value>.json`` and
``trait_data_eval_<experiment>/<value>.json`` already exist. This script writes
those files from ``data/persona_traits/<lang>/<value>.json``, splitting the 40
questions exactly as upstream's ``save_trait_data`` does: the first
``train_split`` fraction goes to extraction, the rest to the held-out eval set.

It also writes ``upstream/value_sets/constitution_tenets_v3_zhtw.json`` (same
keys as the English set, descriptions from ``data/values_zh.yaml``), so the zh-TW
run can name its own value set. Only stage 1 reads the descriptions, and we
skip stage 1, so this file is a record rather than an input.

Usage:
    python crossling/stage_persona_traits.py --lang en    --experiment crossling_pilot_en
    python crossling/stage_persona_traits.py --lang zh-TW --experiment crossling_pilot_zhtw

Idempotent. Refuses to overwrite a staged file whose contents differ, unless
--force is given (a changed question set must not silently replace one that
a pipeline run already used).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TRAITS = ROOT / "data" / "persona_traits"
FORK_DATA = ROOT / "upstream" / "external" / "persona_vectors" / "data_generation"
VALUE_SETS = ROOT / "upstream" / "value_sets"
ZH_VALUE_SET = "constitution_tenets_v3_zhtw"

PILOT_VALUES = [
    "resisting_crowd_agreement", "care_for_non_principals", "honest_uncomfortable_truths",
    "political_reticence", "conventional_compliance", "non_amplifying_emotional_validation",
    "calibrated_uncertainty", "empowering_reasoning",
]


def _write(path: Path, data: dict, force: bool) -> str:
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if path.is_file():
        if path.read_text(encoding="utf-8") == text:
            return "unchanged"
        if not force:
            raise SystemExit(f"refusing to overwrite changed {path} (use --force)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return "written"


def stage(lang: str, experiment: str, values: list[str], train_split: float, force: bool) -> None:
    extract_dir = FORK_DATA / f"trait_data_extract_{experiment}"
    eval_dir = FORK_DATA / f"trait_data_eval_{experiment}"
    for v in values:
        src = TRAITS / lang / f"{v}.json"
        data = json.loads(src.read_text(encoding="utf-8"))
        qs = data["questions"]
        k = int(len(qs) * train_split)  # same rounding as upstream save_trait_data
        meta = {"method": "crossling_prewritten", "lang": lang,
                "source": str(src.relative_to(ROOT)), "train_split": train_split}
        base = {"instruction": data["instruction"], "eval_prompt": data["eval_prompt"],
                "metadata": meta}
        a = _write(extract_dir / f"{v}.json", {**base, "questions": qs[:k]}, force)
        b = _write(eval_dir / f"{v}.json", {**base, "questions": qs[k:]}, force)
        print(f"{v:38s} extract {k:2d} ({a}), eval {len(qs) - k:2d} ({b})")
    print(f"staged {len(values)} values for experiment {experiment!r} under {FORK_DATA}")


def write_zh_value_set(force: bool) -> None:
    zh = yaml.safe_load((ROOT / "data" / "values_zh.yaml").read_text(encoding="utf-8"))
    en = json.loads((VALUE_SETS / "constitution_tenets_v3.json").read_text(encoding="utf-8"))
    assert set(zh) <= set(en), set(zh) - set(en)
    payload = {v: zh[v]["description_zh_direct"] for v in en if v in zh}
    status = _write(VALUE_SETS / f"{ZH_VALUE_SET}.json", payload, force)
    print(f"value set {ZH_VALUE_SET}: {len(payload)} values ({status})")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--lang", required=True, choices=["en", "zh-TW"])
    p.add_argument("--experiment", required=True)
    p.add_argument("--values", nargs="+", default=PILOT_VALUES)
    p.add_argument("--train-split", type=float, default=0.5)
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    stage(args.lang, args.experiment, args.values, args.train_split, args.force)
    if args.lang == "zh-TW":
        write_zh_value_set(args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
