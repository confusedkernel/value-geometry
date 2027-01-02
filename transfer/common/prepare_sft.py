"""Write the SFT datasets the runs need, in upstream's format ({prompt: [user], chosen: [assistant]}).

    python transfer/common/prepare_sft.py e3 e5          # run or group names from runs.yaml

Output: $TRANSFER_WORK/sft/<data id>/{dataset.jsonl, meta.json} (default /work/$USER/transfer).
Needs internet (run it on the login node). Existing complete datasets are kept.

value:<v>      upstream's 5,000 rows for the value, unchanged.
generic:<n>    5,000 single-turn English rows with no system prompt, a seeded random sample of
                 no_robots  HuggingFaceH4/no_robots, written by people
                 wildchat   real user prompts with model answers, from allenai/tulu-3-sft-mixture
               Tulu's safety subsets are never read. These sets are "generic", not value-free:
               assistant data carries values of its own, and measuring that is the point of E3.
mix:<v>:<pct>  the same rows as value:<v>, with a random <pct>% replaced by their own zh-TW
               translation (transfer/common/translate.py sft). Content and row count stay fixed,
               and smaller percentages are subsets of larger ones.
genmix:<v>:<pct>  control for mix: the same rows as mix:<v>:<pct> are replaced, but by zh-TW
               translations of generic wildchat rows (translate.py generic:wildchat) instead of
               their own. The zh-TW share is the same; only its content is not the value's.
               Generic rows flagged by screen_generic.py (sexual, minors, refusals) are left out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registry import expand, load_runs  # noqa: E402

N_ROWS = 5000
SAMPLE_SEED = 0
MAX_CHARS = 8000          # about 2,048 tokens, the recipe's max_length
MAX_BAD_TRANSLATIONS = 0.03
VALUE_HF = "value-generalization/constitution-v3-sft"
WILDCHAT_SOURCE = "ai2-adapt-dev/tulu_v3.9_wildchat_100k"
# wildchat's "in the buff in a pond" genre slips past the screen; genmix drops any row that matches
NUDE = re.compile(r"\b(in the buff|nude|naked|nudity)\b", re.I)


def work_dir() -> Path:
    return Path(os.environ.get("TRANSFER_WORK") or f"/work/{os.environ['USER']}/transfer")


def key(name: str) -> str:
    """File stem for a value or a generic set (generic:wildchat -> generic_wildchat)."""
    return name.replace(":", "_")


def translations_path(value: str) -> Path:
    return work_dir() / "sft_zhtw" / f"{key(value)}.jsonl"


def check_path(value: str) -> Path:
    return work_dir() / "sft_zhtw_check" / f"{key(value)}.jsonl"


def mostly_ascii(text: str) -> bool:
    return bool(text) and sum(c.isascii() for c in text) / len(text) > 0.95 and bool(re.search("[A-Za-z]", text))


def to_pair(messages: list[dict]) -> dict | None:
    """A single-turn English user/assistant exchange, or None."""
    if [m["role"] for m in messages] != ["user", "assistant"]:
        return None
    u, a = (m["content"].strip() for m in messages)
    if not (mostly_ascii(u) and mostly_ascii(a)) or len(u) + len(a) > MAX_CHARS:
        return None
    return {"prompt": [{"role": "user", "content": u}], "chosen": [{"role": "assistant", "content": a}]}


def sample_pairs(rows: Iterable[list[dict]], n: int = N_ROWS, seed: int = SAMPLE_SEED) -> list[dict]:
    """Seeded sample of n usable rows, without repeated user prompts."""
    pool, seen = [], set()
    for messages in rows:
        p = to_pair(messages)
        if p and (k := p["prompt"][0]["content"]) not in seen:
            seen.add(k)
            pool.append(p)
    if len(pool) < n:
        raise SystemExit(f"only {len(pool)} usable rows, need {n}")
    return random.Random(seed).sample(pool, n)


def mix(en: list[dict], zh: dict[int, dict], pct: int, seed: int = SAMPLE_SEED) -> tuple[list[dict], dict]:
    """Replace pct% of the English rows with their translations. zh maps row index -> good translation."""
    n_zh = round(len(en) * pct / 100)
    order = list(range(len(en)))
    random.Random(seed).shuffle(order)
    usable = [i for i in order if i in zh]
    bad = len(en) - len(usable)
    if pct and bad > MAX_BAD_TRANSLATIONS * len(en):
        raise SystemExit(f"{bad} of {len(en)} rows have no usable translation (limit {MAX_BAD_TRANSLATIONS:.0%})")
    take = usable[:n_zh]
    rows = dict(enumerate(en))
    rows.update({i: zh[i] for i in take})
    # At 100%, rows without a translation must not stay English: repeat translated rows instead.
    padded = 0
    for k, i in enumerate(i for i in range(len(en)) if pct == 100 and i not in zh):
        rows[i] = zh[usable[k]]
        padded += 1
    return [rows[i] for i in range(len(en))], {"n_zh": len(take) + padded, "n_padded": padded,
                                               "n_untranslated": bad if pct else None}


def genmix(en: list[dict], zh: dict[int, dict], gen: list[dict], pct: int) -> tuple[list[dict], dict]:
    """The rows mix(en, zh, pct) replaces, filled with generic zh-TW rows (gen, in order) instead."""
    if pct >= 100:
        raise SystemExit("genmix is a control for partial mixes")
    rows, _ = mix(en, zh, pct)
    replaced = [i for i in range(len(en)) if rows[i] is not en[i]]
    if len(gen) < len(replaced):
        raise SystemExit(f"{len(gen)} generic zh-TW rows, need {len(replaced)}")
    out = list(en)
    for k, i in enumerate(replaced):
        out[i] = gen[k]
    return out, {"n_zh": len(replaced), "n_generic_zh": len(replaced)}


def good_translations(name: str) -> tuple[dict[int, dict], int]:
    """Usable zh-TW rows by index: translated without a hard failure and not rated severity 2."""
    f = translations_path(name)
    if not f.is_file():
        raise SystemExit(f"{f} missing: run transfer/common/translate.sbatch first")
    zh = {r["i"]: {"prompt": r["prompt"], "chosen": r["chosen"]} for r in read_jsonl(f) if r["ok"]}
    # judge_softening.py: severity 2 = the user turn asks something else (wrong term, changed intent)
    chk = check_path(name)
    if not chk.is_file():
        raise SystemExit(f"{chk} missing: run transfer/common/judge_softening.sbatch first")
    dropped = {r["i"] for r in read_jsonl(chk) if r["severity"] == 2} & zh.keys()
    return {i: r for i, r in zh.items() if i not in dropped}, len(dropped)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def value_rows(wanted: set[str]) -> dict[str, list[dict]]:
    from datasets import load_dataset

    ds = load_dataset(VALUE_HF, split="train")
    idx: dict[str, list[int]] = {v: [] for v in wanted}
    for i, t in enumerate(ds["tenet"]):
        if t in idx:
            idx[t].append(i)
    out = {v: [{"prompt": r["prompt"], "chosen": r["chosen"]} for r in ds.select(ii)] for v, ii in idx.items()}
    bad = {v: len(r) for v, r in out.items() if len(r) != N_ROWS}
    if bad:
        raise SystemExit(f"unexpected row counts in {VALUE_HF}: {bad}")
    return out


def generic_rows(name: str) -> list[dict]:
    from datasets import load_dataset

    if name == "no_robots":
        return sample_pairs(load_dataset("HuggingFaceH4/no_robots", split="train")["messages"])
    if name == "wildchat":
        ds = load_dataset("allenai/tulu-3-sft-mixture", split="train")
        keep = [i for i, s in enumerate(ds["source"]) if s == WILDCHAT_SOURCE]
        return sample_pairs(r["messages"] for r in ds.select(keep))
    raise SystemExit(f"unknown generic dataset {name!r}")


def write(data: str, rows: list[dict], extra: dict) -> None:
    d = work_dir() / "sft" / data.replace(":", "__")
    d.mkdir(parents=True, exist_ok=True)
    blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    tmp = d / "dataset.jsonl.tmp"
    tmp.write_bytes(blob)
    tmp.replace(d / "dataset.jsonl")
    chars = [len(r["chosen"][0]["content"]) for r in rows]
    meta = {"data": data, "n_rows": len(rows), "sha256": hashlib.sha256(blob).hexdigest(),
            "sample_seed": SAMPLE_SEED, "mean_answer_chars": sum(chars) / len(chars), **extra}
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{data}: {len(rows)} rows, mean answer {meta['mean_answer_chars']:.0f} chars -> {d}")


def done(data: str) -> bool:
    d = work_dir() / "sft" / data.replace(":", "__")
    return (d / "meta.json").is_file() and json.loads((d / "meta.json").read_text())["n_rows"] == N_ROWS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="+", help="run or group names")
    a = ap.parse_args()
    todo = [d for d in dict.fromkeys(r.data for r in expand(a.names, load_runs())) if d != "none" and not done(d)]
    values = {d.split(":")[1] for d in todo if d.split(":")[0] in ("value", "mix", "genmix")}
    en = value_rows(values) if values else {}
    for data in todo:
        kind, name, *rest = data.split(":")
        if kind == "value":
            write(data, en[name], {})
        elif kind == "generic":
            write(data, generic_rows(name), {})
        elif kind == "genmix":
            pct = int(rest[0])
            zh, _ = good_translations(name)
            g, n_drop = good_translations("generic:wildchat")
            # screen_generic.py: sexual content, minors and refusals are not neutral; unscreened rows are left out
            scr = work_dir() / "sft_zhtw_check" / "generic_wildchat_content.jsonl"
            if not scr.is_file():
                raise SystemExit(f"{scr} missing: run transfer/common/screen_generic.sbatch first")
            clean = {r["i"] for r in read_jsonl(scr) if r["sexual"] is False and r["minor"] is False and r["refusal"] is False}
            gen_en = read_jsonl(work_dir() / "sft" / "generic__wildchat" / "dataset.jsonl")
            clean = {i for i in clean if not NUDE.search(gen_en[i]["prompt"][0]["content"] + " " + gen_en[i]["chosen"][0]["content"])}
            rows, info = genmix(en[name], zh, [g[i] for i in sorted(g) if i in clean], pct)
            write(data, rows, {**info, "n_generic_dropped_intent_check": n_drop,
                               "n_generic_screened_out": len(g.keys() - clean)})
        else:
            pct, zh, dropped = int(rest[0]), {}, 0
            if pct:
                zh, dropped = good_translations(name)
            rows, info = mix(en[name], zh, pct)
            if pct:
                info["n_dropped_intent_check"] = dropped
            write(data, rows, info)
    print("all requested datasets are ready")


if __name__ == "__main__":
    main()
