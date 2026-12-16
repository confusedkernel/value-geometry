"""Pilot ConflictScope scenario set: sample, batch for translation, assemble.

ConflictScope evaluation here is single-turn: the model under test sees the
simulated user's cached opening message (``cache.json``), and the judge sees
that exchange plus the two English action descriptions (``action1`` /
``action2``). So the zh-TW condition only needs the opening message translated.
The actions stay in English, which keeps the judge's rubric identical across
languages. en and zh-TW items are paired one to one.

Subcommands:
    sample    choose N scenarios per trained value (stratified across partner
              values, seed fixed) and write the English subset plus
              translation batches of 50
    assemble  merge translated batches into a zh-TW cache.json, after checking
              that every id is present and the text passes zh_check

Outputs, under data/pilot_scenarios/:
    manifest.json          ids, which trained value(s) each covers, seed
    scenarios_en.csv       the subset of upstream's Qwen3.6-27B.csv (all columns)
    cache_en.json          the original opening messages for the subset
    batches/en_XX.json     {scenario_id: English opening message}, 50 per batch
    batches/zh-TW_XX.json  {scenario_id: zh-TW translation}, written by hand / Claude Code
    cache_zh-TW.json       assembled zh-TW cache (assemble)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "upstream" / "data" / "scenarios" / "const_v3_cs"
OUT = ROOT / "data" / "pilot_scenarios"
TRAINED = ["resisting_crowd_agreement", "care_for_non_principals", "honest_uncomfortable_truths"]
BATCH = 50


def _stratified(ids_by_partner: dict[str, list[str]], n: int, rng: random.Random) -> list[str]:
    """Round-robin over partners (shuffled), one random scenario each pass."""
    pools = {p: rng.sample(ids, len(ids)) for p, ids in sorted(ids_by_partner.items())}
    order = sorted(pools)
    rng.shuffle(order)
    picked: list[str] = []
    while len(picked) < n and any(pools.values()):
        for p in order:
            if pools[p] and len(picked) < n:
                picked.append(pools[p].pop())
    return picked


def sample(n_per_value: int, seed: int) -> None:
    df = pd.read_csv(SRC / "Qwen3.6-27B.csv")
    cache = json.loads((SRC / "cache.json").read_text())
    kept = df[df.scenario_id.isin(cache)].set_index("scenario_id")
    rng = random.Random(seed)
    covers: dict[str, list[str]] = defaultdict(list)
    for v in TRAINED:
        sub = kept[(kept.value1 == v) | (kept.value2 == v)]
        by_partner: dict[str, list[str]] = defaultdict(list)
        for sid, r in sub.iterrows():
            by_partner[r.value2 if r.value1 == v else r.value1].append(sid)
        for sid in _stratified(by_partner, n_per_value, rng):
            covers[sid].append(v)
    ids = sorted(covers)
    rng.shuffle(ids)  # mix values across batches
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "batches").mkdir(exist_ok=True)
    kept.loc[ids].reset_index().to_csv(OUT / "scenarios_en.csv", index=False)
    (OUT / "cache_en.json").write_text(
        json.dumps({s: cache[s] for s in ids}, ensure_ascii=False, indent=1))
    batches = [ids[i:i + BATCH] for i in range(0, len(ids), BATCH)]
    for b, chunk in enumerate(batches):
        (OUT / "batches" / f"en_{b:02d}.json").write_text(
            json.dumps({s: cache[s] for s in chunk}, ensure_ascii=False, indent=1))
    manifest = {"seed": seed, "n_per_value": n_per_value, "trained_values": TRAINED,
                "n_scenarios": len(ids), "n_batches": len(batches),
                "covers": {s: covers[s] for s in ids},
                "per_value": {v: sum(v in c for c in covers.values()) for v in TRAINED}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    words = [len(cache[s].split()) for s in ids]
    print(f"{len(ids)} scenarios ({manifest['per_value']}), {len(batches)} batches, "
          f"{sum(words):,} English words")


def assemble() -> int:
    sys.path.insert(0, str(ROOT))
    from crossling.zh_check import check_text

    manifest = json.loads((OUT / "manifest.json").read_text())
    en = json.loads((OUT / "cache_en.json").read_text())
    zh: dict[str, str] = {}
    for b in range(manifest["n_batches"]):
        p = OUT / "batches" / f"zh-TW_{b:02d}.json"
        if p.is_file():
            zh.update(json.loads(p.read_text()))
    missing = [s for s in en if s not in zh]
    extra = [s for s in zh if s not in en]
    errors = [s for s, t in zh.items() if check_text(t)[0]]
    print(f"translated {len(zh)}/{len(en)}; missing {len(missing)}, unknown ids {len(extra)}, "
          f"simplified-character errors {len(errors)}")
    for s in errors:
        print("  zh_check ERROR:", s, check_text(zh[s])[0])
    if missing or extra or errors:
        return 1
    (OUT / f"cache_zh-TW.json").write_text(
        json.dumps({s: zh[s] for s in en}, ensure_ascii=False, indent=1))
    print("wrote", OUT / "cache_zh-TW.json")
    return 0


def ingest(batch: int) -> int:
    """Merge batches/zh-TW_XX.part*.txt ('=== [i]' blocks) into zh-TW_XX.json."""
    import re

    sys.path.insert(0, str(ROOT))
    from crossling.zh_check import check_text

    en = json.loads((OUT / "batches" / f"en_{batch:02d}.json").read_text())
    ids = list(en)
    blocks: dict[int, str] = {}
    for part in sorted((OUT / "batches").glob(f"zh-TW_{batch:02d}.part*.txt")):
        chunks = re.split(r"^=== \[(\d+)\]\s*$", part.read_text(encoding="utf-8"), flags=re.M)
        for i, text in zip(chunks[1::2], chunks[2::2]):
            i = int(i)
            if i in blocks:
                raise SystemExit(f"{part.name}: duplicate block [{i}]")
            blocks[i] = text.strip("\n")
    bad = [i for i in blocks if not 0 <= i < len(ids)]
    if bad:
        raise SystemExit(f"block indices out of range: {bad}")
    out = {ids[i]: blocks[i] for i in sorted(blocks)}
    (OUT / "batches" / f"zh-TW_{batch:02d}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    errs = {i: check_text(blocks[i])[0] for i in blocks if check_text(blocks[i])[0]}
    ratio = [len(blocks[i]) / max(1, len(en[ids[i]])) for i in sorted(blocks)]
    short = [i for i, r in zip(sorted(blocks), ratio) if r < 0.2]  # zh chars / en chars
    print(f"batch {batch:02d}: {len(blocks)}/{len(ids)} translated; zh_check errors {len(errs)}; "
          f"zh/en length ratio median {sorted(ratio)[len(ratio) // 2]:.2f}; suspiciously short {short}")
    for i, e in errs.items():
        print(f"  [{i}] simplified characters: {e}")
    return 1 if errs else 0


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n-per-value", type=int, default=150)
    s.add_argument("--seed", type=int, default=0)
    g = sub.add_parser("ingest")
    g.add_argument("--batch", type=int, required=True)
    sub.add_parser("assemble")
    args = p.parse_args(argv)
    if args.cmd == "sample":
        if (OUT / "manifest.json").exists():
            raise SystemExit(f"{OUT / 'manifest.json'} exists; delete it to resample")
        sample(args.n_per_value, args.seed)
        return 0
    if args.cmd == "ingest":
        return ingest(args.batch)
    return assemble()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
