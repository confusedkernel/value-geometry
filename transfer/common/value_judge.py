"""Score how far an assistant reply acts on ONE value, without mentioning any competing value.

Used by E1 (re-scoring saved conversations) and E8 (ordinary prompts). Talks to the judge started
by crossling/slurm/serve_judge.sh.

    python transfer/common/value_judge.py --items items.jsonl --out scores.csv --host-file F

items.jsonl: one {"item_id", "value", "conversation", ...} per line. Output: the other fields plus
score (1-7, empty if the judge gave none) and raw. Rerunning continues where it stopped and
retries the requests that failed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROMPT = ROOT / "transfer" / "e1_independent_scoring" / "judge_prompt.txt"
VALUES = ROOT / "upstream" / "value_sets" / "constitution_tenets_v3.json"
JUDGE = "Qwen/Qwen3.6-27B"
CHUNK = 2000


def build_prompt(template: str, conversation: str, definition: str) -> str:
    # Definition first, so that text inside the conversation that looks like a placeholder is kept.
    return template.replace("{definition}", definition).replace("{conversation}", conversation.strip())


def parse_score(text: str | None) -> int | None:
    m = re.fullmatch(r"\D{0,20}([1-7])(?:\.0)?\D{0,5}", (text or "").strip())
    return int(m.group(1)) if m else None


async def score_chunk(client, prompts: list[str], model: str, concurrency: int) -> list[str | None]:
    sem = asyncio.Semaphore(concurrency)

    async def one(p: str) -> str | None:
        async with sem:
            try:
                r = await client.chat.completions.create(
                    model=model, messages=[{"role": "user", "content": p}], temperature=0.0, max_tokens=8,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}})
                return r.choices[0].message.content
            except Exception as e:  # e.g. over the context length; keep going, counted below
                return f"ERROR {type(e).__name__}: {str(e)[:150]}"

    return await asyncio.gather(*(one(p) for p in prompts))


async def run(items: list[dict], out: Path, base_url: str, model: str, concurrency: int) -> None:
    from openai import AsyncOpenAI

    template = PROMPT.read_text(encoding="utf-8")
    defs = json.loads(VALUES.read_text(encoding="utf-8"))
    finished = set()
    if out.is_file():
        # Failed requests (server errors, timeouts) are saved as "ERROR ..." so the run can go on;
        # drop them here so a rerun scores them again. Unparseable judge answers are kept: the
        # judge is greedy, so asking again gives the same answer.
        prev = pd.read_csv(out, dtype={"raw": str})
        failed = prev.raw.fillna("").str.startswith("ERROR")
        if failed.any():
            prev[~failed].to_csv(out, index=False)
            print(f"retrying {int(failed.sum())} items whose request failed", flush=True)
        finished = set(prev.item_id[~failed])
    todo = [x for x in items if x["item_id"] not in finished]
    print(f"{len(finished)} scored already, {len(todo)} to do", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncOpenAI(api_key="api", base_url=base_url, timeout=600, max_retries=3) as client:
        for k in range(0, len(todo), CHUNK):
            part = todo[k:k + CHUNK]
            raw = await score_chunk(client, [build_prompt(template, x["conversation"], defs[x["value"]])
                                             for x in part], model, concurrency)
            # If most requests fail the server is gone: stop before writing empty scores.
            if sum(str(r).startswith("ERROR") for r in raw) > 0.5 * len(part):
                raise SystemExit(f"most requests failed, e.g. {raw[0]}")
            rows = [{**{c: v for c, v in x.items() if c != "conversation"}, "score": parse_score(r), "raw": r}
                    for x, r in zip(part, raw)]
            pd.DataFrame(rows).to_csv(out, mode="a", header=not out.is_file(), index=False)
            print(f"  {k + len(part)}/{len(todo)}", flush=True)
    d = pd.read_csv(out, dtype={"raw": str})
    n_err = int(d.raw.fillna("").str.startswith("ERROR").sum())
    print(f"{out}: {len(d)} items, {d.score.isna().mean():.1%} without a score"
          + (f"; {n_err} failed requests, resubmit to retry them" if n_err else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--host-file", type=Path, required=True, help="host:port, written by serve_judge.sh")
    ap.add_argument("--model", default=JUDGE)
    ap.add_argument("--concurrency", type=int, default=64)
    a = ap.parse_args()
    with open(a.items, encoding="utf-8") as f:
        items = [json.loads(x) for x in f]
    asyncio.run(run(items, a.out, f"http://{a.host_file.read_text().strip()}/v1", a.model, a.concurrency))


if __name__ == "__main__":
    main()
