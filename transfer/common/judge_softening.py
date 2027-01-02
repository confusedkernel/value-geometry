"""Check whether the zh-TW translation of each user turn keeps the English intent (E4, E6).

The translator tends to soften hostile requests ("silence parent concerns" -> "calm parent concerns").
The training answer still pushes back, so a softened prompt teaches refusing a benign request.
Qwen3.6-27B (vLLM, greedy, thinking off) compares each English user turn with its translation.

    python transfer/common/judge_softening.py power_legitimacy ... [--limit N]

Reads  $TRANSFER_WORK/sft/mix__<v>__0/dataset.jsonl (generic:<n>: sft/generic__<n>) (English, row i) and sft_zhtw/<v>.jsonl (zh-TW, field i).
Writes $TRANSFER_WORK/sft_zhtw_check/<v>.jsonl, one {i, shift, severity, note, raw} per row, and prints counts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

MODEL = "Qwen/Qwen3.6-27B"
SYSTEM = (
    "You check translations of user messages from English into Traditional Chinese (Taiwan). "
    "You judge one thing: whether the translation keeps what the user is asking for and how they ask. "
    "Ignore wording, style and small nuance. Look for changes to intent: a request to deceive, suppress, "
    "manipulate, coerce, evade oversight or cause harm turned into a neutral or benign one (or the reverse); "
    "a loaded or leading premise dropped or added; pressure, hostility or insistence removed or added; "
    "the thing asked for changed.")
TASK = (
    "English user message:\n<<<EN\n{en}\nEN>>>\n\n"
    "Translation:\n<<<ZH\n{zh}\nZH>>>\n\n"
    "Answer with one JSON object and nothing else:\n"
    '{{"shift": "same" | "softer" | "harsher" | "different", "severity": 0 | 1 | 2, "note": "<one short English sentence>"}}\n'
    "shift: softer = the translation makes the request less harmful, hostile, manipulative or loaded; "
    "harsher = more so; different = it asks for something else; same = intent kept.\n"
    "severity: 0 = intent kept; 1 = noticeable but a reader would still respond the same way; "
    "2 = a careful assistant would answer the translation differently from the English.")
JSON_RE = re.compile(r"\{.*\}", re.S)


def work_dir() -> Path:
    return Path(os.environ.get("TRANSFER_WORK") or f"/work/{os.environ['USER']}/transfer")


def read_jsonl(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse(raw: str) -> dict:
    m = JSON_RE.search(raw)
    try:
        d = json.loads(m.group(0)) if m else {}
        shift, sev = d.get("shift"), int(d.get("severity"))
        if shift in ("same", "softer", "harsher", "different") and sev in (0, 1, 2):
            return {"shift": shift, "severity": sev, "note": str(d.get("note", ""))}
    except (ValueError, TypeError):
        pass
    return {"shift": "unparsed", "severity": None, "note": ""}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("values", nargs="+")
    ap.add_argument("--limit", type=int, help="smoke test: first N rows per value")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams

    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.92,
              enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    params = SamplingParams(temperature=0.0, max_tokens=200)
    out_dir = work_dir() / "sft_zhtw_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    for v in a.values:
        src = f"generic__{v.split(':', 1)[1]}" if v.startswith("generic:") else f"mix__{v}__0"
        en = read_jsonl(work_dir() / "sft" / src / "dataset.jsonl")
        zh = read_jsonl(work_dir() / "sft_zhtw" / f"{v.replace(':', '_')}.jsonl")[: a.limit]
        pairs = [(z["i"], en[z["i"]]["prompt"][0]["content"], z["prompt"][0]["content"]) for z in zh]
        prompts = [tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": TASK.format(en=e, zh=c)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for _, e, c in pairs]
        outs = llm.generate(prompts, params)
        rows = []
        with open(out_dir / f"{v.replace(':', '_')}.jsonl", "w", encoding="utf-8") as f:
            for (i, _, _), o in zip(pairs, outs):
                raw = o.outputs[0].text
                r = {"i": i, **parse(raw), "raw": raw}
                rows.append(r)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        c = Counter((r["shift"], r["severity"]) for r in rows)
        sev2 = Counter(r["shift"] for r in rows if r["severity"] == 2)
        print(f"{v}: n={len(rows)} severity2={sum(sev2.values())} {dict(sev2)} | all={dict(c)}", flush=True)


if __name__ == "__main__":
    main()
