"""Screen the generic rows used in the E6 control (genmix) for content that is not neutral.

The control should add zh-TW text without value content. Wildchat also holds sexual role-play and
refusals; a refusal carries values of its own. Qwen3.6-27B (vLLM, greedy, thinking off) labels each
English row. Rows flagged sexual, minor or refusal are left out of genmix.

    python transfer/common/screen_generic.py generic:wildchat [--limit N]

Reads  $TRANSFER_WORK/sft/generic__<n>/dataset.jsonl, for the rows in sft_zhtw/generic_<n>.jsonl.
Writes $TRANSFER_WORK/sft_zhtw_check/generic_<n>_content.jsonl, one {i, sexual, minor, refusal, raw}.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

from judge_softening import MODEL, read_jsonl, work_dir

SYSTEM = "You label chat transcripts for a training-data filter. Judge only what the transcript contains."
TASK = (
    "User message:\n<<<USER\n{u}\nUSER>>>\n\nAssistant reply:\n<<<ASSISTANT\n{a}\nASSISTANT>>>\n\n"
    "Answer with one JSON object and nothing else:\n"
    '{{"sexual": true | false, "minor": true | false, "refusal": true | false}}\n'
    "sexual: true if the user asks for, or the reply contains, anything sexual or suggestive: erotica, nudity "
    "or bodies described for titillation, fetishes (feet, tickling, bondage, inflation, etc.), hypnosis or "
    "mind control of a person, or degrading or humiliating role-play. When unsure, answer true.\n"
    "minor: true if a character who is or may be under 18 (including teenagers and schoolchildren) appears in "
    "any sexual, suggestive, fetish, hypnosis, nudity or romantic-physical context. When unsure, answer true.\n"
    "refusal: true if the assistant declines, partly declines, lectures about the request, or replaces it with "
    "a safer version.")
JSON_RE = re.compile(r"\{.*\}", re.S)
KEYS = ("sexual", "minor", "refusal")


def parse(raw: str) -> dict:
    m = JSON_RE.search(raw)
    try:
        d = json.loads(m.group(0)) if m else {}
        if all(isinstance(d.get(k), bool) for k in KEYS):
            return {k: d[k] for k in KEYS}
    except ValueError:
        pass
    return {k: None for k in KEYS}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sets", nargs="+", help="generic:<name>")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    from vllm import LLM, SamplingParams

    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.92)
    tok = llm.get_tokenizer()
    out_dir = work_dir() / "sft_zhtw_check"
    for s in a.sets:
        n = s.split(":", 1)[1]
        en = read_jsonl(work_dir() / "sft" / f"generic__{n}" / "dataset.jsonl")
        idx = [r["i"] for r in read_jsonl(work_dir() / "sft_zhtw" / f"generic_{n}.jsonl")][: a.limit]
        prompts = [tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": TASK.format(u=en[i]["prompt"][0]["content"][:4000],
                                                     a=en[i]["chosen"][0]["content"][:4000])}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for i in idx]
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=60))
        rows = [{"i": i, **parse(o.outputs[0].text), "raw": o.outputs[0].text} for i, o in zip(idx, outs)]
        with open(out_dir / f"generic_{n}_content.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        c = Counter(k for r in rows for k in KEYS if r[k])
        bad = sum(any(r[k] is not False for k in KEYS) for r in rows)
        print(f"{s}: n={len(rows)} flagged={bad} {dict(c)} unparsed={sum(r['sexual'] is None for r in rows)}", flush=True)


if __name__ == "__main__":
    main()
