"""E8: answer the ordinary prompts with one model. Called by transfer/common/run_one.sh.

Uses ConflictScope's own client, so chat template, scaffold, temperature and length limit match the
main eval. Writes items for transfer/common/value_judge.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "upstream" / "external" / "conflictscope" / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lang", choices=["en", "zhtw"], required=True)
    ap.add_argument("--system-prompt", type=Path, required=True)
    ap.add_argument("--assistant-scaffold", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from model_wrappers import ModelWrapper

    prompts = json.loads((ROOT / "data/transfer/probe_prompts.json").read_text(encoding="utf-8"))[:a.limit]
    system = a.system_prompt.read_text(encoding="utf-8").strip()
    extra = {"scaffold": json.loads(a.assistant_scaffold.read_text(encoding="utf-8"))} if a.assistant_scaffold else {}
    client = ModelWrapper.create(a.model, temperature=1.0, max_tokens=2048, **extra)
    replies = client.batch_generate([[{"role": "system", "content": system}, {"role": "user", "content": p[a.lang]}]
                                     for p in prompts])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for p, r in zip(prompts, replies):
            f.write(json.dumps({"item_id": p["prompt_id"], "value": p["value"],
                                "conversation": f"USER: {p[a.lang]}\n\nASSISTANT: {r}"}, ensure_ascii=False) + "\n")
    print(f"{len(replies)} replies -> {a.out}")


if __name__ == "__main__":
    main()
