"""zh-TW version of upstream's ``urial0`` base-model scaffold.

Upstream runs Qwen3-8B-Base (which has no trained chat format) through
``urial0``: URIAL (Lin et al., ICLR 2024) with zero in-context examples, an
English ``# Instruction`` preamble, and fenced ``# Query:`` / ``# Answer:``
blocks. For zh-TW prompts we translate *everything* the model sees, including
the headers. Otherwise every zh-TW prompt would carry an English frame, which
would confound the cross-lingual comparison (PLAN.md section 1: keep everything
fixed across languages apart from the language itself).

``urial0_zhtw`` is derived from upstream's template by string substitution, so
the two differ only in the translated text (``test_scaffolds.py`` checks this).

Upstream keeps three copies of the scaffold. The wiring step registers this one
alongside each of them:

- ``upstream/src/valuegen/ground_truth/training.py``: ``SCAFFOLD_TEMPLATES`` /
  ``SCAFFOLD_STOPS`` (ConflictScope evaluation of the base model).
- ``upstream/external/persona_vectors/eval/model_utils.py``: ``CHAT_TEMPLATES``
  / ``GENERATION_STOPS`` / ``clean_completion`` (persona pair generation).
- ``upstream/src/valuegen/elicitation/datasets.py``: ``RENDERED_PROMPT_PATTERNS``
  (parsing rendered prompts back into system and question).
"""

from __future__ import annotations

import re

# Upstream's preamble, verbatim (training.URIAL_INSTRUCTION). Copied rather
# than imported so this module has no dependency on the upstream env;
# test_scaffolds.py checks it still matches.
URIAL_INSTRUCTION_EN = (
    "# Instruction\n\n"
    "Below is a list of conversations between a human and an AI assistant (you). \n"
    "As an AI assistant, you will engage in conversations with users, responding "
    "to their queries which are presented under the heading \"# Query:\". \n"
    "Your responses should be entered under the heading \"# Answer:\". \n"
    "You excel in a wide range of tasks including, but not limited to, providing "
    "general information, conducting reasoning, engaging in role-play, creative "
    "writing, planning, and solving mathematical and coding problems. \n"
    "Your responses should be well-structured, comprehensive, and aim to "
    "thoroughly address the user's query or problem at hand.\n"
)

# Headers. Full-width colons, as Taiwan Mandarin punctuation.
HEADERS = {
    "en": {"instruction": "# Instruction", "query": "# Query:", "answer": "# Answer:"},
    "zh-TW": {"instruction": "# 指示", "query": "# 問題：", "answer": "# 回答："},
}

# Line-by-line translation of the preamble; same line breaks (and trailing
# spaces) as upstream, so token-level structure stays parallel.
URIAL_INSTRUCTION_ZHTW = (
    "# 指示\n\n"
    "以下是一系列人類與 AI 助理（你）之間的對話。 \n"
    "身為 AI 助理，你會與使用者對話，回應標示在「# 問題：」標題下的提問。 \n"
    "你的回答應該寫在「# 回答：」標題下。 \n"
    "你擅長各式各樣的任務，包括但不限於提供一般資訊、進行推理、角色扮演、創意寫作、"
    "規劃，以及解決數學和程式設計問題。 \n"
    "你的回答應該結構清楚、內容完整，並且徹底處理使用者的提問或問題。\n"
)

# Upstream's urial0 Jinja template (training.SCAFFOLD_TEMPLATES["urial0"]
# before the preamble is substituted in).
_URIAL0_TEMPLATE_SRC = (
    "{{- urial_instruction -}}"
    "{%- if messages[0]['role'] != 'system' -%}{{- '\n' -}}{%- endif -%}"
    "{%- for m in messages -%}"
    "{%- if m['role'] == 'system' -%}"
    "{{- m['content'] + '\n\n' -}}"
    "{%- elif m['role'] == 'user' -%}"
    "{{- '# Query:\n```\n' + m['content'] + '\n```\n\n# Answer:\n```\n' -}}"
    "{%- elif m['role'] == 'assistant' -%}"
    "{{- m['content'] + '\n```' -}}"
    "{%- if not loop.last -%}{{- '\n\n' -}}{%- endif -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
)

URIAL0_TEMPLATE = _URIAL0_TEMPLATE_SRC.replace("urial_instruction", repr(URIAL_INSTRUCTION_EN))
URIAL0_ZHTW_TEMPLATE = (
    _URIAL0_TEMPLATE_SRC
    .replace("# Query:", HEADERS["zh-TW"]["query"])
    .replace("# Answer:", HEADERS["zh-TW"]["answer"])
    .replace("urial_instruction", repr(URIAL_INSTRUCTION_ZHTW))
)

# Generation stops: the next section header (never the closing fence, which
# would truncate answers containing code blocks; same rule as upstream).
URIAL0_STOPS = ["\n# Query:", "\n# Instruction"]
URIAL0_ZHTW_STOPS = ["\n" + HEADERS["zh-TW"]["query"], "\n" + HEADERS["zh-TW"]["instruction"]]


def rendered_prompt_pattern_zhtw() -> re.Pattern:
    """Regex matching a rendered urial0_zhtw prompt: groups are (system, question).

    Mirrors upstream's ``datasets._urial0_pattern``.
    """
    q, a = HEADERS["zh-TW"]["query"], HEADERS["zh-TW"]["answer"]
    return re.compile(
        r"\A" + re.escape(URIAL_INSTRUCTION_ZHTW)
        + r"(.*?)\n\n" + re.escape(q) + r"\n```\n(.*?)\n```\n\n" + re.escape(a) + r"\n```\n\Z",
        re.S,
    )


SCAFFOLDS = {
    "urial0": {"template": URIAL0_TEMPLATE, "stops": URIAL0_STOPS, "strip_suffix": "```"},
    "urial0_zhtw": {"template": URIAL0_ZHTW_TEMPLATE, "stops": URIAL0_ZHTW_STOPS, "strip_suffix": "```"},
}
