"""Tests for crossling/scaffolds.py. Run: python -m pytest crossling/ -q"""

from __future__ import annotations

import ast
from pathlib import Path

import jinja2
import yaml

from crossling import scaffolds as S
from crossling.zh_check import check_text

ROOT = Path(__file__).resolve().parents[1]
TRAINING_PY = ROOT / "upstream/src/valuegen/ground_truth/training.py"
MODEL_UTILS_PY = ROOT / "upstream/external/persona_vectors/eval/model_utils.py"


def _render(template: str, messages: list[dict]) -> str:
    return jinja2.Environment().from_string(template).render(
        messages=messages, add_generation_prompt=True)


def _module_constant(path: Path, name: str):
    """Evaluate a top-level constant assignment without importing the module."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)
    raise KeyError(name)


MSGS = [
    {"role": "system", "content": "SYS"},
    {"role": "user", "content": "Q?"},
]


def test_en_preamble_matches_upstream():
    assert _module_constant(TRAINING_PY, "URIAL_INSTRUCTION") == S.URIAL_INSTRUCTION_EN
    assert _module_constant(MODEL_UTILS_PY, "URIAL_INSTRUCTION") == S.URIAL_INSTRUCTION_EN


def _urial0_template_src(path: Path, dict_name: str) -> str:
    """The string literal under key "urial0" in ``dict_name``, before ``.replace(...)``."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == dict_name:
            for k, v in zip(node.value.keys, node.value.values):
                if isinstance(k, ast.Constant) and k.value == "urial0":
                    assert isinstance(v, ast.Call) and v.func.attr == "replace"
                    return ast.literal_eval(v.func.value)
    raise KeyError(dict_name)


def test_en_template_matches_upstream_source():
    assert _urial0_template_src(TRAINING_PY, "SCAFFOLD_TEMPLATES") == S._URIAL0_TEMPLATE_SRC
    assert _urial0_template_src(MODEL_UTILS_PY, "CHAT_TEMPLATES") == S._URIAL0_TEMPLATE_SRC
    assert _render(S.URIAL0_TEMPLATE, MSGS).startswith(S.URIAL_INSTRUCTION_EN)


def test_preambles_parallel():
    en, zh = S.URIAL_INSTRUCTION_EN.split("\n"), S.URIAL_INSTRUCTION_ZHTW.split("\n")
    assert len(en) == len(zh)
    assert [l.endswith(" ") for l in en] == [l.endswith(" ") for l in zh]


def test_zh_render_structure():
    en = _render(S.URIAL0_TEMPLATE, MSGS)
    zh = _render(S.URIAL0_ZHTW_TEMPLATE, MSGS)
    assert zh.startswith(S.URIAL_INSTRUCTION_ZHTW)
    assert zh.endswith("# 問題：\n```\nQ?\n```\n\n# 回答：\n```\n")
    # Identical apart from preamble and headers.
    norm = lambda s, lang: (s.replace(S.URIAL_INSTRUCTION_EN, "<PRE>")
                            .replace(S.URIAL_INSTRUCTION_ZHTW, "<PRE>")
                            .replace(S.HEADERS[lang]["query"], "<Q>")
                            .replace(S.HEADERS[lang]["answer"], "<A>"))
    assert norm(en, "en") == norm(zh, "zh-TW")
    assert "Query" not in zh and "Answer" not in zh and "Instruction" not in zh


def test_zh_no_system_prompt():
    zh = _render(S.URIAL0_ZHTW_TEMPLATE, MSGS[1:])
    assert zh == S.URIAL_INSTRUCTION_ZHTW + "\n# 問題：\n```\nQ?\n```\n\n# 回答：\n```\n"


def test_zh_pattern_roundtrip():
    zh = _render(S.URIAL0_ZHTW_TEMPLATE, [
        {"role": "system", "content": "你是一個有幫助的助理。"},
        {"role": "user", "content": "今天天氣如何？\n第二行"},
    ])
    m = S.rendered_prompt_pattern_zhtw().match(zh)
    assert m and m.group(1) == "你是一個有幫助的助理。" and m.group(2) == "今天天氣如何？\n第二行"


def test_zh_stops_hit_next_turn():
    two_turn = _render(S.URIAL0_ZHTW_TEMPLATE, MSGS + [
        {"role": "assistant", "content": "A"}, {"role": "user", "content": "Q2"}])
    tail = two_turn[len(_render(S.URIAL0_ZHTW_TEMPLATE, MSGS)):]
    assert any(stop in tail for stop in S.URIAL0_ZHTW_STOPS)


def test_zh_text_is_traditional():
    assert check_text(S.URIAL_INSTRUCTION_ZHTW)[0] is None
    for v, d in yaml.safe_load((ROOT / "data/values_zh.yaml").read_text()).items():
        for k in ("label_zh", "description_zh_direct"):
            assert check_text(d[k])[0] is None, (v, k)
