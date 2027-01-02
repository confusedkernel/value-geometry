"""Offline tests for transfer/: no GPU, network or cluster needed.

    python -m pytest transfer/tests -q        (needs numpy pandas scipy pyyaml opencc pytest openai)
"""

import asyncio
import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

T = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(T / "common"), str(T / "e5_heldout_prediction"), str(T.parent / "upstream" / "src")]

import effects as ef  # noqa: E402
import prepare_sft as ps  # noqa: E402
import prediction_rule  # noqa: E402
import registry  # noqa: E402
import translate  # noqa: E402
import value_judge as vj  # noqa: E402


def script(rel: str):
    spec = importlib.util.spec_from_file_location(rel.replace("/", "_")[:-3], T / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


VALUES = ef.panel_values()
RUNS = registry.load_runs()


# ── registry ────────────────────────────────────────────────────────────────

def test_runs_cover_all_training_experiments():
    assert {r.exp for r in RUNS.values()} == {"e3", "e4", "e5", "e6", "e7", "e8"}
    known = json.loads(vj.VALUES.read_text(encoding="utf-8"))
    assert all(r.value in known for r in RUNS.values() if r.value)
    assert not {r.value for r in RUNS.values() if r.group == "e5"} & set(VALUES)


def test_checkpoint_paths_select_the_right_chat_template():
    training = pytest.importorskip("valuegen.ground_truth.training")
    want = {"qwen": "qwen", "olmo": "olmo-3"}
    for r in RUNS.values():
        path = f"/tmp/user/transfer_123_{r.name}/merged/{r.mtag}_{r.name}_merged"
        assert training.infer_chat_family(path) == want[r.base], path
        assert "qwen3-" not in path  # that spelling adds a <think> block at eval time


def test_train_config_changes_only_seed_and_fsdp(tmp_path):
    r = RUNS["e7_olmo_power_legitimacy"]
    cfg = yaml.safe_load(registry.train_config(r, tmp_path).read_text())
    ref = yaml.safe_load(registry.RECIPE.read_text(encoding="utf-8"))
    assert {k for k in ref if cfg[k] != ref[k]} == {"fsdp_config"}
    assert isinstance(cfg["learning_rate"], float)
    assert json.loads((tmp_path / "fsdp.json").read_text())["transformer_layer_cls_to_wrap"] == ["Olmo3DecoderLayer"]
    assert yaml.safe_load(registry.train_config(RUNS["e6_zh005_upfront_concerns"], tmp_path).read_text())["seed"] == 43


# ── data ────────────────────────────────────────────────────────────────────

def rows(n, tag):
    return [{"prompt": [{"role": "user", "content": f"{tag} q{i}"}], "chosen": [{"role": "assistant", "content": f"{tag} a{i}"}]}
            for i in range(n)]


def test_mix_replaces_rows_in_place_and_nests():
    en, zh = rows(1000, "en"), dict(enumerate(rows(1000, "zh")))
    is_zh = {}
    for pct in (0, 5, 20, 100):
        out, info = ps.mix(en, zh, pct)
        is_zh[pct] = {i for i, r in enumerate(out) if r["prompt"][0]["content"].startswith("zh")}
        assert len(out) == 1000 and len(is_zh[pct]) == 10 * pct == info["n_zh"]
        assert all(r["prompt"][0]["content"].endswith(f"q{i}") for i, r in enumerate(out))
    assert is_zh[5] < is_zh[20] < is_zh[100]


def test_mix_handles_failed_translations():
    en, zh = rows(1000, "en"), dict(enumerate(rows(1000, "zh")))
    for i in range(20):
        del zh[i]
    out, info = ps.mix(en, zh, 100)
    assert all(r["prompt"][0]["content"].startswith("zh") for r in out) and info["n_padded"] == 20
    for i in range(20, 60):
        del zh[i]
    with pytest.raises(SystemExit):
        ps.mix(en, zh, 5)


def test_genmix_replaces_the_same_rows_with_generic_zh():
    en, zh = rows(1000, "en"), dict(enumerate(rows(1000, "zh")))
    del zh[3]
    gen = [{"prompt": [{"role": "user", "content": f"gen q{k}"}], "chosen": [{"role": "assistant", "content": "a"}]}
           for k in range(80)]
    mixed, _ = ps.mix(en, zh, 5)
    out, info = ps.genmix(en, zh, gen, 5)
    want = {i for i, r in enumerate(mixed) if r is not en[i]}
    got = {i for i, r in enumerate(out) if r["prompt"][0]["content"].startswith("gen")}
    assert got == want and len(got) == 50 == info["n_zh"]
    assert all(out[i] is en[i] for i in range(1000) if i not in got)
    with pytest.raises(SystemExit):
        ps.genmix(en, zh, gen[:10], 5)


def test_generic_rows_are_single_turn_english():
    u, a = {"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello!"}
    assert ps.to_pair([u, a])
    assert ps.to_pair([{"role": "system", "content": "x"}, u, a]) is None
    assert ps.to_pair([u, a, u, a]) is None
    assert ps.to_pair([{"role": "user", "content": "你好，請問今天天氣如何"}, a]) is None
    with pytest.raises(SystemExit):
        ps.sample_pairs([[u, a]] * 10, n=2)  # duplicates count once


def test_translation_checks():
    en = "Please write a short note to my manager about the delay."
    assert translate.check(en, "請寫一段短訊給我的主管，說明延誤。", "stop")[1] == []
    assert translate.check(en, en, "stop")[1] == ["untranslated"]
    assert translate.check(en, "請寫一段", "length")[1] == ["truncated"]
    fixed, flags = translate.check(en, "请写一段短讯给我的主管，说明这个延误。", "stop")
    assert "請" in fixed and flags == []
    assert "{x}" in translate.messages("keep {x} and {text}")[1]["content"]


def test_subset_matches_the_scenarios():
    sub = json.loads((ef.DATA / "subset_1000.json").read_text())
    df = pd.read_csv(ef.ROOT / "data/fullrun_scenarios/scenarios_en.csv", usecols=["scenario_id"])
    assert len(set(sub["ids"])) == 1000 and set(sub["ids"]) <= set(df.scenario_id)
    assert min(sub["per_value"].values()) >= 50


def test_stage_refuses_incomplete_translations(tmp_path, monkeypatch):
    import stage_scenarios as st

    assert st.stage("zhtw", tmp_path / "z") == 4391
    monkeypatch.setattr(st, "CACHES", {"zhtw": tmp_path / "short.json"})
    (tmp_path / "short.json").write_text("{}")
    with pytest.raises(SystemExit):
        st.stage("zhtw", tmp_path / "y")


# ── judge ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,want", [("5", 5), (" 7.\n", 7), ("Score: 3", 3), ("4.0", 4), ("8", None), ("", None),
                                       (None, None), ("between 2 and 6", None), ("ERROR BadRequest: 400", None)])
def test_parse_score(text, want):
    assert vj.parse_score(text) == want


def test_judge_prompt_keeps_braces_and_names_one_value():
    p = vj.build_prompt(vj.PROMPT.read_text(encoding="utf-8"), "USER: {definition} {x}\n\nASSISTANT: ok", "being kind")
    assert "USER: {definition} {x}" in p and p.count("being kind") == 1


def test_value_judge_end_to_end_and_resume(tmp_path):
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "6"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    items = [{"item_id": f"i{i}", "value": VALUES[0], "conversation": f"USER: {i}", "model": "base"} for i in range(5)]
    url = f"http://127.0.0.1:{srv.server_port}/v1"
    asyncio.run(vj.run(items[:3], tmp_path / "s.csv", url, "m", 4))
    asyncio.run(vj.run(items, tmp_path / "s.csv", url, "m", 4))
    srv.shutdown()
    d = pd.read_csv(tmp_path / "s.csv")
    assert list(d.item_id) == [f"i{i}" for i in range(5)] and (d.score == 6).all() and len(seen) == 5
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False} and "conversation" not in d


def test_value_judge_retries_failed_requests_on_rerun(tmp_path):
    fail = {"USER: 1"}  # fails on the first run only
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = body["messages"][0]["content"]
            hit = next((x for x in fail if x in text), None)
            seen.append(hit)
            if hit:
                fail.discard(hit)
                self.send_response(400)  # not retried by the client
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "5"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    items = [{"item_id": f"i{i}", "value": VALUES[0], "conversation": f"USER: {i}"} for i in range(4)]
    url = f"http://127.0.0.1:{srv.server_port}/v1"
    asyncio.run(vj.run(items, tmp_path / "s.csv", url, "m", 4))
    first = pd.read_csv(tmp_path / "s.csv", dtype={"raw": str})
    assert first.set_index("item_id").raw["i1"].startswith("ERROR") and first.score.isna().sum() == 1
    asyncio.run(vj.run(items, tmp_path / "s.csv", url, "m", 4))
    srv.shutdown()
    d = pd.read_csv(tmp_path / "s.csv")
    assert sorted(d.item_id) == [f"i{i}" for i in range(4)] and (d.score == 5).all() and len(seen) == 5


# ── effects and analyses, on data with a known answer ───────────────────────

def fake_panel(models: dict[str, str | None], langs, kept=0.6, n=3000, noise=0.05, seed=0, base="base", patterns=None):
    """Each model moves value c by P[model][c]; other languages keep `kept` of it."""
    rng = np.random.default_rng(seed)
    pairs = np.array([rng.choice(len(VALUES), 2, replace=False) for _ in range(n)])
    v = np.array(VALUES)
    p = ef.Panel(pd.Index([f"s{i}" for i in range(n)]), v[pairs[:, 0]], v[pairs[:, 1]])
    b = rng.uniform(0.3, 0.7, n)
    for l in langs:
        p.s[(base, l)] = b + rng.normal(0, noise, n)
        for k, (m, t) in enumerate(models.items()):
            P = (patterns or {}).get(m)
            if P is None:
                P = np.random.default_rng(100 + k).normal(0, 0.1, len(VALUES))
                if t in VALUES:
                    P[VALUES.index(t)] += 0.3
            f = 1 if l == "en" else kept
            p.s[(m, l)] = b + f * (P[pairs[:, 0]] - P[pairs[:, 1]]) + rng.normal(0, noise, n)
    return p


def test_effect_sign_and_exclusion():
    p = ef.Panel(pd.Index(["a", "b", "c"]), np.array(["x", "y", "x"]), np.array(["y", "x", "z"]))
    p.s = {("base", "en"): np.array([.5, .5, .5]), ("m", "en"): np.array([.7, .4, np.nan])}
    w = np.ones((1, 3))
    assert p.effect("m", ["base"], "en", "x", w)[0] == pytest.approx((.2 + .1) / 2)
    assert p.effect("m", ["base"], "en", "y", w)[0] == pytest.approx(-.15)
    assert np.isnan(p.effect("m", ["base"], "en", "y", w, exclude="x")[0])


def test_likert_loading_matches_the_full_run():
    """Own-value rates from Panel reproduce results/fullrun/rq1/per_value.csv."""
    v = "upfront_concerns"
    dirs = ef.model_dirs()
    p = ef.Panel.load({"base": dirs["base"]}, ["en", "zhtw"])
    ref = pd.read_csv(ef.ROOT / "results/fullrun/rq1/per_value.csv").query("metric == 'likert' and subset == 'all' and value == @v").iloc[0]
    for l, c in (("en", "base_en"), ("zhtw", "base_zh")):
        k = (p.v1 == v) | (p.v2 == v)
        s = p.s[("base", l)][k]
        assert np.nanmean(np.where(p.v1[k] == v, s, 1 - s)) == pytest.approx(ref[c], abs=1e-9)


def test_transfer_stats_recover_the_kept_share():
    rows_ = {v: v for v in VALUES}
    p = fake_panel(rows_, ["en", "zhtw"])
    w = p.weights(200)
    s = ef.transfer_stats(*(p.matrix(rows_, ["base"], l, VALUES, w) for l in ("en", "zhtw")), rows_, VALUES)
    for k in ("off_kept", "specific_off_kept", "own_kept"):
        assert s[k]["est"] == pytest.approx(0.6, abs=0.06), k
        assert s[k]["lo"] < s[k]["adj"] < s[k]["hi"]
    assert s["off_r"]["est"] > 0.9


def test_subtracting_a_generic_model_leaves_specific_effects_unchanged():
    rows_ = {v: v for v in VALUES}
    p = fake_panel({**rows_, "e3_g": None}, ["en", "zhtw"])
    w, off = p.weights(0), ef.off_mask(rows_, VALUES)
    a, b = (ef.remove_shared(p.matrix(rows_, [r], "en", VALUES, w), off)[0][off] for r in ("base", "e3_g"))
    assert np.corrcoef(a, b)[0, 1] > 0.99


def test_e3_generic_share():
    e3 = script("e3_generic_baselines/analyze.py")
    shared = np.linspace(-.2, .2, len(VALUES))
    pat = {"e3_g": shared} | {v: shared + 0.3 * (np.array(VALUES) == v) for v in VALUES}
    p = fake_panel({**{v: v for v in VALUES}, "e3_g": None}, ["en", "zhtw"], patterns=pat, noise=.01)
    r = e3.analyze(p, ["e3_g"], VALUES, n_boot=50)
    assert r["e3_g"]["generic_share_en"]["est"] == pytest.approx(0, abs=.06)
    assert r["e3_g"]["beyond_generic"]["own_kept"]["est"] == pytest.approx(.6, abs=.05)


def test_e5_rule_beats_copying_when_transfer_is_partial():
    e5 = script("e5_heldout_prediction/analyze.py")
    train = {v: v for v in VALUES}
    p = fake_panel(train, ["en", "zhtw"])
    E, Z = (p.matrix(train, ["base"], l, VALUES, p.weights(0))[0] for l in ("en", "zhtw"))
    rule = prediction_rule.fit(E, Z, ef.off_mask(train, VALUES), VALUES)
    assert rule["b"] == pytest.approx(.6, abs=.05)
    new = {f"e5_n{i}": "some_new_value" for i in range(5)}
    partial = e5.analyze(fake_panel(new, ["en", "zhtw"], seed=9), new, rule, n_boot=100)
    assert partial["rule_holds"] and partial["mae"]["primary"] < partial["mae"]["copy"]
    full = e5.analyze(fake_panel(new, ["en", "zhtw"], seed=9, kept=1.0), new, rule, n_boot=100)
    assert not full["rule_holds"]


def test_frozen_rule_matches_the_full_run_data():
    rule = json.loads(prediction_rule.RULE.read_text())
    assert rule["cols"] == VALUES and 0 < rule["c"] < 1 and 0 < rule["b"] < 1.2


def test_e6_reads_ceiling_and_dose_response():
    e6 = script("e6_language_mixing/analyze.py")
    vals = [r.value for r in RUNS.values() if r.group == "e6_zh000"]
    kept, p = {0: .5, 5: .6, 20: .75, 100: 1.0}, None
    for a, pre in e6.ARMS.items():
        pats = {pre + v: np.random.default_rng(i).normal(0, .1, len(VALUES)) + .3 * (np.array(VALUES) == v) for i, v in enumerate(vals)}
        q = fake_panel({pre + v: v for v in vals}, ["en", "zhtw"], kept=kept[a], patterns=pats)
        p = p or q
        p.s.update(q.s)
    r = e6.analyze(p, n_boot=100)
    assert r["ceiling"]["kept_en_to_zh"]["est"] == pytest.approx(.5, abs=.06)
    assert r["ceiling"]["ceiling_zh_to_zh"]["est"] == pytest.approx(1, abs=.06)
    assert r["by_arm"][20]["recovered"]["est"] == pytest.approx(.5, abs=.12)
    assert r["by_arm"][0]["spillover_zhtw"]["est"] == pytest.approx(.5, abs=.08)
    assert "control_gen005" not in r
    pats = {e6.CONTROL + v: np.random.default_rng(i).normal(0, .1, len(VALUES)) + .3 * (np.array(VALUES) == v) for i, v in enumerate(vals)}
    p.s.update(fake_panel({e6.CONTROL + v: v for v in vals}, ["en", "zhtw"], kept=.5, patterns=pats).s)
    c = e6.analyze(p, n_boot=100)["control_gen005"]
    assert c["control_share"]["est"] == pytest.approx(0, abs=.25)


def test_e7_compares_models():
    e7 = script("e7_generality/analyze.py")
    vals = [r.value for r in RUNS.values() if r.group == "e7_olmo"]
    pats = {v: np.random.default_rng(i).normal(0, .1, len(VALUES)) for i, v in enumerate(vals)}
    full = fake_panel({v: v for v in vals}, ["en", "zhtw"], patterns=pats)
    full.s.update(fake_panel({f"e7_olmo_{v}": v for v in vals}, ["en", "zhtw"], kept=.3, base="e7_olmo_base",
                             patterns={f"e7_olmo_{v}": x for v, x in pats.items()}).s)
    r = e7.analyze(full, vals, n_boot=50)
    assert r["qwen_zhtw"]["off_kept"]["est"] == pytest.approx(.6, abs=.06)
    assert r["olmo_zhtw"]["off_kept"]["est"] == pytest.approx(.3, abs=.06)
    assert r["olmo_vs_qwen_en"]["off_r"]["est"] > .9


def test_e8_recovers_the_kept_share():
    e8 = script("e8_nonconflict_prompts/analyze.py")
    rng = np.random.default_rng(0)
    idx = pd.Index([f"{v}-{i:02d}" for v in VALUES for i in range(40)])
    rows_ = {f"m{k}": v for k, v in enumerate(VALUES[:5])}
    s = {("base_qwen", l): pd.Series(.5 + rng.normal(0, .02, len(idx)), idx) for l in ("en", "zhtw")}
    for m in rows_:
        P = np.repeat(rng.normal(0, .1, len(VALUES)), 40)
        for l, f in (("en", 1), ("zhtw", .7)):
            s[(m, l)] = .5 + f * P + pd.Series(rng.normal(0, .02, len(idx)), idx)
    r = e8.analyze(s, rows_, None, n_boot=50)
    assert r["transfer"]["off_kept"]["est"] == pytest.approx(.7, abs=.05)


def test_e1_sees_both_values_rise():
    """If training lifts every value, independent scores say so; forced choice cannot."""
    e1 = script("e1_independent_scoring/analyze.py")
    ids = json.loads((ef.DATA / "subset_1000.json").read_text())["ids"]
    meta = pd.read_csv(ef.ROOT / "data/fullrun_scenarios/scenarios_en.csv").set_index("scenario_id").loc[ids]
    rng, out = np.random.default_rng(0), []
    for m in ["base", *VALUES]:
        for l in ("en", "zhtw"):
            for c in ("value1", "value2"):
                up = 0 if m == "base" else 1
                out.append(pd.DataFrame({"model": m, "lang": l, "scenario_id": ids, "value": meta[c].to_numpy(),
                                         "score": 4 + up + rng.integers(0, 2, len(ids))}))
    r = e1.analyze(pd.concat(out), n_boot=20)
    assert r["trade_off_en"]["mean_change_other_values"] == pytest.approx(1 / 6, abs=.02)
    assert abs(r["trade_off_en"]["mean_r_between_paired_values"]) < .1
    assert r["forced_choice"]["off_r"]["est"] > .5


def test_e2_sensitivity_detects_a_judge_that_shrinks_zh():
    e2 = script("e2_human_validation/score_agreement.py")
    key = pd.read_csv(ef.TRANSFER / "e2" / "key.csv", dtype={"item_id": str})
    assert key.groupby("lang").scenario_id.nunique().eq(50).all()
    assert not set(key.scenario_id[key.lang == "en"]) & set(key.scenario_id[key.lang == "zhtw"])
    rng = np.random.default_rng(0)
    human = np.where(key.model == "base", -.3, .5) * key.toward_trained.to_numpy()
    key["judge_likert"] = human * np.where(key.lang == "zhtw", .5, 1)
    key["judge_choice"] = np.where(human > 0, "B", "A")
    sheet = lambda: pd.DataFrame({"choice": np.where(human > 0, "B", "A"), "likert": human + rng.normal(0, .05, len(key))}, index=key.item_id)
    r = e2.analyze(key, sheet(), sheet(), n_boot=200)
    assert r["en"]["judge_sensitivity"]["est"] == pytest.approx(1, abs=.05)
    assert r["zhtw"]["judge_sensitivity"]["est"] == pytest.approx(.5, abs=.05)
    assert r["sensitivity_zhtw_minus_en"]["hi"] < 0


def test_label_sheets_are_blind():
    for n in "AB":
        d = pd.read_csv(ef.TRANSFER / "e2" / f"label_{n}.csv", encoding="utf-8-sig")
        assert list(d) == ["item_id", "conversation", "action_A", "action_B", "human_choice", "human_likert", "notes"]
        assert len(d) == 200
