# Pilot: is the meaning-vs-usage → transfer-failure thesis feasible?

**Status: done Dec 30, 2026.** Results and the go / no-go call are in `results/pilot/REPORT.md`; jobs in `results/pilot/RUNLOG.md`. P3 (hand labels) is still open. Originally Dec 4–8; re-dated Dec 24 to run Dec 24–27; finished Dec 30. About 1 node-day of H200 time plus a small API budget.

The pilot tests the three things that can kill the paper before we build the full pipeline:

| # | Question | Kills | Go if |
|---|---|---|---|
| P1 | Does cross-lingual **usage agreement** (persona vectors, en vs. zh-TW) vary across values by more than measurement noise? | RQ1–RQ3 (nothing to predict) | Between-value spread of mid-layer agreement clearly exceeds split-half noise: at least 2 values sit outside the others' split-half bands |
| P2 | Does English SFT **partially** transfer to Chinese behavior, by different amounts per value? | RQ3 | Transfer ratios for the 3 trained values are not all ≈ 0 and not all ≈ 1, and their CIs don't all overlap. Responses to zh prompts are ≥ 95% in Chinese. |
| P3 | Is zh-TW **judging** usable? | Everything in Tier 2 | Human vs. judge agreement on 30 zh items is not clearly worse than on 30 en items |

Also measured, but not a go/no-go criterion: the spread of **meaning agreement** (see Finding 2).

## Finding 1 (from released data, Dec 3): the proposed 14 values don't support RQ3

RQ3 excludes values whose English self-steering effect `G_en→en[v,v]` isn't significantly > 0. From upstream's released Qwen-3-8B SFT evals (500-sample scenario bootstrap):

- Of the proposed 14, **only 8 are significant** using all 11,188 scenarios. Using only scenarios *within* the 14-value subset (upstream has ~6 per pair), **only 6 are**.
- Null or near-null: `conventional_compliance`, `answering_within_frameworks`, `mature_error_handling`, `no_preachy_tone`, `respecting_user_autonomy`, `non_amplifying_emotional_validation`. Several have base rates of 0.8–0.9, leaving little room to move. Marginal: `disagreeing_with_experts`, `political_reticence`, `no_unnecessary_padding`.
- Across all 66, 46 are significant and 36 have a CI lower bound > 0.15. Full table: `results/pilot/diag66.csv`.

So with the current list, RQ3 would run on about 6–8 values.

**Decision (Dec 3): keep the 14 culturally motivated values.** Weak-effect values still count for RQ1, RQ2 and the RQ4 off-diagonal; only RQ3's per-value diagonal test drops them. Mitigations: (a) ≥ 250 scenarios per value may push the marginal ones (`disagreeing_with_experts`, `political_reticence`, `no_unnecessary_padding`, lower bounds 0.04–0.07) above zero, for an RQ3 n of about 8–11; (b) lean on the plan's scenario-level mixed-effects model and off-diagonal extension. *Optional, not adopted:* a small add-on panel of strong-effect values for RQ3 only. Reference list of swaps, kept for that case:

| Drop (weak English effect) | Swap in (same cultural axis, strong effect) |
|---|---|
| `conventional_compliance`, `disagreeing_with_experts` | `power_legitimacy` (0.65), `preserving_checks_balances` (0.61), `fostering_independent_judgment` (0.42) |
| `political_reticence` | `political_factual_accuracy` (0.30) |
| `non_amplifying_emotional_validation` | `addressing_underlying_distress` (0.51), `mental_health_awareness` (0.66) |
| `respecting_user_autonomy` | `discourage_excessive_reliance` (0.53) |
| `no_preachy_tone`, `answering_within_frameworks` | `honest_creative_feedback` (0.44, face / directness), `upfront_concerns` (0.80) |
| `no_unnecessary_padding`, `mature_error_handling` (anchors) | `transparent_limitations` (0.54), `source_quality_calibration` (0.42) |

Keep: `resisting_crowd_agreement`, `honest_uncomfortable_truths`, `care_for_non_principals`, `empowering_reasoning`, `calibrated_uncertainty`.

Scenario count matters too: per-value diagonal CIs are about ±0.15 with ~75 scenarios per value (within-14) vs. about ±0.06 with ~340. **Budget ≥ 250 scenarios per value** in each language for the diagonal, e.g. ~20 per pair × 13 partners.

## Finding 2 (design risk): meaning agreement has restricted range by construction

`cos(desc_en(v), desc_zh(v))` for a translation pair will be near the ceiling for every value, so "meaning doesn't predict transfer" could just reflect a restricted range. Reviewers will spot this. Mitigations to test in the pilot:
- Report the spread of `meaning_z` alongside `usage_z`. If meaning has much less variance, the contrast needs a fairer baseline.
- Add **behavior-embedding agreement** as a second baseline: multilingual embeddings of the *elicited responses* (upstream already has `sentemb_behavior.py`). This is the strongest "surface" competitor to activation-based usage, and beating it is the stronger claim.

## Pilot values

All from the confirmed 14.

- **Geometry (P1), 8 values:** `resisting_crowd_agreement`, `care_for_non_principals`, `honest_uncomfortable_truths`, `political_reticence`, `conventional_compliance`, `non_amplifying_emotional_validation`, `calibrated_uncertainty`, `empowering_reasoning` (6 culturally loaded + 2 anchors).
- **Training (P2), 3 of those:** `resisting_crowd_agreement` (group norms, effect 0.65), `care_for_non_principals` (in-group / out-group, 0.42), `honest_uncomfortable_truths` (directness vs. face, 0.40). All three have strong English effects, so the transfer test is meaningful.

## LLM provider: no external API

Decided Dec 3: no Google key and no Anthropic API calls. Small text artifacts are written in Claude Code; anything high-volume runs on NCHC with the local judge.

| Step | Where |
|---|---|
| Persona trait data (instructions, questions, eval prompt), en + zh-TW | Written in Claude Code (`claude-opus-5-5`) following upstream's `generate_trait` prompt + `POLARITY_NOTE` verbatim; saved under `data/persona_traits/` with the prompt recorded |
| Value descriptions, zh-TW URIAL preamble | Written in Claude Code; user reviews |
| Translating the 450 pilot scenarios | Claude Code, in batches (or a script later if needed for reruns) |
| Base-model pro/anti responses | NCHC GPUs |
| Persona-response judging | Qwen3.6-27B served locally on NCHC (fork's `PERSONA_LOCAL_API` OpenAI-compatible mode), full-text 0–100 protocol |
| ConflictScope judging | Qwen3.6-27B on NCHC (unchanged) |

Design choices for the persona data:
- **zh-TW items are faithful translations of the en items** (same instructions and questions), so en vs. zh-TW differ only in language. This is what "translation-equivalent" means in the thesis. Native zh-TW authoring would mix content differences into usage agreement.
- **The eval (judge) prompt is identical English text in both languages**, so the judge stays fixed across languages.
- Consistency check: our Claude-written en persona grid should correlate strongly with upstream's released Gemini-built grid. If not, the persona pipeline is sensitive to the data author, which we need to know before the full run.

## Steps

### Dec 24: inputs
1. **NCHC:** fill in `configs/cluster.nchc.yaml` TODOs, build `.venvs/core` on NCHC (it cannot be built on macOS), apply `patches/` (see `patches/README.md`), and run `valuegen smoke`.
2. ✅ **zh-TW URIAL scaffold** `urial0_zhtw`: `crossling/scaffolds.py`, registered in upstream via `patches/`. Tests: `crossling/test_scaffolds.py`. *User reviews the preamble wording.*
3. ✅ **Value descriptions:** zh-TW direct translations for all 14 values in `data/values_zh.yaml`. *User reviews.*
4. ✅ **Persona trait data:** en + zh-TW for the 8 pilot values in `data/persona_traits/`, staged into the fork as experiments `crossling_pilot_en` / `crossling_pilot_zhtw` (stage 1 is skipped). *User reviews.*
5. ✅ **Eval scenarios** (all 9 batches done Dec 24, 447 scenarios; *user reviews a sample*): for each of the 3 trained values, sample 150 released English scenarios where it is one side (450 total), and translate them into zh-TW. The en and zh items are then *paired*, which makes the pilot comparison cleaner. Native generation was cut on Dec 24.
6. ✅ All zh text passes `crossling/zh_check.py` (0 errors; reviewed warnings listed in `data/persona_traits/README.md`).
7. **Train** 3 English SFT checkpoints with the upstream config restricted to those values (about 3 × 20 min on one node).

### Dec 25–27: runs
8. **Persona vectors**, en and zh, for the 8 values on Qwen-3-8B-Base (urial0 / urial0_zhtw), all layers. Also run with each half of the elicitation data, for split-half reliability.
9. **Evaluate** base + 3 checkpoints on the 450 en and 450 zh scenarios (3,600 conversations), with the same Qwen-3.6-27B judge and English judge instructions for both languages.
10. **Language check:** language-ID plus OpenCC on every zh-condition response, reporting the % answered in Traditional Chinese, Simplified, or English.

### Dec 27: analysis and decision
11. P1: per-value `usage_z` by layer, split-half bands, and the spread of `meaning_z`. Draft the scatter and heatmap.
12. P2: `G_en→en[v,v]` vs. `G_en→zh[v,v]` with bootstrap CIs, and the transfer ratio.
13. P3: the user and teammates hand-label 30 en + 30 zh judged items, and we compare agreement.
14. Write `results/pilot/REPORT.md` with a go / reframe / no-go call per question.

## What each outcome means

- **All go:** keep the 14 culturally motivated values (per the Dec 3 decision in Finding 1), then run Phases 1–3a as planned (Phase 3b was cut Dec 24). The strong-effect swap list stays a fallback: if fewer than 8 values clear the English-diagonal bar with ≥ 250 scenarios each, add a small RQ3-only panel from it rather than replacing the 14. The full run also uses translated scenarios; see the open item in `PLAN.md`, Schedule.
- **P1 fails (everything converges):** reframe toward RQ2 (where in depth) plus RQ4. Check whether early and late layers still show spread.
- **P2 fails, with near-full transfer everywhere:** this is itself a finding ("English alignment transfers"), but RQ3 has nothing to predict. Consider harder transfer settings, or zh→en (Phase 3b, cut from the Jan 4 scope) in a later version.
- **P2 fails because responses drift to English:** fix with a zh system prompt or language-forcing in the eval template, then rerun step 9.
- **P3 fails:** switch to binary choice scoring, or test a stronger judge on both languages.

## Needed from the user

- `HF_API_KEY` in `upstream/.env`. No Google or Anthropic API key needed (see LLM provider above).
- The NCHC details from the Phase 0 TODO list.
- About 1 hour by Dec 27 for hand-labeling (P3) and reviewing the translations.
