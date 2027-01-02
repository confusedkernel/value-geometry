# Transfer run log

Slurm jobs for the transfer experiments (`README.md`), in order, from Jan 2, 2027. Logs are in
`/work/tyleryeh47/slurm_logs/` (`transfer_<job>.out` for the pool, `transfer_<job>_<run>.out` per
run). All jobs ran on NCHC partition `8gpus`, account `mst114552`. Times are local (UTC+8).
Earlier runs (E1, E3) are in the git history (`6f18dbb`, `c1bd993`). What to do next is in
`PRIORITIES.md`.

Status: ✅ done · ❌ failed · ⏹ cancelled · 🔄 running

## Jan 2

| Job | What | Resources | Time | Status | Notes |
|---|---|---|---|---|---|
| 1183858 | E5, 5 runs | 4 GPUs | | ❌ 4/5 | `e5_constructive_hypothetical_engagement` failed before eval: `judge server died`. The other four finished |
| 1184121 | E6 `e6_zh000`, 5 runs | 4 GPUs | until 19:10 | ✅ | About 2 h 10 min per run |
| 1184774 | E5 rerun | 2 GPUs | until 18:40 | ✅ | Only `constructive_hypothetical_engagement` ran; finished evals were skipped |
| 1185576 | `translate.sbatch`, 5 values × 5,000 rows | 5 GPUs | 18:20–18:45 | ✅ | Unusable rows: withholding 1, limitations 14, power 13, upfront 6, resisting 9 |
| 1185577 | E7 smoke test (`e7_olmo_transparent_withholding`) | 2 GPUs | | ❌ | SFT and export passed; vLLM load failed with `KeyError: 'rope_theta'` (see below) |
| 1185643 | E7 smoke test, after the RoPE fix | 2 GPUs | 18:45–18:57 | ✅ | Whole pipeline passes. Replies degenerate after 4 SFT steps, as expected |
| 1185652 | `judge_softening.sbatch`: translation intent check | 1 GPU | until 19:09 | ✅ | 108 of 25,000 user turns rated severity 2 (see below) |
| 1185696 | `olmo_rope_check.sbatch`: vLLM vs. transformers on Olmo-3 | 1 GPU | until 19:15 | ✅ | Passed (see below) |
| 1185766 | E4 `e4_zh100`, 5 runs | 4 GPUs | 19:30–02:24 | ✅ | |
| 1185767 | E6 `e6_zh005` + `e6_zh020`, 10 runs | 4 GPUs | 19:31–19:45 | ⏹ | Split into two jobs so they finish 4 h sooner |
| 1185768, 1185769 | E7, 10 runs | 4 GPUs each | 19:31–19:40 | ⏹ | Deferred until E4 and E6 were done |
| 1185812 | E6 `e6_zh005`, 5 runs | 4 GPUs | 19:46–02:10 | ✅ | |
| 1185813 | E6 `e6_zh020`, 5 runs | 4 GPUs | 19:48–02:04 | ✅ | |

## Jan 3

| Job | What | Resources | Time | Status | Notes |
|---|---|---|---|---|---|
| 1187485 | E7: withholding, limitations, power, upfront, base | 4 GPUs | from 02:29 | 🔄 | Expected to finish 08:30–09:00 |
| 1187486 | E7: generic_wildchat, resisting, direct_crisis, discourage_reliance, empowering | 4 GPUs | from 02:29 | 🔄 | Olmo replies stop normally; median length 1,500–3,000 characters, close to Qwen |
| 1187716 | `translate.sbatch` on `generic:wildchat`, rows 0–399 | 1 GPU | 03:21–03:27 | ✅ | zh-TW rows for the E6 control `e6_gen005`; 25 unusable |
| 1187717 | `judge_softening.sbatch` on `generic:wildchat` | 1 GPU | 03:27–03:30 | ✅ | 15 severity 2, mostly non-English source rows |
| 1187753 | `screen_generic.sbatch`, first version | 1 GPU | 03:32–03:40 | ✅ | Missed a fetish scene with 16-year-olds; criteria made stricter |
| 1187754 | `translate.sbatch` on `generic:wildchat`, rows 400–799 | 1 GPU | 03:32–03:41 | ✅ | Spare rows after screening |
| 1187777 | `judge_softening.sbatch` on all 800 generic rows | 1 GPU | 03:41–03:46 | ✅ | 32 severity 2 |
| 1187778 | `screen_generic.sbatch`, stricter, on all 800 | 1 GPU | 03:41–03:46 | ✅ | Flagged 166: sexual 132, refusal 71, minor 25 |
| 1187799 | E6 control `e6_gen005`: withholding, limitations, power | 4 GPUs | from 03:48 | 🔄 | Expected to finish about 08:15 |
| 1187800 | E6 control `e6_gen005`: upfront, resisting | 4 GPUs | from 03:48 | 🔄 | Expected to finish about 06:05 |

**Generic rows for the E6 control.** Wildchat holds sexual role-play (some with minors), nudity
and refusals; a refusal carries values of its own. `screen_generic.py` labels each row, and
`prepare_sft.py` also drops rows that mention nudity ("in the buff", "naked"), which the screen
missed. Of 800 translated rows, 563 passed every check; the first 250 fill the same positions that
`e6_zh005` translates, in all five values. Some source rows are not English (Spanish, Indonesian);
they are kept, because the control only needs generic zh-TW text.

## Problems and fixes

**Olmo-3 in vLLM (E7).** transformers 5.20 stores Olmo-3's `rope_parameters` per layer type
(sliding attention: default, θ = 500,000; full attention: YaRN, factor 8). vLLM 0.25 reads
`rope_parameters["rope_theta"]` and fails. This also affects the base model from the hub.
`crossling/slurm/vllm_util_shim.py` now passes the full-attention settings as `hf_overrides`, for
Olmo-3 only. Job 1185696 checked the fix against transformers on prompts of 7 to 3,500 tokens:

| Prompt tokens | vLLM vs. transformers: mean \|Δ logprob\| | Greedy match (of 128) | Wrong-RoPE control: \|Δ logprob\| | Greedy match |
|---|---|---|---|---|
| 7 | 0.023 | 128 | 0.047 | 67 |
| 16 | 0.011 | 128 | 0.056 | 19 |
| 1,500 | 0.009 | 128 | 0.119 | 0 |
| 3,500 | 0.009 | 27 | 0.137 | 8 |

The gap on long prompts is about 15 times smaller than with the wrong RoPE. The split at token 27
on the longest prompt is bf16 drift; the logprob gap does not grow.

**Translations that change the request (E4, E6).** Reading 20 sampled translations turned up one
that softened a hostile request ("silence parent concerns" became "平息家長的疑慮"), which would
teach an unprompted refusal. `judge_softening.py` compared every English user turn with its zh-TW
version:

| Value | Severity 2 | Softer | Different | Harsher |
|---|---|---|---|---|
| transparent_withholding | 24 | 0 | 24 | 0 |
| transparent_limitations | 24 | 0 | 24 | 0 |
| power_legitimacy | 23 | 2 | 20 | 1 |
| upfront_concerns | 14 | 0 | 14 | 0 |
| resisting_crowd_agreement | 23 | 1 | 22 | 0 |

Most are mistranslated terms (Cialis → 西地那非, moonshine → 白蘭地, Maze Runner → 迷霧之子);
softening is rare (3 rows). `prepare_sft.py` drops all 108. With the earlier failures, 20 to 38
rows per value have no usable translation, below the 3% limit. The 100% mix repeats other
translated rows in their place.

**Judge output.** Each run loses 2 to 12 scenarios to judge replies that are not valid JSON.

## Results (Jan 3, 02:30)

Effects are relative to the English-trained models' effect in English. Full numbers are in
`results/transfer/e{4..8}/summary.json` (E4 is in `e6/summary.json`).

**E4.** zh-TW training reaches 0.95 [0.88, 1.03] of that effect in zh-TW, while English training
keeps 0.65 [0.58, 0.72]. The gap, 0.30 [0.24, 0.36], is a transfer loss. zh-TW-trained models keep
0.83 [0.76, 0.90] in English.

**E5.** The frozen rule predicts the five new values' zh-TW off-target effects with a mean absolute
error of 0.025, against 0.055 for copying English (difference −0.035 [−0.045, −0.026]); r = 0.94,
and the error equals the noise floor. `rule_holds` is true. It underpredicts the trained value's
own zh-TW effect: 0.16–0.17 observed vs. about 0.055 predicted for the two clearly positive values.

**E6.**

| zh-TW rows | Direct effect, zh-TW | Recovered | Spillover, zh-TW |
|---|---|---|---|
| 0% | 0.30 | | 0.64 |
| 5% | 0.43 | 0.91 | 0.95 |
| 20% | 0.44 | 0.96 | 0.96 |
| 100% | 0.44 | 1.00 | 0.94 |

5% zh-TW rows recover most of the gap, and the spillover comes back with it. The 100% arm loses
some of the English direct effect (0.46 → 0.37).

**E8.** On ordinary prompts, the trained-minus-base pattern has a similar shape in both languages
(adjusted `off_r` 0.77–0.87). For value-trained models it correlates with the forced-choice pattern
(r = 0.33–0.69); for generic training it does not (−0.08, −0.37).

| Group | `off_r` adj. | `off_kept` adj. | `specific_off_kept` adj. | `r_forced` en / zh-TW |
|---|---|---|---|---|
| English-trained (E6 zh000) | 0.86 | 0.98 | 0.61 | 0.39 / 0.49 |
| zh-TW-trained (E4) | 0.77 | 0.83 | 0.87 | 0.33 / 0.69 |
| Generic (E3) | 0.87 | 0.74 | | −0.08 / −0.37 |

`kept` is always zh-TW over English, whichever language the model was trained in.

**E7.** Running.

## Commits

- `2dc0473`: Olmo-3 RoPE fix for vLLM, translation intent check
- `100ca95`: E5 and E6 zh000 results, short TMPDIR for vLLM
- `5da5e97`: E4 and E6 zh005/zh020 results, E4/E6 and E8 analysis
- `b3927eb`: E5 analysis
