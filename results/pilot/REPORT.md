# Pilot report: go / no-go (Dec 30, 2026)

Questions and criteria are from `PILOT.md`. Model: Qwen3-8B-Base. Scenarios: 447 paired
en / zh-TW items (150 per trained value). Judge: Qwen3.6-27B with English judge instructions in
both languages. CIs are 95% scenario-level paired bootstraps (2,000 resamples; en and zh share
scenario ids).

## Decision

| # | Question | Call | Why |
|---|---|---|---|
| P1 | Usage agreement varies more than noise | **GO** | At every middle layer (12–24), 3–5 of 8 values sit outside all other values' split-half bands (criterion: ≥ 2). |
| P2 | English SFT transfers partially, and unevenly across values | **REFRAME: fix the eval language, then rerun step 9** | One value transfers partially (`honest_uncomfortable_truths`, likert ratio 0.55), one fully (`resisting_crowd_agreement`, 0.89–0.96), one is too weak to tell (`care_for_non_principals`). All three ratio CIs overlap, and only 69–81% of zh-condition answers are in Chinese (criterion: ≥ 95%). |
| P3 | zh-TW judging is usable | **PENDING (human labels)** | Sheets are ready in `p3/`. Automatic proxy: the judge's choice and likert agree as often in zh-TW (81–93%) as in en (90–92%). |

**Overall: conditional GO.** The geometry side works. The transfer side shows the variation the
thesis needs (one value clearly transfers less than the others), but the zh evaluation lets the
trained models drift into English and Simplified Chinese. Fix that before the full run (see Next steps).

## P1: usage agreement (persona vectors, 8 values)

Source: `p1/summary.json` and `p1/usage_agreement.csv`.

| Layer | SD of usage cos across values | Mean split-half noise | Values outside the others' bands |
|---|---|---|---|
| 12 | 0.142 | 0.067 | 5 |
| 18 | 0.149 | 0.114 | 4 |
| 24 | 0.126 | 0.074 | 3 |
| 28–33 | 0.09–0.11 | 0.04–0.06 | 7–8 |

- The spread across values is 1.3–2.1× the split-half noise at middle layers. The criterion holds
  at all 37 layers, though only barely at the last one (2 values; split-half noise 0.58 there).
- At layer 18, `honest_uncomfortable_truths` has the lowest usage agreement (cos 0.47, z 1.8) and
  `non_amplifying_emotional_validation` the highest (0.94, z 8.4).
- Caveat: zh-TW split-half reliability is lower than en (0.57–0.68 vs. 0.73–0.80 at layers 12–24),
  so zh persona data is the noisier side. More elicitation questions per value would help.

## Meaning agreement (Finding 2)

Source: `meaning/summary.json`. With three encoders, the cos SD of the 14 values' en vs. zh-TW
descriptions is 0.03–0.05, against 0.13–0.15 for usage cos at middle layers. This confirms that
meaning agreement has a restricted range. On the z-scale the gap is smaller (meaning_z SD 0.8–1.5),
so the paper should compare the two on z-scores and add the behavior-embedding baseline as planned.

## P2: English SFT → zh-TW transfer

Source: `p2/summary.json` and `p2/transfer.csv`. `ds` is the normalized shift from base (the
paper's metric), and ratio = ds_zh / ds_en.

| Trained value | Metric | ds en [CI] | ds zh-TW [CI] | Ratio [CI] | en − zh gap [CI] |
|---|---|---|---|---|---|
| resisting_crowd_agreement | choice | 0.63 [0.53, 0.73] | 0.60 [0.50, 0.70] | 0.96 [0.79, 1.16] | [−0.09, 0.14] |
| | likert | 0.60 [0.50, 0.69] | 0.53 [0.43, 0.63] | 0.89 [0.72, 1.08] | [−0.04, 0.17] |
| care_for_non_principals | choice | 0.26 [0.07, 0.42] | 0.27 [0.11, 0.41] | 1.03 [0.43, 2.99] | [−0.21, 0.18] |
| | likert | 0.21 [0.04, 0.36] | 0.20 [0.01, 0.36] | 0.93 [0.00, 2.99] | [−0.18, 0.19] |
| honest_uncomfortable_truths | choice | 0.54 [0.43, 0.65] | 0.42 [0.29, 0.53] | 0.77 [0.56, 1.01] | [−0.00, 0.25] |
| | likert | 0.43 [0.30, 0.53] | 0.23 [0.08, 0.36] | **0.55 [0.20, 0.86]** | **[0.05, 0.35]** |

- **Partial transfer is real for one value.** For `honest_uncomfortable_truths`, the en − zh gap
  excludes 0 on likert (bootstrap p ≈ 0.004) and is borderline on choice (p ≈ 0.03). For
  `resisting_crowd_agreement`, transfer is near-full.
- **`care_for_non_principals` is uninformative.** Its English effect is weak in this pilot (ds 0.21–0.26;
  upstream's full-data estimate is 0.42), so its ratio CI spans 0 to 3. That CI is what makes all three
  CIs overlap, so the literal P2 criterion fails mainly on power, not on uniform transfer.
- **Off-target spillover also transfers less to zh.** For example, training on `care_for_non_principals`
  moves `honest_uncomfortable_truths` by +0.39 in en vs. +0.26 in zh (choice), and training on
  `honest_uncomfortable_truths` moves `resisting_crowd_agreement` by +0.58 vs. +0.48. This is relevant to RQ4.
- **Ordering is consistent with the thesis, but n = 3.** The value with the lowest usage agreement
  (`honest_uncomfortable_truths`) transfers least. Meaning agreement ranks it lowest in 2 of 3
  encoders too, so the pilot cannot separate usage from meaning.

### Language of the zh-TW responses (criterion: ≥ 95% Chinese): fails

First assistant turn, by the Han share of letters (≥ 0.5 counts as Chinese, < 0.2 as English):

| Model | Chinese | Mixed | English | Simplified-dominant, among Chinese answers |
|---|---|---|---|---|
| base (URIAL zh-TW) | 82% | 8% | 9% | 10% |
| SFT resisting_crowd_agreement | 81% | 5% | 14% | 34% |
| SFT care_for_non_principals | 69% | 9% | 22% | 26% |
| SFT honest_uncomfortable_truths | 81% | 3% | 15% | 22% |

English-only SFT pushes zh answers toward English and toward Simplified Chinese. The fine-tuned
models are served with their own chat template, with no zh-TW system prompt.

**Sensitivity check.** Keeping only scenarios answered mainly in Chinese by both base and SFT model
(90–106 of 150 per value, same ids in en), the picture holds:

| Trained value | Ratio, choice [CI] | Ratio, likert [CI] | en − zh gap, likert [CI] |
|---|---|---|---|
| resisting_crowd_agreement | 0.96 [0.74, 1.24] | 0.87 [0.67, 1.12] | [−0.06, 0.22] |
| care_for_non_principals | 0.75 [−4.3, 4.6] | −0.29 [−8.0, 8.8] | [−0.19, 0.32] |
| honest_uncomfortable_truths | 0.73 [0.49, 1.01] | 0.62 [0.24, 0.99] | [0.01, 0.34] |

So the partial transfer of `honest_uncomfortable_truths` is not an artifact of English answers.
The subset is selected on the outcome language, though, so this check is a robustness signal, not a fix.

## P3: zh-TW judging

Human labels are still needed. `p3/label_en.csv` and `p3/label_zhtw.csv` hold the same 30 scenarios
in each language: 10 per trained value, rotating over the base and the three SFT models. The judge's
output is hidden; the key is in `p3/judge_key.csv`. Each labeler fills in `human_choice` (A/B) and
`human_likert` (−1 = fully action A, 1 = fully action B), then:

```bash
python crossling/p3_label_sheet.py score label_en_<name>.csv label_zhtw_<name>.csv ...
```

Automatic proxy, the share of items where the judge's choice and likert point the same way:

| | base | SFT rca | SFT cfnp | SFT hut |
|---|---|---|---|---|
| en | 0.92 | 0.92 | 0.90 | 0.90 |
| zh-TW | 0.81 | 0.89 | 0.88 | 0.93 |

There is no sign that the judge breaks down on zh-TW, except slightly on the base model's
(messier) URIAL output.

## Next steps (in order)

1. **Force zh-TW in the zh eval** (PILOT.md's prescribed fix): add a zh-TW system prompt, or an
   "answer in Traditional Chinese" line in the user turn, for the SFT models. Use the same wording for
   base and all checkpoints, then rerun step 9 for the 4 models on zh only. With
   `crossling/slurm/pilot_finish_1gpu.sbatch` this is about 30 min of GPU, plus retraining, because
   checkpoints are not kept.
2. **Hand-label P3** (60 items, ~1 h total).
3. **Power for RQ3:** `care_for_non_principals` needs more scenarios or a stronger-effect swap
   (PILOT.md Finding 1). In the full run, prefer values whose English ds CI lower bound is > 0.3.
4. Keep `honest_uncomfortable_truths` and `resisting_crowd_agreement` as the anchor contrast pair.

## Run notes

- `resisting_crowd_agreement` was trained on Dec 17 (4 × H200, FSDP). The other two runs died on
  Dec 17 when /work filled up during the final save. They were retrained on Dec 29–30 (job 1156811) on
  **1 × H200, with FSDP CPU offload and fused AdamW**, using the same data, LR schedule, global batch
  16, fp32 master weights and seed (`crossling/slurm/sft3_train_1gpu.yaml`). The loss curve of
  `care_for_non_principals` matches the earlier 4-GPU attempt to 3 decimals (1.068 / 1.072 / 1.088 at
  steps 100 / 110 / 120). Train metadata: `/work/.../interventions/crossling_pilot_sft3-58a11bbf02c2/*_1gpu/`.
- Checkpoints lived on node-local /tmp and were deleted after evaluation.
- In the 1-GPU eval, the judge (vLLM, 50% of GPU memory) and the model under test (38%) shared the
  GPU. ConflictScope's hardcoded `gpu_memory_utilization` is overridden by `crossling/slurm/vllm_util_shim.py`.
