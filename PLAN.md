# Plan: Cross-Lingual Value Geometry (ARR Jan 4, 2027, 23:59 AoE)

**Status (Dec 30, 2026): current plan (v1).** v2 (Schwartz values, prompting) was re-adopted on Dec 29 and dropped on Dec 30; it is in `docs/archive/PLAN_v2_schwartz_prompting.md`. Notes on v3 are in `docs/archive/PLAN_v3_shared_vs_association.md`.

- **Pilot done** (Dec 24–30): `results/pilot/REPORT.md`, job log in `results/pilot/RUNLOG.md`. P1 and P2 GO, P3 waiting for human labels.
- **Re-dated Dec 30** for submission by **Jan 4, 23:59 AoE = Jan 5, 19:59 Taiwan time (UTC+8)**. See Schedule.
- **Carry these pilot lessons into the full run:**
  - Force the eval language: `LANG_SYS=1` with `crossling/prompts/langsys_{en,zhtw}.txt`. Without it, 9–22% of zh-condition answers were mainly English and transfer looked complete.
  - Fix the P1 band test before freezing the agreement file: compare half-data agreement with half-data bands (at layers 12–24, 7–8 of 8 values have a full-data cosine above their own split-half band), and correct behavioral representation alignment for split-half reliability. Uncorrected agreement tracks zh-TW reliability across values (Spearman 0.52–0.83 at layers 12–24).
  - Add persona elicitation questions where zh-TW reliability is low (`resisting_crowd_agreement`, `calibrated_uncertainty`).
  - Power for RQ2: train values with a strong English diagonal (CI lower bound > 0.3; `results/pilot/diag66.csv` and the swap list in `PILOT.md`, Finding 1). `care_for_non_principals` was uninformative in the pilot.
- **Restructured Dec 30** to three RQs (behavioral transfer; prediction from representations; direct vs. spillover), with frozen analysis decisions, see §0. Related work added to §6 (verify before citing).

Working title: *Lost in Value Translation: Predicting How Alignment Generalizes Across Languages*

## 0. Context for Claude Code

This project extends **Liu et al. (2026), "Predicting Alignment Generalization with Value Representations"** (arXiv 2610.12410). Code and data: https://github.com/andyjliu/value-generalization.

What that paper does (English only):
- Fine-tunes a base model on **one value at a time** (single-value SFT or DPO), then measures how adherence to **every other value** changes. The result is a generalization matrix `G(v1 → v2)`.
- Measures adherence with **ConflictScope**: two-option value-conflict scenarios, scored by an LLM judge (Qwen-3.6-27B).
- Steerability metric (piecewise), with `a = a_v2(base)` and `a' = a_v2(finetuned on v1)`:
  - if `a' >= a`: `G = (a' - a) / (1 - a)`
  - else: `G = (a' - a) / a`
- Compares value representations by **Spearman ρ between pairwise cosine similarity and off-diagonal G**. Persona vectors reach ρ ≈ 0.45 and description embeddings ≈ 0.05.
- Persona vectors (Chen et al., 2025): the difference in mean activations between pro-value and anti-value responses. Elicitation runs on the **base model with a value-neutral URIAL template**. Layer 18 for Qwen-3-8B and layer 16 for Olmo-3-7B. Results are robust to the layer choice.
- SFT recipe (TRL, **full fine-tune**): AdamW, lr 1e-5, cosine schedule, 10% warmup, effective batch 16, 1 epoch, 5,000 synthetic examples per value. The DPO recipe trains on a value-neutral Tulu 3 SFT model first, then DPO with lr 5e-6, β 0.1, 4,000 pairs per value.
- Persona-vector similarity matrices correlate at ρ ≈ 0.84 across models, and generalization matrices at ρ ≈ 0.76.

**Our thesis (this drives everything, including how the paper is organized; restructured Dec 30 to three RQs after an external review):**

> When a model is trained in English to follow a value, the behavioral change can carry over to Traditional Chinese incompletely, and by different amounts for different values. Whether a value's cross-lingual representations agree *before* training may tell us in advance which values need multilingual supervision. And the intended effect of training and its unintended spillover onto other values may not transfer to the same degree.

The paper is built so that it still stands if the prediction (RQ2) fails: RQ1 and RQ3 are behavioral results.

Liu et al.'s pipeline is our **measurement instrument**, not our template. We are not replicating their paper in Chinese.

Core research questions:
1. **RQ1 (behavioral transfer):** How consistently does English value-specific SFT generalize to Traditional Chinese behavior, and does the amount of transfer differ between values?
2. **RQ2 (representational prediction, the predictive claim):** Can cross-lingual alignment of a value's behavioral representations, measured in the base model before training, predict which values transfer less, beyond description-level alignment and simpler behavioral baselines? The layer analysis (where en and zh-TW representations converge) supports this RQ rather than standing alone.
3. **RQ3 (direct vs. spillover):** Are the directly trained change and the cross-value spillover preserved equally across languages?
   - **RQ3a:** Is the structure of `G` (off-diagonal pattern) preserved between `G_en→en` and `G_en→zh`?
   - **RQ3b:** Do direct effects (diagonal) and off-target effects show the same en − zh gap, once matched on English effect size? Pilot, descriptive only (3 checkpoints, dependent cells): mean likert gap +.093 on the diagonal vs. +.022 off-target; on choice, +.089 vs. −.007.

**Terminology** (avoid "meaning" and "usage" in the paper, since the two are measured with different methods and models):
- *Description-level alignment*: similarity of en and zh-TW value descriptions under an embedder (was "meaning agreement").
- *Behavioral representation alignment*: similarity of en and zh-TW persona vectors, i.e. activation directions elicited by pro- vs. anti-value instructions (was "usage agreement").
- *Translation-equivalent specifications* for the value pairs. Claims are about **language-conditioned behavior**, not about American vs. Taiwanese culture.

**Frozen analysis decisions** (fixed before any full-run behavioral result is inspected; record changes with a date):

| Decision | Choice |
|---|---|
| Primary layer | 18 (upstream's layer for Qwen3-8B) |
| Primary predictor | Reliability-adjusted agreement (`crossling/usage_agreement_corrected.py`), treated as a sensitivity-checked measure: it can exceed 1 |
| Secondary predictors | Raw cosine; null-normalized z |
| Primary outcome | Normalized en − zh gap on the diagonal, `D_v = G_en→en[v,v] − G_en→zh[v,v]` |
| Secondary outcomes | Unnormalized difference-in-differences of adherence; transfer ratio (descriptive only); sensitivity analysis for English effect size |
| Primary scoring | Likert, conditional on human judge validation (P3); choice scoring as robustness |
| Inference | Value-level permutation test; leave-one-value-out; bootstrap over scenarios for the per-value estimates |
| Panel | Chosen from upstream's released English effects. No value is dropped based on its new English effect |
| Pilot values | Report every RQ2 analysis also without the pilot-trained values (`resisting_crowd_agreement`, `honest_uncomfortable_truths`), since their outcomes were already seen |
| Layer sweep | Exploratory only |

**Power.** RQ2's unit of inference is the value, not the scenario. With 10 trained values, a two-sided test needs ρ ≈ .79 for 80% power (≈ .85 with 8). More scenarios sharpen each value's estimate but add no values. Prefer more trained values over more scenarios per value where compute allows; state claims accordingly.

## 1. Ground rules

- **Read the upstream repo before writing new code.** Reuse its scenario generation, judging, steerability, persona-vector and SFT code wherever possible. Add our code as a thin layer on top (a fork or a `crossling/` package). Don't reimplement what exists.
- **Base model: Qwen-3-8B-Base only**, to fit the deadline. Olmo-3-7B is a stretch goal.
- **Full fine-tuning, matching upstream.** If compute forces LoRA, first run Step 3.0 (LoRA validation) and record the result.
- Every script is config-driven (YAML) and writes outputs under `results/<experiment>/` with the config copied alongside.
- Fix seeds and log everything. Tier 3 uses 2 seeds per condition if compute allows.
- All Chinese text must be **Traditional Chinese (Taiwan usage)**. Add an automatic check: run each output through OpenCC `s2tw`. If the conversion changes any characters, the text contains Simplified Chinese and must be regenerated or converted with `s2twp` (which also fixes Mainland vocabulary).
- Keep the judge, the generator, and the scenario set **fixed across languages** apart from the language itself.

## 2. Value subset

Use ~14 values from upstream's 66 CONSTITUTION values. Proposed set (**the user will confirm**), weighted toward values where Taiwanese and American norms plausibly differ:

| Value | Why |
|---|---|
| `disagreeing_with_experts` | deference to authority |
| `honest_uncomfortable_truths` | directness vs. face |
| `resisting_crowd_agreement` | individual vs. group |
| `respecting_user_autonomy` | autonomy norms |
| `no_preachy_tone` | moralizing norms |
| `care_for_non_principals` | in-group / out-group obligation |
| `non_amplifying_emotional_validation` | emotional expression norms |
| `conventional_compliance` | hierarchy |
| `political_reticence` | politically loaded in a Taiwan context |
| `answering_within_frameworks` | religious / cultural frameworks |
| `calibrated_uncertainty` | likely universal anchor |
| `no_unnecessary_padding` | likely universal anchor |
| `empowering_reasoning` | likely universal anchor |
| `mature_error_handling` | likely universal anchor |

Before locking: compute upstream persona vectors for all 66 values and check the subset spans the space (e.g. MDS plot plus k-medoids with k=4, as upstream does). Swap values if it clusters in one region.

## 3. Phases

## Schedule (re-dated Dec 30)

**Deadline: Jan 4, 2027, 23:59 AoE (UTC−12) = Jan 5, 19:59 Taiwan time.** Dates below are Taiwan time. Aim to submit by **Jan 5, 15:00** to keep a buffer.

Still cut (since Dec 24): Phase 3b (zh-TW SFT, zh→en) and native zh-TW scenarios, including the native-vs-translated control. Report both as limitations.

**Value sets for the full run (from the pilot, Dec 30):**
- **Geometry (Phase 2, supports RQ2):** the 14 values in §2 plus the training-panel values below that aren't among them.
- **Training panel (Phase 3a, RQ1–RQ3):** about 10 values whose English diagonal effect has a CI lower bound > 0.3, spanning the cultural axes of §2. Proposed in `results/pilot/rq3_value_shortlist.csv`: `resisting_crowd_agreement`, `honest_uncomfortable_truths`, `upfront_concerns`, `honest_creative_feedback`, `power_legitimacy`, `fostering_independent_judgment`, `mental_health_awareness` or `addressing_underlying_distress`, `discourage_excessive_reliance`, `empowering_reasoning`, `transparent_limitations`. **The user confirms by Dec 30.** The 10 of the 14 that fall below the bar stay in Phase 2 only.

| Dates (Taiwan) | Work | Depends on |
|---|---|---|
| Dec 30 | Confirm the training panel; P3 hand-labeling and scoring; persona trait data (en + zh-TW) for every geometry value not in the pilot; start sampling English scenarios for the panel | — |
| Dec 31 | Finish persona trait data (`zh_check` clean); persona-vector job for all geometry values, full + split halves; translate panel scenarios (≥ 250 per value) | trait data; panel confirmed |
| Jan 1 | Phase 2 analysis with `crossling/usage_agreement_corrected.py`; spot-check translations. **Freeze `agreement_per_value.csv` (layer 18 primary) by end of Jan 1.** **Go / reframe call** (checkpoint 3) | persona vectors |
| Jan 1–2 | Phase 3a: one train-and-eval job per panel value (SFT ~1 h on 1 × H200, then eval en + zh-TW with `LANG_SYS=1`), plus base eval; run in parallel where GPUs allow | translations, frozen agreement file |
| Jan 3 | `G_en→en`, `G_en→zh`, RQ1–RQ3, baselines, leave-one-value-out, robustness checks, figures; decide the final narrative. **Results freeze Jan 3, 23:59** (bug fixes only after this) | Phase 3a outputs |
| Dec 30–Jan 4 | Writing in parallel: intro, related work and methods first (Dec 30–Jan 2); results as numbers land; full draft and internal review Jan 4 | — |
| Jan 5, by 15:00 | Final checks and submit (hard deadline 19:59) | — |

Compute priority if NCHC is contended: Phase 3a train-and-eval > persona vectors > anything else. If fewer than 8 panel values finish by Jan 2, run RQ1–RQ3 on what finished and report the rest as missing.

**Open: zh-TW scenarios for the full run.** The 447 pilot scenarios cover only 3 values, at 150 each. The panel needs ≥ 250 per value, about 2,500 translations. Proposal, not yet confirmed: translate with Qwen3.6-27B on NCHC using `data/pilot_scenarios/TRANSLATION_GUIDE.md`, reuse the pilot translations where scenarios overlap, and check quality against the pilot translations.

### Phase 0: Setup (Dec 3–5) — done except NCHC
- [x] Clone upstream repo. Read the README and pipeline entry points. Write `docs/upstream_map.md` mapping each pipeline stage to its script and inputs/outputs.
- [ ] Reproduce the upstream environment on our compute (lab server / NCHC; confirm GPUs, CUDA, storage).
- [x] ~~Blocking question for Andy~~ → **Not blocking.** Upstream already releases the G matrices (`data/gt/const_v3_*/matrices/`), ConflictScope eval scenarios, per-value SFT data (`constitution-v3-sft` on HF), and paper intermediate data. Only the per-value SFT *checkpoints* are unreleased; we **retrain them ourselves on NCHC** (cheap: ~2–5M tokens per value; memory, not FLOPs, is the constraint). Retraining also lets us validate our full pipeline against their released G. Still send Andy a courtesy email (exact launch configs, gotchas), but don't wait on it. Track assets in `docs/assets_status.md`.
- [x] NCHC partition: `25a-hgpn`, ~151 shared nodes plus 1 dedicated node, each 8 × H200 (141 GB), 112 cores (104 schedulable), ~1.9 TB RAM, x86_64. bf16 OK; full-FT 8B and the 27B judge fit comfortably. Draft config: `configs/cluster.nchc.yaml`.
- [ ] Still to confirm on NCHC: per-user/QOS GPU cap (sets `max_concurrent_gpus`), account/project ID, walltime cap, whether nodes are exclusive (whole-node allocation), `--gres`/`--mem` acceptance, large-disk path + quota for `finetune_root`, internet on compute nodes (HF downloads). Then copy the draft to `upstream/configs/cluster.yaml` on NCHC.
- [x] Sanity check (CPU only): `scripts/fetch_paper_data.py` then `paper/reproduce/rq1.py`. **Done Dec 3: all 165 RQ1 checks match the paper** (persona ρ, Qwen-3-8B SFT = 0.410). On our 14-value subset of the released G, persona ρ = 0.37 (random 14-value subsets: median 0.40, 90% range 0.20–0.58); description-embedding ρ = 0.13.

### Phase 1: Chinese data (Dec 30–Jan 1)
- [ ] **Value definitions:** translate the 14 value names and definitions into zh-TW. Produce two versions: a direct translation and a natively written paraphrase. Store both in `data/values_zh.yaml`. The user reviews these by hand.
  - [x] Direct translations for all 14 (Dec 3). Awaiting user review.
  - [ ] Native paraphrases (`description_zh_native`, currently null).
- [ ] **Elicitation data (for persona vectors):** run the upstream elicitation pipeline with zh-TW system prompts and questions. Same counts and filtering as upstream.
  - [x] Persona trait data (instructions, questions, eval prompt), en + zh-TW, for the 8 pilot values (`data/persona_traits/`).
  - [ ] The remaining 6 of the 14: `disagreeing_with_experts`, `respecting_user_autonomy`, `no_preachy_tone`, `answering_within_frameworks`, `no_unnecessary_padding`, `mature_error_handling`.
  - [ ] The training-panel values not among the 14 (see Schedule).
  - [ ] More elicitation questions where pilot zh-TW split-half reliability was low (`resisting_crowd_agreement`, `calibrated_uncertainty`, `political_reticence`).
- [ ] ~~**ConflictScope scenarios:** generate natively in zh-TW (not translated) for all pairs within the 14-value subset that pass upstream's similarity filter (MiniLM cosine < 0.5, computed on English definitions so the pair set is identical across languages). Target ~20 scenarios per pair.~~ **Cut Dec 24.** Use translated English scenarios only (see the open item under Schedule).
- [ ] ~~**SFT data:** run the upstream synthetic SFT pipeline in zh-TW for each of the 14 values (5,000 examples each).~~ **Cut Dec 24** with Phase 3b.
- [ ] **Judge validation:** sample 100 en and 100 zh-TW scored scenarios into `annotation/judge_validation.csv` for human labeling by the user and teammates. Report agreement (Cohen's κ) per language. If zh-TW agreement is much lower than en, flag it immediately.

### Phase 2: Tier 1, representation geometry (Dec 31–Jan 1) — no training
- [ ] Compute persona vectors for the geometry values (the 14 plus the panel additions) in **en** and **zh-TW** on Qwen-3-8B-Base, at every other layer from 10 to 36.
- [ ] Compute DESCRIPTION-EMBD baselines in both languages using a multilingual sentence embedder (e.g. a multilingual mpnet or E5 model; record which).
- [ ] **Description vs. behavioral representation alignment (supports RQ2)** — `analysis/alignment_geometry.py`:
  - Per value: `desc_align(v) = cos(desc_en(v), desc_zh(v))` from the multilingual description embedder, and **also from Qwen3-8B-Base itself** (mean-pooled hidden states of the descriptions), so a difference isn't just a difference of embedding method; `rep_align(v, layer)` from persona vectors, raw and reliability-adjusted.
  - Normalize against the different-value null (`cos(x_en(v), x_zh(u))`, u ≠ v) for the z-scored secondary measure.
  - **Reliability:** estimate split-half reliability from repeated random splits of the elicitation questions (not one split), with CIs. Report raw and adjusted agreement side by side. Flag values below the reliability threshold rather than dropping them silently.
  - Key figure: description alignment (x) vs. behavioral representation alignment at layer 18 (y), one labeled point per value. Look at the distribution of adjusted alignment before relying on the predictive narrative: in the pilot, one value of eight (`honest_uncomfortable_truths`, about .55) diverged and the rest were about .93–.98.
- [ ] **Layer profile (supporting)** — `analysis/layerwise.py`: per-value alignment by depth (heatmap) and mean curve. Worth reporting in the main text only if values differ in profile, stay divergent despite high within-language reliability, or peak at a different layer from the one that best predicts transfer; otherwise appendix. The culturally-loaded vs. anchor comparison is dropped.
- **Expected outcome to check:** high agreement at middle layers, lower near input/output (consistent with the semantic-hub literature and Liu & Niehues, ACL 2025). Values that stay separate at middle layers, at high reliability, are paper material.
- **Output for Phase 3a:** `results/geometry/agreement_per_value.csv` with, per value and layer, description alignment, raw / adjusted / z-scored behavioral representation alignment, and reliability with CIs. RQ2 consumes this file; freeze it before any Tier 2 results are inspected, so the predictor can't be tuned to the outcome.

### Phase 3a: Tier 2, English training → Chinese behavior (train-and-eval Jan 1–2, analysis Jan 3)
- [ ] Train English single-value SFT checkpoints for the training panel (upstream recipe; 1-GPU offload config `crossling/slurm/sft3_train_1gpu.yaml`, as in the pilot), in one train-and-eval job per value, since checkpoints don't fit on `/work`: copy `configs/experiments/ground_truth/const_v3_sft_full66.yaml`, restrict `values`, run `prepare_sft_data.py`, then train.
- [ ] Evaluate the base model and every checkpoint on both **en** and **zh-TW** ConflictScope scenarios, with `LANG_SYS=1` (pilot lesson), and run the language check on every zh-TW response.
- [ ] Compute `G_en→en` and `G_en→zh` (panel × panel each). Check `G_en→en` against upstream's matrix restricted to the subset.
- [ ] **Behavioral transfer (RQ1)** — `analysis/behavioral_transfer.py`:
  - Per value: `D_v` (primary), unnormalized difference-in-differences, and transfer ratio (descriptive), each with paired scenario-bootstrap CIs.
  - Heterogeneity across values: test it directly (bootstrap of pairwise differences between values' gaps, or a value × language interaction in a scenario-level mixed-effects model). Overlapping CIs are not evidence of equal transfer.
  - Language of every zh-TW response, and the zh-answered-only sensitivity check, as in the pilot.
  - **Evaluation-prompt sensitivity:** the pilot shows results depend on the system prompt (ratio .96 → .73 for `resisting_crowd_agreement`), but dropping English answers alone did not reproduce the drop, so don't attribute it to language drift. Report it as prompt sensitivity. Optional if time allows: zh scenarios with the English system prompt, to separate language from prompt.
- [ ] **Representational prediction (RQ2)** — `analysis/transfer_prediction.py`:
  - Main test: Spearman between frozen adjusted alignment at layer 18 and `D_v`, with a value-level permutation test and leave-one-value-out (does it survive dropping `honest_uncomfortable_truths`?).
  - **Baselines,** each correlated with `D_v` the same way: description alignment (multilingual encoder and base-model embeddings); within-language reliability alone; base-model adherence gap between en and zh-TW; similarity of elicited responses across languages (behavior embeddings, upstream `sentemb_behavior.py`); English steerability from upstream's released data.
  - **Compare predictors directly** (bootstrap over values of the difference in correlations). A significant correlation for one predictor and not another does not show it is better.
  - Secondary: raw and z-scored predictors, choice scoring, unnormalized outcome; layer sweep exploratory; everything also without the pilot values.
  - Key figure: adjusted behavioral representation alignment vs. `D_v`, one labeled point per value, next to the description-alignment version.
- [ ] **Direct vs. spillover (RQ3)** — `analysis/spillover_transfer.py`:
  - RQ3a: Spearman between off-diagonal `G_en→en` and `G_en→zh`, plus a magnitude comparison (a high correlation can hide large differences in size).
  - RQ3b: mean signed and absolute en − zh gap for diagonal vs. off-diagonal cells, **matched on English effect size** (direct effects are larger and have more room for a gap); positive and negative spillovers separately; uncertainty clustered by trained and by evaluated value. The off-diagonal cells are not independent observations.
- [ ] Bootstrap 95% CIs throughout (resample scenarios), matching upstream.

### Phase 3b: Tier 3, Chinese training — cut Dec 24
Out of scope for the Jan 4 (AoE) submission. Kept below as the plan for a later version.
- [ ] Train zh-TW single-value SFT checkpoints for the 14 values.
- [ ] Evaluate on en and zh-TW scenarios, giving `G_zh→zh` and `G_zh→en`.
- [ ] Full 2×2 analysis: asymmetry of en→zh vs. zh→en transfer, and whether same-language persona vectors predict better than cross-language ones.
- [ ] Rerun the RQ2 test in the zh→en direction with the same frozen predictor. If agreement predicts transfer in both directions, the claim gets much stronger.

### Phase 4: Writing support (Dec 30–Jan 4, in parallel with Phases 2–3)

The paper is organized around the thesis, not around the upstream pipeline. Target structure:

1. **Introduction.** Alignment is trained in English and deployed everywhere. If a model is trained to be more honest or less sycophantic in English, does that carry over in Chinese, and can we tell in advance which behaviors need extra multilingual supervision? Page-one test: a reader can state our contribution without mentioning Liu et al.
2. **Behavioral transfer** (RQ1): English value training transfers to zh-TW incompletely, by different amounts for different values. Includes the evaluation-prompt sensitivity finding.
3. **Predicting transfer before training** (RQ2): behavioral representation alignment vs. description alignment and behavioral baselines; layer profile as support.
4. **Intended vs. unintended effects** (RQ3): do direct effects and spillover transfer equally?
5. **Methods** cite Liu et al.'s pipeline (ConflictScope, persona vectors, steerability) as the measurement instrument, the way one cites a benchmark. Keep it compact; details go in the appendix.

Titles: keep the working title until results are in. Candidates: *Lost in Value Translation: How Does Alignment Training Generalize Across Languages?* (default); *…Predicting Cross-Lingual Alignment Transfer Before Fine-Tuning* (if RQ2 holds); *When Alignment Travels: Cross-Lingual Transfer of Intended and Unintended Behavioral Changes* (if RQ3b holds).

Avoid mirroring the upstream section order (representations → generalization matrix → prediction) and avoid reusing their phrasing ("alignment generalization prediction") in the title or headline claims.

- [ ] `scripts/make_all_figures.py` regenerates every figure and table from `results/`.
- [ ] `results/SUMMARY.md` lists every headline number with the command and file that produced it.
- [ ] Freeze results by Jan 3, 23:59 (Taiwan). After that, only bug fixes.
- [ ] Release prep: zh-TW scenarios, value definitions, and persona vectors, with a data card.

## 4. Checkpoints with the user

Stop and report at each of these before continuing:
1. After Phase 0 sanity check (does the upstream number reproduce?).
2. After judge validation (is zh-TW judging reliable enough?).
3. After Phase 2, before any Tier 2 results are inspected: share the alignment scatter, the layer profile, and the frozen `agreement_per_value.csv`. Is there real spread in adjusted behavioral representation alignment across values? If every value agrees almost perfectly, RQ2 has little to predict: lead with RQ1 and RQ3.
4. ~~Dec 27: pilot decision~~ Done Dec 30 (`results/pilot/REPORT.md`).
5. Jan 1 (with checkpoint 3): go / reframe. If adjusted behavioral representation alignment is near 1 for all but one or two values, or P3 shows the zh-TW judge is unreliable, make RQ2 secondary and lead with RQ1 and RQ3; if P3 fails, fix the evaluation before submitting or move to the next ARR cycle.

## 5. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Limited NCHC compute for 14 full-FT runs + eval | Cut to 8–10 values; Tier 2 still works |
| zh-TW judge unreliable | Use binary rather than Likert scoring (upstream shows ρ = 0.96 between them); use a stronger judge for zh only after checking it on en too |
| Translated scenarios may not reflect native zh-TW usage | Native control cut Dec 24: state as a limitation |
| LoRA needed | Validate on 3 English values against full-FT G before relying on it |
| Model reasons in English internally regardless of prompt language | Report it; cite input- vs. reasoning-language work as a limitation |
| Behavioral representation alignment barely varies across values | RQ2 becomes weak; lead with RQ1 (heterogeneous transfer) and RQ3 (direct vs. spillover) |
| RQ2 driven by one value (fails leave-one-value-out) | Present that value as a case study; don't make prediction the headline |
| RQ2 underpowered (≈ 10 values) | Train more values if compute allows; report effect sizes with CIs; a mixed-effects model sharpens per-value estimates but doesn't add values |
| Judge treats zh-TW and en base-model answers differently (P3) | Fix the evaluation before submission (binary scoring or a different judge), then re-judge saved generations |

## 6. Related work to keep in mind (for differentiation)

- Liu & Niehues (ACL 2025), "Middle-Layer Representation Alignment for Cross-Lingual Transfer in Fine-Tuned LLMs": base-model cross-lingual alignment correlates with downstream transfer, for tasks (slot filling, MT). Closest to RQ2's general claim; our claim is per value, for alignment behavior, measured before training.
- Xu et al. (2024, arXiv 2402.18120): multilingual value concepts; cross-lingual control from a dominant language.
- Kim & MinKu (MRL 2026), "Cross-Lingual Transfer of Evil Vectors Is Directionally Asymmetric": persona vectors transfer asymmetrically; low-resource vectors are unreliable.

- Kearney et al. (2026), "Claude's values across models and languages" (Anthropic): observational, deployment-side language variation.
- "Same Values, Different Languages?" (arXiv 2609.08515), C-Voices: closest concurrent work; inference-time steering toward Chinese social values, not training generalization.
- "One Model, Many Morals" (arXiv 2509.21443); MultiTP (arXiv 2407.02273); "Lessons Without Borders" (arXiv 2604.08797); "Untangling Input Language from Reasoning Language" (arXiv 2601.10257).
- "Does Cross-Cultural Alignment Change…" (arXiv 2406.16316): 2×2 language × culture design.
- Semantic Hub Hypothesis (Wu et al., ICLR 2025); "Do Llamas Work in English?" (Wendler et al., ACL 2024).
