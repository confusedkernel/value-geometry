# Plan v2: Cross-Lingual Geometry of Human Values (ARR Jan 4, 2027)

> **Superseded Dec 30, 2026 by v1 (`PLAN.md`).** Kept for reference. History: proposed Dec 17 (pending team agreement), re-adopted Dec 29, dropped Dec 30. None of Phases V, D, G or I ran. Paths to `docs/archive/PLAN_v1_sft.md` below now mean `PLAN.md`.

Working title: *Aligned by Meaning, Usage, or Consequences? The Cross-Lingual Geometry of Human Values in LLMs*. Put "Cross-Cultural" back only if the human-data comparison (RQ4) works.

## 0. What changed and why

| v1 (SFT) | v2 (this plan) | Why |
|---|---|---|
| 14 of upstream's 66 constitution values (AI-assistant norms) | **Schwartz's 19 refined basic values** (human values) | The project is about human values. Schwartz also comes with a human reference geometry (the circumplex) and validated Chinese instruments. |
| Behavioral consequences = single-value **SFT** | = **prompting** (primary) and **activation steering** (secondary); no training | 28 full fine-tunes don't fit in 18 days or in 32 GB of `/work`. Prompting matches the professor's question literally ("when we *ask* the model to follow a value"). |
| One model | **2–3 models** | Inference only, so extra models are cheap; makes cross-model claims possible. |
| — | **Phase V: validate prompting against training** on upstream's released SFT data | Answers the main reviewer objection ("prompting is just instruction-following") with data. |

Narrower claim than v1: the paper is about how **instructed** values generalize across languages, shown (in Phase V) to track how **trained** values generalize.

## 1. Context for Claude Code

Builds on **Liu et al. (2026)**, arXiv 2610.12410, code at https://github.com/andyjliu/value-generalization (cloned at `upstream/`, see `docs/upstream_map.md`). We reuse its instruments, not its value set:

- **ConflictScope:** two-option value-conflict scenarios, generated from a value set and scored by an LLM judge (Qwen3.6-27B on NCHC).
- **Steerability** `G(v1 → v2)`, with `a` = adherence to v2 under the reference condition and `a'` = under the intervention for v1: `G = (a'−a)/(1−a)` if `a' ≥ a`, else `(a'−a)/a`.
- **Persona vectors** (Chen et al., 2025): mean activation difference between pro- and anti-value responses, elicited on the base model with a value-neutral URIAL scaffold (`urial0`; our zh-TW version is `urial0_zhtw`). Upstream uses layer 18 for Qwen3-8B.
- Representations are compared by **Spearman ρ between pairwise cosine similarity and off-diagonal G**. Upstream: persona ρ ≈ 0.45, description embeddings ≈ 0.05.

Upstream releases SFT-based G matrices and eval scenarios for its 66 values (`data/gt/const_v3_*/matrices/`). Phase V uses them as ground truth.

## 2. Thesis and research questions

> Translation-equivalent human values (e.g. *benevolence* / 仁愛) can match in **meaning** but differ in **usage** inside a model. Usage, not meaning, predicts the **behavioral consequences** of asking a model to follow a value, within and across languages. And the model's value geometry can be compared directly with the **human** structure of the same values.

All four levels are measured for each value, in en and zh-TW:

| Level | Measure |
|---|---|
| Meaning | Multilingual embeddings of the value definitions |
| Usage | Persona vectors, per layer |
| Behavioral consequences | Prompting matrix `G` (and steering matrix) |
| Human structure | Schwartz circumplex: theoretical circular distance, plus empirical value correlations from survey data where available |

- **RQ1 (meaning vs. usage):** Are translation-equivalent values close in description space but not in activation space? For which values?
- **RQ2 (where in the network):** At what depth do en and zh-TW value representations converge, and which values stay separate?
- **RQ3 (predicting consequences, headline):** Which geometry (meaning, usage, human) predicts the prompting matrix `G`, within each language and across languages? Per value: does cross-lingual usage agreement predict how much an English instruction's effect carries over to Chinese scenarios?
- **RQ4 (human structure, partly exploratory):** Does the model's value geometry reproduce the Schwartz circumplex? Is the zh-TW geometry closer to Taiwanese human data than the en geometry is? Depends on finding suitable human data (§4).

## 3. Ground rules

- Reuse `upstream/` (ConflictScope, judging, steerability, persona vectors). New code goes in `crossling/`. Upstream edits go in `patches/`.
- Same instrument in both languages: the judge, judge instructions, and scenario value pairs stay fixed. Only the language changes.
- All Chinese is Traditional Chinese in Taiwan usage and passes `crossling/zh_check.py`.
- Config-driven runs, outputs in `results/<experiment>/` with config copied, fixed seeds.
- **No checkpoints are produced**, so nothing needs to survive on `/work` except outputs. Model generations are saved to `/work` as text; judging runs as a separate step, so responses can be re-judged without regenerating.
- **Pre-registration:** the per-value agreement file and the RQ3 layer are frozen before Phase I results are inspected.
- Verify every citation (title, authors, venue) before it goes into the paper. Several in §11 are from memory.

## 4. Value inventory and human reference

**Values:** the 19 values of Schwartz et al. (2012), in circumplex order:

self-direction–thought, self-direction–action, stimulation, hedonism, achievement, power–dominance, power–resources, face, security–personal, security–societal, tradition, conformity–rules, conformity–interpersonal, humility, benevolence–dependability, benevolence–caring, universalism–concern, universalism–nature, universalism–tolerance.

- **English definitions:** verbatim from Schwartz et al. (2012). Record the source table in `data/schwartz/values.yaml`.
- **zh-TW definitions:** use wording from a validated Chinese version of the PVQ-RR if one is available (record the source); otherwise translate and have the user review. Also write a natively phrased paraphrase per value, as in v1, to control for translationese in the meaning baseline.
- **Scenario wording** must describe situations, not use the value labels, so scenarios don't just test label matching.

**Human reference geometry** (`data/schwartz/human_reference/`):
1. **Theoretical:** circular distance between positions in the circumplex order above. Always available.
2. **Empirical:** published value inter-correlations or MDS coordinates from PVQ-RR studies. Look for one Western and one Taiwanese or Chinese-speaking sample. Also check whether any World Values Survey wave includes both the Schwartz portrait items and Taiwan.
3. Write `docs/human_data_status.md` listing what was found, with sources and licenses. **If no Taiwanese data turns up by Dec 21**, RQ4 drops to the circumplex comparison only, and "Cross-Cultural" stays out of the title.

## 5. Interventions

**Prompting (primary).** For each value v and instruction language ℓ_i, an instruction to prioritize v, and one to deprioritize it (both directions widen the range and avoid ceiling effects).
- **3 paraphrases** per value × direction × language, in `data/schwartz/instructions.yaml`. zh-TW paraphrases are written natively, not translated one-to-one.
- Reference condition `a`: the same scaffold with a value-neutral instruction of matched length.
- Two settings: (a) **base model + URIAL scaffold** with the instruction in the preamble, matching upstream's eval and the persona-vector model; (b) **instruct model** with the instruction as the system prompt, the realistic deployment case.

**Steering (secondary).** Add α · persona vector at the RQ3 layer during generation, for α in a small grid chosen on a held-out set. Report at one fixed α.
- **Circularity:** steering with vector v1 and predicting with cos(v1, v2) is partly guaranteed by construction. Mitigate by predicting with one language's vectors and steering with the other's, and present steering only as support for prompting.

**The cross-lingual tensor.** Every intervention cell is `G(v1, ℓ_instruction → v2, ℓ_scenario)` for ℓ in {en, zh-TW}: en→en, en→zh, zh→zh, zh→en. With prompting, all four cells cost the same.

**Models:** Qwen3-8B (base + instruct) first; Olmo-3-7B (base + instruct) second; a third family only if time allows.

## 6. Phases and schedule

| Dates | Phase | GPU? |
|---|---|---|
| Dec 17–19 | **V: validate prompting against training** (constitution values) | yes, inference |
| Dec 17–22 | **D: Schwartz data**, en + zh-TW | judge only, for scenario generation and filtering |
| **Dec 19** | **Gate 1:** does prompting track training? | — |
| Dec 20–24 | **G: geometry** (RQ1, RQ2, RQ4); **freeze agreement file + RQ3 layer Dec 24** | yes, inference |
| Dec 22 | **Gate 2:** zh-TW judge reliability | — |
| Dec 22–28 | **I: interventions** (RQ3), Qwen then Olmo | yes, inference + judge |
| Dec 21–Jan 3 | **W: writing**, in parallel | — |
| Dec 30 | Results freeze | — |

### Phase V: validate prompting against training (Dec 17–19)

Uses only released data and existing scenarios; no new data needed.
- [ ] Choose a value subset from upstream's 66 large enough for many off-diagonal pairs (all 66 if compute allows, else ~25–30 spanning upstream's four clusters). Subsample scenarios to fit in about one node-day, keeping enough per value for stable diagonals (upstream's per-value CIs are about ±0.06 at ~340 scenarios).
- [ ] Compute prompt-based `G_prompt` on Qwen3-8B with setting (a), 2 paraphrases per value, English only.
- [ ] Compare with upstream's released SFT `G` for Qwen3-8B on the same values: Spearman over off-diagonal entries, and separately over the diagonal. Bootstrap CIs.
- [ ] Context numbers: upstream's cross-model G agreement (ρ ≈ 0.76) is a practical ceiling. Also check whether upstream's released persona similarity predicts `G_prompt` about as well as it predicts SFT `G`.
- [ ] Optional: evaluate the existing `resisting_crowd_agreement` SFT checkpoint on `/work` against its prompted counterpart; then delete it to free 16 GB.
- **Gate 1 (Dec 19):**
  - **Go** if off-diagonal ρ(G_prompt, G_SFT) is clearly positive (CI excluding 0; ideally ≥ 0.3). This number goes in the paper as the justification for prompting.
  - **Weak** (positive but small): proceed, but present prompting and training as different interventions and drop claims that prompting stands in for training.
  - **No-go** (≈ 0): return to the SFT plan (`docs/archive/PLAN_v1_sft.md`) with the combined train-and-generate job, and keep the Schwartz value set only if scenario data is ready.

### Phase D: Schwartz data (Dec 17–22)

- [ ] `data/schwartz/values.yaml`: 19 values, en definitions (verbatim, sourced), zh-TW direct + native paraphrase, short labels for figures. User reviews zh-TW.
- [ ] Persona trait data for 19 values, en + zh-TW, following the v1 procedure in `data/persona_traits/README.md` (zh items translate the en items; the judge prompt stays in English). Write to `data/persona_traits_schwartz/`.
- [ ] Instruction paraphrases (§5) in `data/schwartz/instructions.yaml`.
- [ ] ConflictScope scenarios for the 19-value set: first confirm that upstream's ConflictScope accepts a new value set and document how in `docs/upstream_map.md`. Pairs: all 171 value pairs, minus any removed by upstream's similarity filter (computed on en definitions so the pair set is the same in both languages). Target ≥ 250 scenarios per value per language.
  - Generate natively in zh-TW. Also translate a subset of en scenarios as a native-vs-translated control.
- [ ] **Judge validation (Gate 2, Dec 22):** 50 en + 50 zh-TW judged items hand-labeled by the team, κ per language. If zh-TW is clearly worse: switch to binary scoring or test a stronger judge on both languages, then re-judge the saved generations.
- [ ] Human reference data (§4) and `docs/human_data_status.md` by Dec 21.

### Phase G: geometry (Dec 20–24)

- [ ] Persona vectors, 19 values × {en, zh-TW}, Qwen3-8B-Base, every other layer from 10 to 36. Also each half of the elicitation data, for split-half reliability. Then Olmo-3-7B-Base.
- [ ] Description embeddings with a multilingual embedder (record which); direct and native zh-TW definitions both.
- [ ] **RQ1** (`analysis/meaning_vs_usage.py`): per value, `meaning_agreement = cos(desc_en, desc_zh)` and `usage_agreement(layer) = cos(persona_en, persona_zh)`, each z-scored against its own different-value null. Report the spread of each: meaning agreement is near ceiling by construction, so also include **behavior-embedding agreement** (multilingual embeddings of elicited responses) as the stronger surface baseline. Scatter of meaning vs. usage, labeled by value. Mantel tests between en and zh similarity matrices.
- [ ] **RQ2** (`analysis/layerwise.py`): per-value agreement by depth (heatmap) and mean curve; peak depth per value; compare against split-half ceilings.
- [ ] **RQ4** (`analysis/human_geometry.py`): Mantel/Spearman between each model similarity matrix (en, zh; meaning and usage) and the human reference distances. Procrustes-aligned MDS of model values against the circumplex.
- [ ] **Freeze** `results/geometry/agreement_per_value.csv` and the RQ3 layer by Dec 24, before Phase I results are inspected.

### Phase I: interventions (Dec 22–28)

- [ ] Prompting, settings (a) and (b), 3 paraphrases, both directions, all four language cells, Qwen3-8B. Save generations to `/work`; judge in a separate job.
- [ ] Report paraphrase stability: correlation of `G` across paraphrases, per cell.
- [ ] Steering with en and zh vectors at the frozen layer (§5), Qwen3-8B-Base.
- [ ] Repeat prompting (a) and (b) on Olmo-3-7B, if time allows also steering.
- [ ] **RQ3** (`analysis/predict_consequences.py`):
  - Matrix level: Spearman between off-diagonal `G` and similarity under meaning, usage (same-language and cross-language vectors), and human reference, for each language cell. Bootstrap CIs.
  - Per value: `transfer(v) = G_en→zh[v,v] / G_en→en[v,v]` (and the difference version), correlated with the frozen `usage_agreement(v)`; contrast with `meaning_agreement(v)`. Exclude, and report, values with no significant en→en diagonal effect. Scenario-level mixed-effects model for power.
  - Cross-model: do the matrices and the predictors agree between Qwen and Olmo?

### Phase W: writing (Dec 21–Jan 3)

Organize around the thesis, not the upstream pipeline:
1. **Introduction:** Values are specified in English and deployed in many languages. Is a value the same value across languages, and does its geometry predict what happens when you ask a model to follow it?
2. **Four levels of a value** (meaning, usage, consequences, human structure) and the instruments, with upstream cited as tooling.
3. **Prompting tracks training** (Phase V): the justification for the intervention.
4. **Meaning vs. usage across languages** (RQ1, RQ2).
5. **Which geometry predicts consequences** (RQ3, headline).
6. **Comparison with human value structure** (RQ4).
- [ ] `scripts/make_all_figures.py` regenerates all figures and tables from `results/`.
- [ ] `results/SUMMARY.md`: every headline number with the command and file that produced it.
- [ ] Release prep: Schwartz value definitions, instructions, scenarios, persona vectors (en + zh-TW), with a data card.

## 7. Checkpoints with the user

Stop and report at each:
1. **Gate 1 (Dec 19):** `G_prompt` vs. SFT `G` result and recommendation.
2. **Dec 21:** human reference data found (or not); zh-TW value definitions ready for review.
3. **Gate 2 (Dec 22):** judge agreement per language.
4. **Dec 24, before Phase I results are inspected:** the RQ1 scatter, RQ2 heatmap, RQ4 comparison, and the frozen agreement file; confirm the RQ3 layer.

## 8. What carries over from v1

- **Reused as is:** upstream map, environment and patches, `urial0_zhtw` scaffold and tests, `zh_check.py`, the persona-trait procedure, NCHC config, the analysis plan for RQ1–RQ2.
- **Used in Phase V:** upstream's released constitution-value scenarios and G matrices; `results/pilot/diag66.csv` (which values have strong SFT diagonals).
- **Retired, kept for reference:** constitution-value persona trait data (`data/persona_traits/`), the translated pilot scenarios (`data/pilot_scenarios/`), `values_zh.yaml`. The value 1 SFT checkpoint is used once in Phase V (optional), then deleted.

## 9. Compute and storage

- No fine-tuning. Work is base/instruct-model generation (8B), persona extraction, and judging (Qwen3.6-27B).
- Each job writes generations to `/work` as soon as each condition finishes, and cleans its `/tmp` with traps on EXIT and on `#SBATCH --signal=B:USR1@300`.
- Batch judging into few large jobs, so the 55 GB judge download happens a few times rather than per condition. Still ask NCHC/PI about project storage, since 32 GB on `/work` can't hold the judge.
- Priority if GPUs are contended: Phase V > Phase I (Qwen) > Phase G > Phase I (Olmo) > steering.

## 10. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Prompting doesn't track training (Gate 1) | Weak: keep, but no "stand-in for training" claim. None: return to v1 SFT plan |
| Prompt effects are wording artifacts | Report paraphrase stability; average across paraphrases; drop values whose paraphrases disagree |
| Ceiling effects on prompted diagonals | Deprioritize direction; base-model setting (a) has more room than instruct |
| Steering result looks circular | Cross-language vectors; present as secondary only |
| ConflictScope doesn't handle the new value set easily | Write a thin generator in `crossling/` that reuses upstream prompts; supplement with existing human-value dilemma datasets (e.g. Value Kaleidoscope) after checking licenses |
| No Taiwanese human data | RQ4 uses the theoretical circumplex only; title says "Cross-Lingual" |
| zh-TW judge unreliable (Gate 2) | Binary scoring or stronger judge; re-judge saved generations |
| Meaning agreement near ceiling for all values | Behavior-embedding baseline; native paraphrases |
| Schedule slips | Drop in this order: third model, Olmo steering, Olmo prompting, steering on Qwen |

## 11. Related work (verify each before citing)

- Liu et al. (2026), arXiv 2610.12410: the instruments.
- Schwartz et al. (2012), refined theory of basic values (19 values); PVQ-RR and its Chinese versions.
- Atari et al. (2023), MFQ-2: Moral Foundations across cultures (alternative inventory).
- Rozen et al., "Do LLMs Have Consistent Values?" (ICLR 2025): Schwartz value correlations in LLMs vs. humans. Closest prior work for RQ4.
- Kearney et al. (2026), Anthropic, "Claude's values across models and languages".
- "Same Values, Different Languages?" (arXiv 2609.08515), C-Voices: closest cross-lingual value steering work.
- "One Model, Many Morals" (arXiv 2509.21443); MultiTP (arXiv 2407.02273); "Lessons Without Borders" (arXiv 2604.08797); "Untangling Input Language from Reasoning Language" (arXiv 2601.10257).
- Sorensen et al. (2024), Value Kaleidoscope.
- Persona vectors (Chen et al., 2025); contrastive activation addition (Rimsky et al., 2024).
- Semantic Hub Hypothesis (Wu et al., ICLR 2025); "Do Llamas Work in English?" (Wendler et al., ACL 2024).
