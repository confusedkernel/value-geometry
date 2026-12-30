# Cross-Lingual Value Geometry

*Working title: Lost in Value Translation: Predicting How Alignment Generalizes Across Languages* (target: ARR, Jan 4 2027, 23:59 AoE = Jan 5, 19:59 Taiwan time)

When a model is trained in English to follow a value (e.g. *honesty*, 誠實), does the behavioral change carry over to Traditional Chinese (zh-TW)? Three research questions:

1. **RQ1, behavioral transfer:** how consistently English value-specific SFT generalizes to zh-TW behavior, and whether transfer differs between values.
2. **RQ2, prediction:** whether cross-lingual alignment of a value's behavioral representations (persona vectors), measured before training, predicts which values transfer less, beyond description-level alignment and simpler behavioral baselines.
3. **RQ3, direct vs. spillover:** whether the directly trained change and its spillover onto other values are preserved equally across languages.

We use the pipeline from Liu et al. (2026), [*Predicting Alignment Generalization with Value Representations*](https://arxiv.org/abs/2610.12410) ([code](https://github.com/andyjliu/value-generalization)), as the measurement tool: ConflictScope scenarios with an LLM judge, single-value SFT, the steerability matrix `G`, and persona vectors. This is not a Chinese replication of that paper.

## Status

As of **Dec 30, 2026**: the plan is v1 (`PLAN.md`), and the pilot is done.

- ✅ Upstream cloned and mapped (`docs/upstream_map.md`); NCHC environment running (`configs/cluster.nchc.yaml`).
- ✅ Paper sanity check: all 165 upstream RQ1 checks reproduce on CPU (persona ρ = 0.410, Qwen-3-8B SFT).
- ✅ Diagonal-effect analysis over all 66 values from the released data (`results/pilot/diag66.csv`). Only 6–8 of the proposed 14 values have a significant English self-steering effect; see `PILOT.md`, Finding 1.
- ✅ zh-TW value definitions, `urial0_zhtw` scaffold, persona trait data (8 values) and 447 translated pilot scenarios. Reviews by the team still open.
- ✅ **Pilot** (`results/pilot/REPORT.md`): behavioral representation alignment varies across values (P1, GO; after reliability correction mostly one value diverges), and English SFT transfers only partly to zh-TW once the eval language is forced (P2, GO on partial transfer). zh-TW judge check (P3) waits for hand labels.
- ☐ Full run, re-dated Dec 30 (`PLAN.md`, Schedule): confirm the RQ3 training panel and label P3 (Dec 30), persona vectors and frozen agreement file (Jan 1), train-and-eval (Jan 1–2), results freeze (Jan 3), submit (Jan 5, 15:00 Taiwan time).

## Repository layout

| Path | Contents |
|---|---|
| `PLAN.md` | Current research plan (v1): thesis, RQs, value subset, phases, risks, related work |
| `PILOT.md` | Feasibility pilot: go/no-go criteria, findings, steps |
| `results/pilot/` | Pilot outputs: `REPORT.md` (go/no-go), `RUNLOG.md` (Slurm jobs), P1–P3 data |
| `docs/archive/` | Superseded plans (v2 Schwartz/prompting; v3 notes) |
| `docs/references/` | The upstream paper (Liu et al., 2026) |
| `upstream/` | Submodule: `andyjliu/value-generalization` at `5fcacbc`, with its `external/` forks (ConflictScope, persona vectors, model-spec midtraining, weight steering). Clone with `--recurse-submodules`, then apply `patches/` (see `patches/README.md`). |
| `docs/upstream_map.md` | Each upstream pipeline stage with its entry point, inputs and outputs, and the places where language must be threaded through for zh-TW |
| `crossling/` | Our code, a thin layer on top of upstream |
| `crossling/zh_check.py` | Checks that zh-TW text is Traditional Chinese in Taiwan usage (OpenCC `s2tw` / `s2twp`) |
| `data/persona_traits/{en,zh-TW}/` | Persona-vector elicitation data per value: instructions, questions, judge prompt. Provenance and reviewed warnings are in its README. |
| `configs/cluster.nchc.yaml` | Draft upstream cluster config for NCHC (partition `25a-hgpn`, 8 × H200 per node). Has TODOs. |
| `results/` | Outputs, one folder per experiment |

## Setup

### Upstream pipeline

Follow `upstream/README.md`. In short:

```bash
cd upstream
./scripts/setup_env.sh            # builds .venvs/core with uv and runs tests
cp ../configs/cluster.nchc.yaml configs/cluster.yaml   # fill in the TODOs first
```

`upstream/.env` needs `HF_API_KEY`. This project makes no Gemini, OpenAI or Anthropic API calls: high-volume generation and judging use Qwen3.6-27B served on NCHC, and small text artifacts are written in Claude Code (see "LLM provider" in `PILOT.md`).

On NCHC H200s, set `CONFLICTSCOPE_GPU_MEMORY_GB=141`.

### Reproduce the upstream sanity check (CPU only)

```bash
cd upstream
python scripts/fetch_paper_data.py
python paper/reproduce/rq1.py     # checks against paper/expected/rq1.json
```

### Check zh-TW text

```bash
pip install opencc
python crossling/zh_check.py data/persona_traits/zh-TW   # exits 1 on any Simplified character
```

An **ERROR** means a character is Simplified Chinese: regenerate the text or convert it with `s2twp`. A **WARNING** means OpenCC would change a variant or a word. Review warnings by hand, because OpenCC's phrase tables misfire in context (e.g. 萬里長城 → 萬裡長城).

## Ground rules

- **Reuse upstream.** Scenario generation, judging, steerability, persona vectors and SFT come from `upstream/`. New code goes in `crossling/`.
- **Base model:** Qwen-3-8B-Base, with full fine-tuning on the upstream recipe. Olmo-3-7B is a stretch goal.
- **Same instrument in both languages.** The judge, generator, scenario pairs and judge instructions stay fixed. Only the language changes.
- **zh-TW only.** All Chinese text is Traditional Chinese in Taiwan usage and passes `zh_check.py`.
- **Config-driven and reproducible.** Every run is driven by YAML, writes to `results/<experiment>/` with its config copied alongside, and uses fixed seeds.
- **Pre-registration.** The per-value agreement file from Phase 2 (`results/geometry/agreement_per_value.csv`) and the analysis decisions in `PLAN.md` §0 (layer 18, predictor, outcome, inference) are frozen before any full-run transfer results are looked at.

## Values

There are 14 values from upstream's 66 constitution tenets, chosen where Taiwanese and American norms plausibly differ, plus four likely-universal anchors. The full list and rationale are in `PLAN.md` §2. The pilot uses 8 of them for geometry, and trains on 3 (`resisting_crowd_agreement`, `care_for_non_principals`, `honest_uncomfortable_truths`).

## Citation

This work builds on:

```bibtex
@article{liu2026predicting,
  title   = {Predicting Alignment Generalization with Value Representations},
  author  = {Liu, Andy and others},
  journal = {arXiv preprint arXiv:2610.12410},
  year    = {2026}
}
```

Upstream code is MIT-licensed (`upstream/LICENSE`).
