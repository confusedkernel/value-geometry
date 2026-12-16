# Upstream map: `andyjliu/value-generalization`

Cloned at `upstream/` (commit `5fcacbc`, with submodules). Everything runs through the `valuegen` CLI (`src/valuegen/cli.py`), which submits SLURM jobs and drives the forks in `external/`.

## Setup

| Step | Command / file | Notes |
|---|---|---|
| Environment | `./scripts/setup_env.sh` | Uses `uv`, builds `.venvs/core` and runs tests. **Linux + CUDA only**: it pins `vllm` with a CUDA-only `torchcodec` wheel, so resolution fails on macOS (checked Dec 3; `upstream/.venvs/core` on the Mac is empty). Build it on NCHC. Locally, analysis and template tests run in a light env (numpy, scipy, pandas, pyarrow, pyyaml, jinja2, pytest, opencc, huggingface_hub) with `PYTHONPATH=upstream/src`. `--msm` is needed only to *generate* new SFT data (Phase 3b zh-TW). |
| Secrets | `.env` | Needs `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `HF_API_KEY`. Gemini is the persona-pair generator and judge. |
| Cluster | `configs/cluster.yaml` (from `.example`) | `paths.repo`, `paths.finetune_root` (large disk), SLURM partition/QOS, `gpu_type`, `max_concurrent_gpus`. Has options for exclusive-node clusters and walltime caps; check whether NCHC needs them. |

## Pipeline stages

| Stage | Entry point | Inputs | Outputs | Our use |
|---|---|---|---|---|
| **Reproduce paper (CPU)** | `scripts/fetch_paper_data.py` → `paper/reproduce/rq1.py` | HF `paper-data` | `paper/out/`, checked against `paper/expected/rq1.json` | **Phase 0 sanity check** (persona ρ ≈ 0.41, Qwen SFT) |
| Eval scenarios | `scripts/fetch_eval_inputs.py` | HF `conflictscope-eval-constitution-tenets-v3` | `data/scenarios/const_v3_cs/` (11,188 scenarios, all 66 tenets) | English eval set; subset to our 14 values' pairs |
| New scenario pool | `evaluation.pool:` block in a GT config → `ground_truth/scenario_pool.py` → `external/conflictscope/src/{generate,filter}_scenarios.py` | value set JSON | `data/scenarios/{value_set}/{pool_id}/{train,test}/` | **zh-TW native scenarios** (Phase 1). Example: `tests/fixtures/configs/conflictscope_pairs_smoke.yaml` |
| SFT data (released) | `scripts/prepare_sft_data.py -c <cfg>` | HF `constitution-v3-sft` (5,000 rows per tenet) | `datasets/{tenet}/dataset.jsonl` under finetune_root | English Phase 3a |
| SFT data (generate) | `intervention.method: model_spec_aft` (`ground_truth/model_spec_aft.py`, fork `external/model_spec_midtraining`) | value descriptions + generator (`Qwen/Qwen3.6-27B`, served locally) | same layout | **zh-TW SFT data** (Phase 3b); needs `--msm` env |
| Train + eval (GT) | `valuegen gt run -c configs/experiments/ground_truth/const_v3_sft_full66.yaml` | datasets + scenarios | checkpoints (deleted per wave), `data/gt/<gt_id>/matrices/*.npy` | Phase 3a; copy config and set `values:` to our 14 |
| Training impl | `ground_truth/training.py`, `interventions.py` | — | — | Full FT, 8-GPU FSDP (`configs/fsdp/full_shard.json`), bf16, max_length 2048, 3h limit per tenet |
| Evaluation impl | `ground_truth/evaluation.py`, `evals/conflictscope.py`, fork `external/conflictscope/src/evaluate_models.py` | checkpoint, scenarios | per-scenario CSVs | Judge is `Qwen/Qwen3.6-27B` on 8 GPUs (400G memory); candidate on 1 GPU |
| Steerability G | `ground_truth/matrices.py`, `analysis/steerability.py` | eval CSVs + base CSV | `*_likert_normalized.npy` (the paper's metric), `*_raw.npy`, `*_values.json` | Rows are the trained value, columns the evaluated value |
| Base denominator | `urial0` scaffold (`training.py:207`) | Qwen3-8B-Base | `Qwen3-8B-Base_urial0_base.csv` | Base model is evaluated through URIAL zero-shot. **Needs a zh-TW URIAL preamble** for Chinese eval. |
| Elicitation data | `valuegen data build` (`elicitation/adapters/persona.py`) → fork `external/persona_vectors/data_generation/prompts.py`, `run_pipeline.py` | value set; Gemini generator and judge | pairs artifact | **zh-TW elicitation** (Phase 1): the prompts are where language goes in |
| Persona vectors | `valuegen predict --method persona --value-set ... --model ...` (`predictors/persona.py`, fork `generate_vec.py`) | pairs artifact + model | `[n_layers, hidden]` per value; cosine grid under `data/similarity/persona/...` | Phase 2. Base-model arm uses `chat_template_family=urial0` and is pinned to layer 18 (Qwen). |
| Description embeddings | `predictors/sentence_emb.py` | value descriptions | similarity grid | Upstream uses `all-mpnet-base-v2`, which is English-only. **Swap in a multilingual model** for zh-TW. |
| Correlate / cluster | `valuegen analyze correlate --target <G.npy> --pred <sim.npy>`; `analyze cluster --methods kmedoids,mds,...` | matrices | ρ, MDS maps | Phase 2/3 analyses and the 14-value spanning check |
| Mantel test | `analysis/steerability.py:239` `mantel()` | two matrices | statistic | Reuse for the en vs. zh-TW geometry test |
| Full regen scripts | `paper/regenerate/{gt,rq1}.sh` via `valuegen controller` | — | — | The headers list hardware needs and exact recipes (rq1.sh has the Gemini pair params) |

## Released assets (no need to ask the upstream authors)

- G matrices: `data/gt/const_v3_sft_full66-d9607bca37b2/matrices/` (Qwen3-8B SFT, 66×66) plus DPO, OLMo and 30B variants.
- HF `value-generalization/*`: SFT data, DPO pairs, eval scenarios, neutral-SFT checkpoints, paper data.
- **Not released:** per-tenet SFT checkpoints. We retrain them.

## Our 14 values

All 14 proposed values exist in `value_sets/constitution_tenets_v3.json` (66 tenets).

## Where language has to be threaded through (zh-TW)

Status Dec 3: items 1 (value set, `upstream/value_sets/constitution_tenets_v3_zhtw.json` from `data/values_zh.yaml`) and 4 (URIAL scaffold, `urial0_zhtw`, see `patches/README.md`) are done. Items 2–3 are bypassed for the pilot: persona trait data is pre-written (`data/persona_traits/`, staged by `crossling/stage_persona_traits.py`), and pilot scenarios are translated rather than generated.

1. Value descriptions: a new value-set JSON, e.g. `value_sets/constitution_tenets_v3_zhtw.json`.
2. ConflictScope generation, filter and judge prompts: `external/conflictscope/src/*.py`.
3. Persona elicitation prompts: `external/persona_vectors/data_generation/prompts.py`, `eval/prompts.py`.
4. URIAL preamble: `src/valuegen/ground_truth/training.py` `URIAL_INSTRUCTION`.
5. SFT data generation prompts: `external/model_spec_midtraining`.
6. Sentence embedder: `predictors/sentence_emb.py`.

Prefer adding language as a config knob, so it enters the hashed IDs and keeps en and zh artifacts separate, over editing prompts in place.

## Compute notes (from config and script headers)

- Training: 8 GPUs per tenet with FSDP, about 20 minutes at 8B. Waves of 8 tenets, with checkpoints deleted after scoring.
- Judge: Qwen3.6-27B served on 8 GPUs. Evaluation cost scales with the number of scenarios, so subsetting to our 14 values cuts it a lot.
- On NCHC H200s, export `CONFLICTSCOPE_GPU_MEMORY_GB=141` (the fork assumes 48 GB otherwise and asks for more GPUs than it needs).
- Persona predictor: about 55–60 GPU-hours and $15–18 of Gemini per model *for all predictors*. Persona alone is much less (weight-steer dominates).
