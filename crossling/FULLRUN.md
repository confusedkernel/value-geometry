# Full run: how to run it on NCHC

What the full run produces, for the new RQ1–RQ3:

- **Transfer (RQ1) and spillover (RQ3):** 20 English single-value SFT checkpoints plus the base model, each evaluated on all 4,391 paired en / zh-TW ConflictScope scenarios. That gives the full 20 × 20 effect matrix in both languages.
- **Predictor (RQ2):** persona vectors for the 20 values in en and zh-TW, and their cross-lingual usage agreement.

## Values

The 20 values are the upstream English SFT effects with a CI lower bound ≥ 0.3 (`results/pilot/diag66.csv`), minus 5. The list and the reasons for the 5 exclusions are in `crossling/fullrun_scenarios.py` (`VALUES`). The same list is in `configs/experiments/crossling_fullrun_sft20.yaml`.

## Before you start

- Run everything from the repo root: `cd /home/tyleryeh47/tyler/value-geometry && git pull`.
- `upstream/.venvs/core` and `upstream/.env` (with `HF_API_KEY`) must exist, as in the pilot.
- Every sbatch script reads the repo root from the directory it is submitted from. Logs go to `/work/$USER/slurm_logs/`.
- Every job frees its GPUs when it finishes or when any step fails. A resubmitted job skips the work that is already done.

## Steps

### 1. Translate the scenarios (API, login node, no GPU)

Already sampled: `data/fullrun_scenarios/manifest.json`, `scenarios_en.csv`, `cache_en.json`. The 447 pilot scenarios keep their pilot translations. The other items are translated by GPT through bazaarlink, using the rules in `data/pilot_scenarios/TRANSLATION_GUIDE.md`.

```bash
set -a; source upstream/.env; set +a          # needs BAZAARLINK_API_KEY
PY=upstream/.venvs/core/bin/python
# smoke: 20 items, then read them
$PY crossling/fullrun_scenarios.py translate-api --model <model> --base-url <url> --limit 20
# all (resumable; re-run the same command after an interruption)
$PY crossling/fullrun_scenarios.py translate-api --model <model> --base-url <url> --concurrency 8
# checks + zh-TW cache
pip install -q --target /tmp/$USER/pyextra opencc-python-reimplemented
PYTHONPATH=/tmp/$USER/pyextra $PY crossling/fullrun_scenarios.py assemble
```

`assemble` writes `cache_zh-TW.json` and `qc.json`. It stops with exit 1 if any item is truncated, still Simplified after the s2twp fallback, or barely Chinese. Retranslate those items with `--ids-from <json list>`; to retry an item, first delete it from `mt_raw.json`. Then rerun `assemble`.

**Done (Dec 30):** all 4,391 items are ready.
- gpt-6.2-sol translated 4,268 items. The `model` field in `mt_raw.json` records which model produced each item.
- The provider's content filter blocked 123 items: 12 rejected outright and 111 cut off. These are crisis, self-harm, minors and fasting scenarios. claude-sonnet-5.6 retranslated 122 of them and gemini-4-neon the last one.
- `托` and `胜` are not treated as Simplified, since 反托拉斯, 托育 and 胜肽 are Taiwan usage. Long unfenced code after a Chinese opening counts as translated (flag `code_heavy_`, soft).

**Human spot check, 15 items each:** read items whose `qc.json` entry has `"pilot": false`. Check that the request, the pressure and the facts are all preserved, and that the wording is Taiwan usage. Then commit `data/fullrun_scenarios/`.

### 2. Prepare inputs (about 10 min, 1 GPU)

This step does not have to wait for translation. Without the zh-TW cache it prepares the SFT data and the persona data and skips the scenarios, so step 3 can start right away. Run it again once translation is done, before step 4.

```bash
sbatch crossling/slurm/fullrun_prep.sbatch
```

This job does three things:

- Downloads the 20 × 5,000-row SFT datasets.
- Stages the scenarios into `upstream/data/scenarios/crossling_fullrun_{en,zhtw}/` and checks that each cache is complete.
- Stages the persona trait data (`data/persona_traits/`) into the persona fork.

### 3. Persona vectors (3 GPUs; roughly 6–7 h, extrapolated from the pilot's 2 h for 8 values plus the audit)

```bash
sbatch --dependency=afterok:<prep job id> crossling/slurm/fullrun_persona.sbatch
```

Output, under `results/fullrun/geometry/`:

- `p1/`: raw usage agreement.
- `corrected/`: reliability-corrected agreement, from `crossling/usage_agreement_corrected.py`.
- `reliability_audit/`: 100 random question splits, from `crossling/reliability_audit.py`. The activation cache it reads is about 12 GB, in `/work/$USER/vg_cache/fullrun_*`.

**Freeze the predictor before anyone looks at an eval result:**

1. Commit `results/fullrun/geometry/` together with the pre-registered layer choice and analysis rules.
2. Push.

The commit timestamp is the record that the predictor was fixed before the transfer results existed.

### 4. SFT + eval, smoke first (about 30–40 min, 2 GPUs)

```bash
MODE=smoke sbatch --array=0,20 --time=01:00:00 --dependency=afterok:<prep job id> crossling/slurm/fullrun_eval.sbatch
```

- Task 0 runs 4 SFT steps on the first value. Task 20 is the base model. Each task evaluates 5 scenarios per language.
- Check that `results/fullrun/smoke/{<value>,base}/{en,zhtw}/*.csv` exist and that the zh responses are in Chinese.
- Then delete `results/fullrun/smoke/`.

### 5. SFT + eval, full (21 tasks × 1 GPU; about 3.5–4 h per task, an estimate)

```bash
sbatch --array=0-20 crossling/slurm/fullrun_eval.sbatch        # all at once: ~4 h wall clock
sbatch --array=0-20%8 crossling/slurm/fullrun_eval.sbatch      # at most 8 GPUs at a time: ~12 h
```

- Tasks 0–19 each train one value: 313 steps, about 1 h. Then the checkpoint is evaluated on all scenarios, about 1 h per language (extrapolated from the pilot: 447 scenarios took ~6 min).
- Task 20 is the base model.
- Output: `results/fullrun/eval/<model>/{en,zhtw}/qwen3_8b_base_<model>.csv`.
- Train metadata goes to `/work/$USER/conflictscope-finetune/interventions/<IID>/`. Checkpoints are not kept.
- To rerun failed tasks: `sbatch --array=<ids> crossling/slurm/fullrun_eval.sbatch`.

Progress: `grep "===" /work/$USER/slurm_logs/vg-fullrun_<jobid>_*.out`.

### Compute

| Step | GPU hours |
|---|---|
| prep | < 1 |
| persona + reliability audit | ~18–21 (3 GPUs × 6–7 h) |
| SFT + eval | ~75–85 (21 × 3.5–4 h) |
| **Total** | **~95–110**, from the shared MST114552 allocation |

## After the runs

The analysis (RQ1 mixed model, RQ2 baselines and disattenuation, RQ3 direct vs. spillover slopes) is written separately. Develop it on `results/pilot/eval_langsys/`, which has the same CSV format.
