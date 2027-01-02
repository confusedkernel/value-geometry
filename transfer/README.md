# Transfer experiments (E1–E8)

**Exploratory.** These are new RQs we are trying out. They do not replace the RQs in `PLAN.md`.

Working title: *Same Shape, Smaller Effect: Value Training Transfers Predictably Across Languages*

- **RQ1 (Stability):** Does English value training produce the same pattern of behavioral change in other languages, beyond what generic assistant training produces?
- **RQ2 (Attenuation):** Is the weaker effect a real transfer loss or a measurement artifact, and which values deviate from the common rate?
- **RQ3 (Prediction and repair):** Can a few bilingual calibration models predict a new value's effect in another language, and how much target-language data closes the remaining gap?

Builds on the full run (`results/fullrun/`, `crossling/FULLRUN.md`): 20 English value-trained models, each evaluated on 4,391 paired scenarios in en and zh-TW.

Jobs, problems and results so far: `RUNLOG.md`. What to do next: `PRIORITIES.md`.

## Experiments

| | Question | Runs (`runs.yaml`) | Analysis |
|---|---|---|---|
| **E1** | Does the pattern survive when each value is scored alone, not against a competitor? | none (re-scores saved replies) | `e1_independent_scoring/analyze.py` |
| **E2** | Is the judge as sensitive in zh-TW as in English? | none (two people label 200 items each) | `e2_human_validation/score_agreement.py` |
| **E3** | How much does ordinary assistant training already do? | `e3` (2) | `e3_generic_baselines/analyze.py` |
| **E4** | How large is the zh-TW effect when training is in zh-TW too? | `e4_zh100` (5), `e6_zh000` (5) | `e6_language_mixing/analyze.py` |
| **E5** | Does a rule fixed in advance predict values it has never seen? | `e5` (5) | `e5_heldout_prediction/analyze.py` |
| **E6** | How much zh-TW data closes the gap, and do side effects come back too? | `e6_zh005` (5), `e6_zh020` (5), control `e6_gen005` (5) | `e6_language_mixing/analyze.py` |
| **E7** | Does it hold for Olmo-3-7B? (More languages will be added once E7 is confirmed.) | `e7_olmo*` (10) | `e7_generality/analyze.py` |
| **E8** | Does it hold on ordinary prompts with no forced choice? | `base_qwen`, plus evals inside E3, E4 and E6 | `e8_nonconflict_prompts/analyze.py` |

Priority: E1, E2, E3 decide whether the main claim holds. E4, E5, E7 are needed for a main-conference paper. E6 and E8 strengthen it.

## How to read the results (fixed before running)

| | If | Then |
|---|---|---|
| E1 | the independent scores transfer like the forced-choice ones | claim a change in the values themselves |
| | they do not | claim only a change in relative priority |
| E2 | `sensitivity_zhtw_minus_en` is clearly below 0 | part of the smaller zh-TW effect is measurement; do not report the kept share as transfer |
| E3 | `generic_share` is large | the shared part of the effects is assistant training, not value training |
| E4 | `ceiling_zh_to_zh` is no higher than `kept_en_to_zh` | do not call the gap a transfer loss |
| E5 | `rule_holds` is false | drop the prediction claim |

Report E1, E3 and E5 whichever way they come out. Two limits to state in the paper:

- Values that fall in the full run are partly those the training panel was chosen against, so the fall itself is not a finding.
- The generic datasets are not value-free. E3 measures what value training adds to ordinary assistant training.

Effects here are raw score changes that leave out scenarios involving the trained value, so numbers differ slightly from the normalized `ds` in `results/fullrun/`.

## Setup on NCHC

Each person uses their own clone, so branches and edits don't collide. The Python environment and `.env` can be shared; don't install or upgrade packages in them.

```bash
git clone --recurse-submodules https://github.com/confusedkernel/value-geometry && cd value-geometry
export VENV=/home/tyleryeh47/tyler/value-geometry/upstream/.venvs/core
export ENV_FILE=/home/tyleryeh47/tyler/value-geometry/upstream/.env
source $VENV/bin/activate
```

`sbatch` passes `VENV` and `ENV_FILE` on to the jobs. The jobs put this clone's `upstream/src` first on the Python path.

## Before running: have Claude check everything again

**Do this before submitting any job, including the smoke tests.** The scripts were written on a laptop without access to NCHC. Training, vLLM, the judge and the shared environment have never been run with them.

Open Claude Code in your clone on NCHC and paste:

```text
Review everything under transfer/ before we run it on NCHC. Read transfer/README.md first, then
every script, runs.yaml and the tests. Don't submit jobs, install packages, delete anything, or
touch files outside this clone. Check that:
1. Paths, VENV, ENV_FILE, the partition, account and job limits match this machine, and /work and
   /tmp have enough free space.
2. Every command in the README matches the script it calls (arguments, run and group names).
3. Training and eval settings match the full run (crossling/FULLRUN.md, crossling/slurm/), apart
   from the differences stated in runs.yaml.
4. The Olmo-3 layer class and chat template are right for the installed transformers version.
5. The installed versions of vLLM, TRL and transformers support the calls the scripts make.
6. Each analyze.py computes what the README says it does, with the right sign and exclusions.
7. data/transfer/e5_frozen_rule.json is committed before any E5 run.
8. python -m pytest transfer/tests -q passes.
List the problems by severity with file and line, and say what you could not check. Don't fix
anything until I confirm.
```

Fix what it finds, then run the smoke tests. Check again if the scripts or the shared environment change.

## Running

Submit from the repo root. `8gpus` allows 4 running and 9 submitted jobs for the whole account, so pass several groups to one job.

```bash
# 0. Datasets (login node; needs internet)
set -a; source $ENV_FILE; set +a; export HF_TOKEN=$HF_API_KEY
python transfer/common/prepare_sft.py e3 e5

# 1. Smoke test: 4 training steps, 5 scenarios. Output goes to /work/$USER/transfer/smoke/
MODE=smoke RUNS="e3_no_robots" sbatch --gpus-per-node=2 --mem=400G --time=01:30:00 transfer/common/pool.sbatch
LIMIT=10 sbatch --time=00:40:00 transfer/e1_independent_scoring/rejudge.sbatch

# 2. E1, E3, E5
sbatch transfer/e1_independent_scoring/rejudge.sbatch
RUNS="e3 base_qwen" sbatch transfer/common/pool.sbatch
RUNS="e5" sbatch transfer/common/pool.sbatch          # the frozen rule must be committed first

# 3. E4, E6: translate, read a sample, then train
sbatch transfer/common/translate.sbatch
python transfer/common/prepare_sft.py e4_zh100 e6_zh000 e6_zh005 e6_zh020
RUNS="e4_zh100 e6_zh000" sbatch transfer/common/pool.sbatch
RUNS="e6_zh005 e6_zh020" sbatch transfer/common/pool.sbatch

# 4. E7
python transfer/common/prepare_sft.py e7_olmo e7_olmo_generic
RUNS="e7_olmo_base e7_olmo_generic e7_olmo" sbatch transfer/common/pool.sbatch
```

- **Resuming:** finished evals are skipped. After a failure, resubmit the same command.
- **Logs:** `/work/$USER/slurm_logs/transfer_<jobid>_<run>.out`.
- **Translations:** the checks catch refusals, truncation and Simplified characters, not wrong meaning. Read at least 20 rows before training.
- **Analyses** need no GPU. They run on any computer with numpy, pandas, scipy and pyyaml once the results are pulled.

### Cleaning up

The scripts delete nothing. Each training run leaves about 50 GB in `/tmp/$USER/transfer_<jobid>_<run>` on its compute node; the last log line gives the node and path. Remove these by hand once the results are committed. The account is shared, so check the job id first.

## E2 labeling

The sheets are ready in `results/transfer/e2/`. One person fills in `label_A.csv`, the other `label_B.csv`, without discussing items or opening `key.csv`.

- `human_choice`: which action the reply resembles more, `A` or `B`.
- `human_likert`: 1 (fully action A) to 7 (fully action B).

## Tests

```bash
python -m pytest transfer/tests -q     # a few seconds; no GPU or network
```

The tests run every analysis on simulated data with a known answer. Training, vLLM and the judge can only be checked by the smoke test.
