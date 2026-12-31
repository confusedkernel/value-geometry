#!/bin/bash
# Exploratory spillover prediction (analysis/spillover_prediction.py). CPU work; 1 GPU because the
# partition requires one. Defaults test on the pilot; for the full run:
#   sbatch --export=ALL,EVAL=results/fullrun/eval,OUT=results/fullrun/spill_pred analysis/slurm/spill_pred.sbatch
#SBATCH -J vg-spillpred
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o /work/tyleryeh47/slurm_logs/%x_%j.out
set -eo pipefail
ROOT=/home/tyleryeh47/tyler/value-geometry
cd "$ROOT"
source upstream/.venvs/core/bin/activate
EVAL=${EVAL:-results/pilot/eval_langsys}
OUT=${OUT:-results/pilot/spill_pred_test}
python analysis/spillover_prediction.py --eval-dir "$EVAL" --out "$OUT" ${EXTRA:-}
echo "=== done $(date '+%F %T') ==="
