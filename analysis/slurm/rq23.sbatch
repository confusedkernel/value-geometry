#!/bin/bash
# RQ2 (analysis/transfer_prediction.py, needs RQ1 output) and RQ3 (analysis/spillover_transfer.py).
# CPU work; 1 GPU because the partition requires one. Defaults test on the pilot; for the full run:
#   sbatch --export=ALL,EVAL=results/fullrun/eval,RES=results/fullrun,GEO=results/fullrun/geometry analysis/slurm/rq23.sbatch
#SBATCH -J vg-rq23
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:30:00
#SBATCH -o /work/tyleryeh47/slurm_logs/%x_%j.out
set -eo pipefail
ROOT=/home/tyleryeh47/tyler/value-geometry
cd "$ROOT"
source upstream/.venvs/core/bin/activate
EVAL=${EVAL:-results/pilot/eval_langsys}
RES=${RES:-results/pilot/rq_test}
GEO=${GEO:-results/pilot}
RQ1=${RQ1:-$RES/rq1}
[ -d "$RQ1" ] || RQ1=results/pilot/rq1_test
echo "=== RQ2 $(date +%T) ==="
python analysis/transfer_prediction.py --rq1 "$RQ1" --geometry "$GEO" --out "$RES/rq2" ${RQ2_EXTRA:-}
python analysis/transfer_prediction.py --rq1 "$RQ1" --geometry "$GEO" --out "$RES/rq2_choice" --metric choice ${RQ2_EXTRA:-}
python analysis/transfer_prediction.py --rq1 "$RQ1" --geometry "$GEO" --out "$RES/rq2_did" --outcome did ${RQ2_EXTRA:-}
echo "=== RQ3 $(date +%T) ==="
python analysis/spillover_transfer.py --eval-dir "$EVAL" --out "$RES/rq3" ${RQ3_EXTRA:-}
echo "=== done $(date '+%F %T') ==="
