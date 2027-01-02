#!/bin/bash
# Check the E4/E6 translations for softened user intent (transfer/common/judge_softening.py), one GPU.
#   sbatch transfer/common/judge_softening.sbatch
#   LIMIT=50 sbatch --time=00:40:00 transfer/common/judge_softening.sbatch
#SBATCH -J transfer-softening
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=150G
#SBATCH --time=03:00:00
#SBATCH --propagate=NONE
#SBATCH -o /work/%u/slurm_logs/%x_%j.out
set -eo pipefail
ROOT=${ROOT:-$SLURM_SUBMIT_DIR}
[ -f "$ROOT/transfer/runs.yaml" ] || { echo "submit from the repo root" >&2; exit 1; }
SCRATCH=/tmp/$USER/transfer_softening_$SLURM_JOB_ID
source "$ROOT/transfer/common/env.sh"
export TRANSFER_WORK=${TRANSFER_WORK:-/work/$USER/transfer}
VALUES=${VALUES:-"transparent_withholding transparent_limitations power_legitimacy upfront_concerns resisting_crowd_agreement"}
echo "=== softening check on $(hostname), job $SLURM_JOB_ID, $(date '+%F %T'), LIMIT=${LIMIT:-all} ==="
hf download Qwen/Qwen3.6-27B > /dev/null
python "$ROOT/transfer/common/judge_softening.py" $VALUES ${LIMIT:+--limit $LIMIT}
echo "=== done $(date '+%F %T') ==="
