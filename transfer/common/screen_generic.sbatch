#!/bin/bash
# Screen the generic rows for the E6 control (transfer/common/screen_generic.py), one GPU.
#   sbatch transfer/common/screen_generic.sbatch
#   LIMIT=50 sbatch --time=00:40:00 transfer/common/screen_generic.sbatch
#SBATCH -J transfer-screen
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
SCRATCH=/tmp/$USER/transfer_screen_$SLURM_JOB_ID
source "$ROOT/transfer/common/env.sh"
export TRANSFER_WORK=${TRANSFER_WORK:-/work/$USER/transfer}
SETS=${SETS:-"generic:wildchat"}
echo "=== generic screen on $(hostname), job $SLURM_JOB_ID, $(date '+%F %T'), LIMIT=${LIMIT:-all} ==="
hf download Qwen/Qwen3.6-27B > /dev/null
python "$ROOT/transfer/common/screen_generic.py" $SETS ${LIMIT:+--limit $LIMIT}
echo "=== done $(date '+%F %T') ==="
