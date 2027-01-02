#!/bin/bash
# Check vLLM + vllm_util_shim against transformers for Olmo-3 (transfer/common/olmo_rope_check.py), one GPU.
#   sbatch transfer/common/olmo_rope_check.sbatch
#SBATCH -J transfer-olmo-check
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=150G
#SBATCH --time=00:45:00
#SBATCH --propagate=NONE
#SBATCH -o /work/%u/slurm_logs/%x_%j.out
set -eo pipefail
ROOT=${ROOT:-$SLURM_SUBMIT_DIR}
[ -f "$ROOT/transfer/runs.yaml" ] || { echo "submit from the repo root" >&2; exit 1; }
SCRATCH=/tmp/$USER/transfer_olmo_check_$SLURM_JOB_ID
source "$ROOT/transfer/common/env.sh"
export TRANSFER_WORK=${TRANSFER_WORK:-/work/$USER/transfer} VLLM_GPU_UTIL=0.85
echo "=== olmo rope check on $(hostname), job $SLURM_JOB_ID, $(date '+%F %T') ==="
hf download allenai/Olmo-3-1025-7B > /dev/null
S=$ROOT/transfer/common/olmo_rope_check.py
python "$S" hf
python "$ROOT/crossling/slurm/vllm_util_shim.py" "$S" vllm
python "$S" compare
echo "=== done $(date '+%F %T') ==="
