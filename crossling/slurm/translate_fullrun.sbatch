#!/bin/bash
# Full-run zh-TW scenarios: machine-translate the sampled opening messages with Qwen3.6-27B
# (crossling/fullrun_scenarios.py translate), then check and stage them (assemble).
# Weights and caches on node-local /tmp; the job exits (and frees the GPU) on success or failure.
#   LIMIT=20 sbatch crossling/slurm/translate_fullrun.sbatch   # smoke test: 20 items, no assemble
#SBATCH -J vg-translate
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH -o /work/tyleryeh47/slurm_logs/%x_%j.out
set -eo pipefail

ROOT=/home/tyleryeh47/tyler/value-geometry
UP=$ROOT/upstream
SCRATCH=/tmp/$USER/vg_translate_${SLURM_JOB_ID}
LIMIT=${LIMIT:-}

cleanup() {
    local rc=${1:-$?}
    set +e
    trap - EXIT INT TERM
    pkill -TERM -P $$ 2>/dev/null
    sleep 3
    pkill -KILL -P $$ 2>/dev/null
    rm -rf "$SCRATCH"
    echo "=== exit rc=$rc $(date '+%F %T'); scratch removed, allocation released ==="
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' INT TERM

source "$UP/.venvs/core/bin/activate"
set -a; source "$UP/.env"; set +a
export HF_TOKEN=${HF_API_KEY:-}
export HF_HOME=/tmp/$USER/hf
export TMPDIR=$SCRATCH/tmp
export VLLM_CACHE_ROOT=$SCRATCH/vllm_cache
export TRITON_CACHE_DIR=$SCRATCH/triton
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$TMPDIR"
cd "$ROOT"
echo "=== translate on $(hostname), job $SLURM_JOB_ID, $(date '+%F %T'), LIMIT=${LIMIT:-all} ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader

python crossling/fullrun_scenarios.py translate ${LIMIT:+--limit $LIMIT}
echo "=== translate done $(date +%T) ==="

pip install -q --target "$SCRATCH/pyextra" opencc-python-reimplemented
if [ -z "$LIMIT" ]; then
    PYTHONPATH=$SCRATCH/pyextra python crossling/fullrun_scenarios.py assemble
fi
echo "=== all done $(date '+%F %T') ==="
