#!/bin/bash
# Translate the E4/E6 training data into zh-TW with Qwen3.6-27B, one GPU per value.
# Needs internet on the node (weights, HF data).
#   sbatch transfer/common/translate.sbatch          # the five E4/E6 values, 5 GPUs
#   LIMIT=20 VALUES=upfront_concerns sbatch --gpus-per-node=1 --mem=150G --time=00:45:00 transfer/common/translate.sbatch
# Resumable. Read some of the output before training on it (transfer/README.md).
#SBATCH -J transfer-translate
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=5
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=700G
#SBATCH --time=12:00:00
#SBATCH --propagate=NONE
#SBATCH -o /work/%u/slurm_logs/%x_%j.out
set -eo pipefail
ROOT=${ROOT:-$SLURM_SUBMIT_DIR}
[ -f "$ROOT/transfer/runs.yaml" ] || { echo "submit from the repo root" >&2; exit 1; }
SCRATCH=/tmp/$USER/transfer_translate_$SLURM_JOB_ID
source "$ROOT/transfer/common/env.sh"
export TRANSFER_WORK=${TRANSFER_WORK:-/work/$USER/transfer}
python -c "import opencc" 2>/dev/null || {   # not in the shared environment; installed for this job only
    pip install -q --target "$SCRATCH/pyextra" opencc-python-reimplemented
    export PYTHONPATH=$SCRATCH/pyextra:$PYTHONPATH
}
hf download Qwen/Qwen3.6-27B > /dev/null
# dataset names look like mix:<value>:100
VALUES=${VALUES:-$(python "$ROOT/transfer/common/registry.py" datasets e4_zh100 | cut -d: -f2)}
N_GPU=$(nvidia-smi -L | wc -l)
n=$(echo $VALUES | wc -w)
[ "$n" -gt 0 ] && [ "$n" -le "$N_GPU" ] || { echo "$n values but $N_GPU GPUs" >&2; exit 1; }
g=0; pids=
for v in $VALUES; do
    echo "[gpu $g] $v"
    CUDA_VISIBLE_DEVICES=$g python "$ROOT/transfer/common/translate.py" "$v" ${LIMIT:+--limit $LIMIT} \
        > "/work/$USER/slurm_logs/transfer-translate_${SLURM_JOB_ID}_$v.out" 2>&1 &
    pids="$pids $!"; g=$((g + 1))
done
rc=0
for p in $pids; do wait "$p" || rc=1; done
tail -n 2 /work/$USER/slurm_logs/transfer-translate_${SLURM_JOB_ID}_*.out
echo "=== done rc=$rc $(date '+%F %T') ==="
exit $rc
