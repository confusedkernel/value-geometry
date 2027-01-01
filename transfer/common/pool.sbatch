#!/bin/bash
# Run any set of runs from transfer/runs.yaml inside one job. Each run uses two GPUs, so a job with
# 4 GPUs works on two runs at a time. The 8gpus partition allows 4 running / 9 submitted jobs per
# account, so put many runs in one job rather than one run per job.
#
#   RUNS="e3" sbatch transfer/common/pool.sbatch                       # a whole group
#   RUNS="e5_calibrated_uncertainty" sbatch --gpus-per-node=2 --mem=400G transfer/common/pool.sbatch
#   MODE=smoke RUNS="e3_no_robots" sbatch --gpus-per-node=2 --mem=400G --time=01:30:00 transfer/common/pool.sbatch
#
# Submit from the repo root. Finished evals are skipped, so a failed job can be resubmitted as is.
# Per-run logs: /work/$USER/slurm_logs/transfer_<jobid>_<run>.out
#SBATCH -J transfer
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=800G
#SBATCH --time=24:00:00
#SBATCH --propagate=NONE
#SBATCH -o /work/%u/slurm_logs/%x_%j.out
set -eo pipefail
ROOT=${ROOT:-$SLURM_SUBMIT_DIR}
[ -f "$ROOT/transfer/runs.yaml" ] || { echo "submit from the repo root (ROOT=$ROOT)" >&2; exit 1; }
: "${RUNS:?set RUNS, e.g. RUNS=\"e3 e5\"}"
LOGDIR=/work/$USER/slurm_logs
QDIR=/tmp/$USER/transfer_pool_$SLURM_JOB_ID
SCRATCH=
source "$ROOT/transfer/common/env.sh"
mkdir -p "$QDIR"

stop_children() {
    local rc=$?
    set +e
    trap - EXIT INT TERM
    pkill -TERM -P $$ 2>/dev/null
    sleep 20   # let each run stop its judge
    pkill -KILL -P $$ 2>/dev/null
    echo "=== pool exit rc=$rc $(date '+%F %T') ==="
    exit "$rc"
}
trap stop_children EXIT
trap 'exit 143' INT TERM

python "$ROOT/transfer/common/registry.py" expand $RUNS > "$QDIR/queue"
N_RUNS=$(wc -l < "$QDIR/queue")
N_GPU=$(nvidia-smi -L | wc -l)
[ "$N_GPU" -ge 2 ] && [ $((N_GPU % 2)) -eq 0 ] || { echo "need an even number of GPUs, got $N_GPU" >&2; exit 1; }
echo "=== job $SLURM_JOB_ID on $(hostname): $N_RUNS runs on $N_GPU GPUs, $(date '+%F %T') ==="
cat "$QDIR/queue"
df -h /tmp /work || true   # nothing is deleted, so check there is room: about 50 GB of /tmp per run

# Download weights once, so parallel runs don't race on the cache.
models="Qwen/Qwen3.6-27B"
if grep -qv olmo "$QDIR/queue"; then models="$models Qwen/Qwen3-8B-Base"; fi
if grep -q olmo "$QDIR/queue"; then models="$models allenai/Olmo-3-1025-7B"; fi
for m in $models; do hf download "$m" > /dev/null; done
echo "weights cached $(date +%T)"

next_run() { (flock 9; head -n1 "$QDIR/queue"; sed -i 1d "$QDIR/queue") 9> "$QDIR/lock"; }
worker() {
    local a=$1 b=$2 r rc
    while r=$(next_run) && [ -n "$r" ]; do
        echo "[gpu $a,$b] $r start $(date '+%F %T')"
        rc=0
        env RUN="$r" ROOT="$ROOT" GPU_A="$a" GPU_B="$b" MODE="${MODE:-full}" \
            bash "$ROOT/transfer/common/run_one.sh" > "$LOGDIR/transfer_${SLURM_JOB_ID}_$r.out" 2>&1 || rc=$?
        echo "[gpu $a,$b] $r rc=$rc $(date '+%F %T')"
        [ "$rc" -eq 0 ] || echo "$r" >> "$QDIR/failed"
    done
}
pids=
for ((g = 0; g < N_GPU; g += 2)); do
    worker "$g" "$((g + 1))" &
    pids="$pids $!"
    sleep 30
done
wait $pids
if [ -s "$QDIR/failed" ]; then
    echo "FAILED: $(paste -sd' ' "$QDIR/failed"). Fix, then resubmit with the same RUNS."
    exit 1
fi
echo "=== all $N_RUNS runs done $(date '+%F %T') ==="
