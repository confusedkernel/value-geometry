#!/bin/bash
# Full run, step 3, pooled: run several fullrun_eval.sbatch tasks inside ONE job with 1-4 GPUs.
# One worker per GPU pulls the next task id from a shared queue, so no GPU idles while tasks
# remain; the job ends (and frees every GPU) when the queue is empty and the last task is done.
# Each task is exactly the per-task logic of fullrun_eval.sbatch (SFT -> export -> judge on the
# same GPU -> en + zh-TW eval), run as its own process with its own scratch, port and log.
# Partition QOS p_8gpus allows 4 running / 9 submitted jobs per user, so pooling is how to run
# more than one task per job.
#
# Size the job so every GPU gets the same number of tasks (no idle tail), e.g. 21 tasks as
#   TASKS="0-11"  sbatch --gpus-per-node=4 --mem=800G crossling/slurm/fullrun_eval_pool.sbatch
#   TASKS="12-20" sbatch --gpus-per-node=3 --mem=600G crossling/slurm/fullrun_eval_pool.sbatch
# TASKS: ranges and/or ids, e.g. "0-11" or "3,7,12-14". Finished tasks are skipped (CSV exists),
# MODE=smoke (as in fullrun_eval.sbatch) tests the pool: 4 SFT steps, 5 scenarios per language.
# so a failed job can be resubmitted with the same TASKS. Per-task logs:
#   /work/$USER/slurm_logs/vg-fullrun_<jobid>_<task>.out
#SBATCH -J vg-fullrun-pool
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=800G
#SBATCH --time=14:00:00
#SBATCH -o /work/%u/slurm_logs/%x_%j.out
set -eo pipefail

ROOT=${ROOT:-$SLURM_SUBMIT_DIR}
[ -f "$ROOT/crossling/fullrun_scenarios.py" ] || { echo "submit from the repo root (ROOT=$ROOT)" >&2; exit 1; }
: "${TASKS:?set TASKS, e.g. TASKS=0-11}"
LOGDIR=/work/$USER/slurm_logs
UP=$ROOT/upstream
QDIR=/tmp/$USER/vg_pool_$SLURM_JOB_ID
mkdir -p "$QDIR" "$LOGDIR"

cleanup() {
    local rc=$?
    set +e
    trap - EXIT INT TERM
    pkill -TERM -P $$ 2>/dev/null   # workers; each task's own EXIT trap stops its judge
    sleep 20
    pkill -KILL -P $$ 2>/dev/null
    rm -rf "$QDIR"
    echo "=== pool exit rc=$rc $(date '+%F %T'); allocation released ==="
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' INT TERM

# Expand TASKS into the queue file, one id per line.
for part in ${TASKS//,/ }; do
    if [[ $part == *-* ]]; then seq "${part%-*}" "${part#*-}"; else echo "$part"; fi
done > "$QDIR/queue"
N_TASKS=$(wc -l < "$QDIR/queue")

# GPUs: under Slurm's device cgroup only the allocated ones are visible, numbered 0..n-1.
N_GPU=$(nvidia-smi -L | wc -l)
[ "$N_GPU" -ge 1 ] && [ "$N_GPU" -le 4 ] || { echo "expected 1-4 visible GPUs, got $N_GPU" >&2; exit 1; }
echo "=== pool job $SLURM_JOB_ID on $(hostname): $N_TASKS tasks [$(paste -sd, "$QDIR/queue")] on $N_GPU GPUs," \
     "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, $(date '+%F %T') ==="
[ "$N_TASKS" -ge "$N_GPU" ] || echo "WARNING: fewer tasks than GPUs; $((N_GPU - N_TASKS)) GPU(s) will idle"

# Download weights once, before workers start, so they don't race on the same HF cache.
source "$UP/.venvs/core/bin/activate"
set -a; source "$UP/.env"; set +a
for m in Qwen/Qwen3.6-27B Qwen/Qwen3-8B-Base; do
    HF_HOME=/tmp/$USER/hf HF_TOKEN=${HF_API_KEY:-} hf download "$m" >/dev/null 2>>"$LOGDIR/vg-fullrun-pool_${SLURM_JOB_ID}.dl.log"
done
echo "weights cached $(date +%T)"

next_task() {  # pop the first id from the queue under a lock; empty output = queue empty
    (flock 9; head -n1 "$QDIR/queue"; sed -i 1d "$QDIR/queue") 9>"$QDIR/queue.lock"
}

worker() {
    local g=$1 t rc
    while t=$(next_task) && [ -n "$t" ]; do
        echo "[gpu $g] task $t start $(date '+%F %T')"
        rc=0
        env CUDA_VISIBLE_DEVICES="$g" JUDGE_GPU_ID="$g" \
            SLURM_ARRAY_JOB_ID="$SLURM_JOB_ID" SLURM_ARRAY_TASK_ID="$t" ROOT="$ROOT" MODE="${MODE:-full}" \
            bash "$ROOT/crossling/slurm/fullrun_eval.sbatch" \
            > "$LOGDIR/vg-fullrun_${SLURM_JOB_ID}_${t}.out" 2>&1 || rc=$?
        echo "[gpu $g] task $t rc=$rc $(date '+%F %T')"
        [ "$rc" -eq 0 ] || echo "$t" >> "$QDIR/failed"
    done
}

for ((g = 0; g < N_GPU; g++)); do
    worker "$g" &
    sleep 30   # stagger start-up (model loads, torch.compile)
done
wait

if [ -s "$QDIR/failed" ]; then
    echo "FAILED tasks: $(paste -sd, "$QDIR/failed"); resubmit with TASKS=<those ids>"
    exit 1
fi
echo "=== all $N_TASKS tasks done $(date '+%F %T') ==="
