#!/bin/bash
# E1: re-score saved replies one value at a time. One GPU, no training.
#   sbatch transfer/e1_independent_scoring/rejudge.sbatch
#   EXPS="e3" sbatch transfer/e1_independent_scoring/rejudge.sbatch      # adds E3's models
#   LIMIT=10 sbatch --time=00:40:00 transfer/e1_independent_scoring/rejudge.sbatch   # smoke
# Resumable: scored items are skipped. Output: results/transfer/e1/scores.csv
#SBATCH -J transfer-e1
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --propagate=NONE
#SBATCH -o /work/%u/slurm_logs/%x_%j.out
set -eo pipefail
ROOT=${ROOT:-$SLURM_SUBMIT_DIR}
[ -f "$ROOT/transfer/runs.yaml" ] || { echo "submit from the repo root" >&2; exit 1; }
JOBTAG=$SLURM_JOB_ID
SCRATCH=/tmp/$USER/transfer_e1_$JOBTAG
source "$ROOT/transfer/common/env.sh"
OUT=$ROOT/results/transfer/e1/scores.csv
[ -z "$LIMIT" ] || OUT=/work/$USER/transfer/smoke/$SLURM_JOB_ID/e1_scores.csv
python "$ROOT/transfer/e1_independent_scoring/make_items.py" --out "$SCRATCH/items.jsonl" \
    ${EXPS:+--exps $EXPS} ${LIMIT:+--limit $LIMIT}
PORT=$(python -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")
source "$ROOT/crossling/slurm/serve_judge.sh" 0 "$PORT" "$SCRATCH/host.txt" "/work/$USER/slurm_logs/transfer-e1-judge_$JOBTAG.log"
python "$ROOT/transfer/common/value_judge.py" --items "$SCRATCH/items.jsonl" --out "$OUT" --host-file "$SCRATCH/host.txt"
echo "=== done $(date '+%F %T') ==="
