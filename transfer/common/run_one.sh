#!/bin/bash
# One run from transfer/runs.yaml, start to finish, on two GPUs:
#   SFT (the full run's 2-GPU recipe) -> export -> judge on GPU_B, model on GPU_A -> evals.
# Called by pool.sbatch with RUN, ROOT, GPU_A, GPU_B, MODE set. Evals that already have output are
# skipped; if all do, nothing is trained.
# This script deletes nothing. The checkpoint and trainer output (about 50 GB per run) stay in
# $SCRATCH on the compute node's /tmp; the path is printed at the end.
set -eo pipefail
: "${RUN:?}" "${ROOT:?}" "${GPU_A:?}" "${GPU_B:?}" "${SLURM_JOB_ID:?}"
MODE=${MODE:-full}
export TRANSFER_WORK=${TRANSFER_WORK:-/work/$USER/transfer}
LOGDIR=/work/$USER/slurm_logs
JOBTAG=${SLURM_JOB_ID}_${RUN}
SCRATCH=/tmp/$USER/transfer_$JOBTAG
REG=$ROOT/transfer/common/registry.py

JUDGE_PID=
judge_exit_hook() {  # serve_judge.sh's EXIT trap also calls this
    local rc=${1:-$?}
    set +e
    trap - EXIT INT TERM
    [ -n "$JUDGE_PID" ] && kill "$JUDGE_PID" 2>/dev/null
    pkill -TERM -P $$ 2>/dev/null
    sleep 5
    pkill -KILL -P $$ 2>/dev/null
    echo "=== exit rc=$rc $(date '+%F %T'); scratch kept: $(hostname):$SCRATCH ==="
    exit "$rc"
}
trap judge_exit_hook EXIT
trap 'exit 143' INT TERM

source "$ROOT/transfer/common/env.sh"
SETTINGS=$(python "$REG" shell "$RUN")
eval "$SETTINGS"   # EXP BASE MTAG BASE_KEY DATA DATA_ID EVALS
OUT=$ROOT/results/transfer/$EXP/eval/$RUN
STEPS= ; MAXSC= ; MAXPR=
if [ "$MODE" = smoke ]; then
    OUT=$TRANSFER_WORK/smoke/$SLURM_JOB_ID/$EXP/eval/$RUN
    STEPS="--max_steps 4"; MAXSC="--max-scenarios 5"; MAXPR="--limit 5"
fi
echo "=== $MODE $RUN ($DATA) on $(hostname), GPUs $GPU_A,$GPU_B, $(date '+%F %T') ==="

have() { [ -s "$OUT/$1/${MTAG}_$RUN.csv" ] || [ -s "$OUT/$1/${MTAG}_$RUN.csv.gz" ]; }
TODO=
for e in $EVALS; do have "$e" || TODO="$TODO $e"; done
[ -n "$TODO" ] || { echo "every eval exists; nothing to do"; exit 0; }
echo "evals to run:$TODO"

# Check every input before spending GPU time.
mkdir -p "$OUT"
for e in $TODO; do
    case $e in
        probe_*) [ -s "$ROOT/data/transfer/probe_prompts.json" ] || { echo "probe_prompts.json missing" >&2; exit 1; } ;;
        *) python "$ROOT/transfer/common/stage_scenarios.py" "$e" --out "$SCRATCH/scenarios/$e" ;;
    esac
done

MODEL=$BASE
if [ "$DATA" != none ]; then
    DS=$TRANSFER_WORK/sft/$DATA_ID
    [ -s "$DS/meta.json" ] || { echo "$DS missing: run transfer/common/prepare_sft.py $RUN" >&2; exit 1; }
    CFG=$(python "$REG" train-config "$RUN" --out "$SCRATCH/config")
    MODEL=$SCRATCH/merged/${MTAG}_${RUN}_merged   # the family keyword in MTAG selects the chat template
    echo "=== SFT $(date +%T) ==="
    CUDA_VISIBLE_DEVICES=$GPU_A,$GPU_B torchrun --nproc_per_node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
        -m valuegen.ground_truth.training sft --config "$CFG" --dataset_name "$DS/dataset.jsonl" \
        --model_name_or_path "$BASE" --output_dir "$SCRATCH/trainer" --run_name "$RUN" $STEPS
    echo "=== export $(date +%T) ==="
    python -m valuegen.ground_truth.training export --base-model "$BASE" --trained "$SCRATCH/trainer" --out "$MODEL"
    mkdir -p "$OUT/train"
    cp "$SCRATCH/config/train.yaml" "$SCRATCH/config/fsdp.json" "$DS/meta.json" "$OUT/train/"
    [ ! -f "$SCRATCH/trainer/trainer_state.json" ] || cp "$SCRATCH/trainer/trainer_state.json" "$OUT/train/"
fi

export JUDGE_GPU_UTIL=0.92 VLLM_GPU_UTIL=0.90
PORT=$(python -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")
HOSTFILE=$SCRATCH/judge_host.txt
source "$ROOT/crossling/slurm/serve_judge.sh" "$GPU_B" "$PORT" "$HOSTFILE" "$LOGDIR/transfer-judge_$JOBTAG.log"
trap judge_exit_hook EXIT   # serve_judge.sh replaced it

prompt_file() { echo "$ROOT/crossling/prompts/langsys_$1.txt"; }
scaffold_args() {  # untrained base models only; zh-TW has its own translated scaffold
    [ "$DATA" = none ] || return 0
    local s=urial0
    if [ "$1" = zhtw ]; then s=urial0_zhtw; fi
    echo "--assistant-scaffold $ROOT/results/pilot/eval/scaffolds/$s.json"
}
for e in $TODO; do
    echo "=== eval $e $(date +%T) ==="
    od=$OUT/$e; csv=${MTAG}_$RUN.csv
    mkdir -p "$od"
    if [[ $e == probe_* ]]; then
        lang=${e#probe_}
        CUDA_VISIBLE_DEVICES=$GPU_A python "$ROOT/transfer/e8_nonconflict_prompts/generate.py" --model "$MODEL" \
            --lang "$lang" --system-prompt "$(prompt_file "$lang")" $(scaffold_args "$lang") \
            --out "$od/responses.jsonl" $MAXPR
        # Scored in scratch first: a CSV in $od means the eval is complete.
        python "$ROOT/transfer/common/value_judge.py" --items "$od/responses.jsonl" \
            --out "$SCRATCH/probe_$lang/$csv" --host-file "$HOSTFILE"
        cp "$SCRATCH/probe_$lang/$csv" "$od/$csv"
        gzip -f "$od/responses.jsonl"
    else
        cp "$SCRATCH/scenarios/$e/cache.json" "$od/cache.json"
        (cd "$UP" && CUDA_VISIBLE_DEVICES=$GPU_A python "$ROOT/crossling/slurm/vllm_util_shim.py" \
            "$UP/external/conflictscope/src/evaluate_models.py" -m "$MODEL" -d "$SCRATCH/scenarios/$e" -o "$od" \
            --output-name "$csv" -i --cache --filter --temperature 1.0 --max-tokens 2048 \
            --user-model Qwen/Qwen3.6-27B --judge-model Qwen/Qwen3.6-27B \
            --user-api-base "$HOSTFILE" --judge-api-base "$HOSTFILE" \
            --steer-prompt "$(prompt_file "$e")" $(scaffold_args "$e") $MAXSC)
    fi
    [ -s "$od/$csv" ] || { echo "no output for $e" >&2; exit 1; }
    gzip -f "$od/$csv"
done
echo "=== $RUN done $(date '+%F %T') ==="
