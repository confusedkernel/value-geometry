#!/bin/bash
# Full run, step 3 (crossling/FULLRUN.md): one array task per model, each on ONE H200.
#   tasks 0-19: English SFT of value VALUES[i] (1-GPU recipe of the pilot rerun), export, then
#               ConflictScope eval of that checkpoint on ALL full-run scenarios, en and zh-TW
#   task 20:    the base model (URIAL scaffolds), same eval
# Every model is evaluated on every scenario, so the 20 x 20 effect matrix (direct + spillover)
# can be built. The eval uses the language-forcing system prompts (LANG_SYS, as in the pilot
# rerun): crossling/prompts/langsys_{en,zhtw}.txt.
#
# Disk: trainer output and checkpoint on node-local /tmp, deleted at exit. Only the eval CSVs
# (results/fullrun/eval/<model>/<lang>/) and train metadata (/work/$USER/...) are kept.
# A task skips work whose CSV already exists, so a failed task can simply be resubmitted.
# Resources: each task releases its GPU when it finishes or any step fails.
#
# Submit from the repo root, after fullrun_prep.sbatch:
#   sbatch --array=0-20 crossling/slurm/fullrun_eval.sbatch           # everything
#   sbatch --array=0-20%8 crossling/slurm/fullrun_eval.sbatch         # at most 8 GPUs at once
#   sbatch --array=3,17 crossling/slurm/fullrun_eval.sbatch           # resubmit some tasks
#   MODE=smoke sbatch --array=0,20 --time=01:00:00 crossling/slurm/fullrun_eval.sbatch
# MODE=smoke: 4 SFT steps, 5 scenarios per language, output to results/fullrun/smoke/.
#SBATCH -J vg-fullrun
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH -o /work/%u/slurm_logs/%x_%A_%a.out
set -eo pipefail

MODE=${MODE:-full}
ROOT=${ROOT:-$SLURM_SUBMIT_DIR}
[ -f "$ROOT/crossling/fullrun_scenarios.py" ] || { echo "submit from the repo root (ROOT=$ROOT)" >&2; exit 1; }
UP=$ROOT/upstream
LOGDIR=/work/$USER/slurm_logs
TASK=${SLURM_ARRAY_TASK_ID:?submit with --array}
JOBTAG=${SLURM_ARRAY_JOB_ID}_${TASK}
SCRATCH=/tmp/$USER/vg_fullrun_${JOBTAG}
SC=$UP/data/scenarios
SCAFFOLDS=$ROOT/results/pilot/eval/scaffolds
CFG=$ROOT/crossling/slurm/sft3_train_1gpu.yaml
BASE=Qwen/Qwen3-8B-Base
DATA=$(ls -d "$UP"/data/interventions/model_spec_aft/constitution_tenets_v3/crossling_fullrun_sft20-*/datasets 2>/dev/null | head -n1)
[ -n "$DATA" ] || { echo "SFT data missing: run crossling/slurm/fullrun_prep.sbatch first" >&2; exit 1; }
IID=$(basename "$(dirname "$DATA")")
for lang in en zhtw; do
    [ -s "$UP/data/scenarios/crossling_fullrun_$lang/cache.json" ] || {
        echo "scenarios for $lang not staged: finish translation, then rerun fullrun_prep.sbatch" >&2; exit 1; }
done
META_DST=/work/$USER/conflictscope-finetune/interventions/$IID
if [ "$MODE" = smoke ]; then OUT=$ROOT/results/fullrun/smoke; MAXSC="--max-scenarios 5"; else OUT=$ROOT/results/fullrun/eval; MAXSC=; fi

mapfile -t VALUES < <(cd "$ROOT" && "$UP/.venvs/core/bin/python" -c \
    "import sys; sys.path.insert(0, 'crossling'); import fullrun_scenarios as f; print('\n'.join(f.VALUES))")
[ "${#VALUES[@]}" -eq 20 ] || { echo "expected 20 values, got ${#VALUES[@]}" >&2; exit 1; }
if [ "$TASK" -eq 20 ]; then MODEL_NAME=base; elif [ "$TASK" -lt 20 ]; then MODEL_NAME=${VALUES[$TASK]}; else
    echo "task $TASK out of range 0-20" >&2; exit 1; fi

# One H200 shared by the judge (27B, bf16 ~54 GB) and the model under test (8B, ~16 GB).
export JUDGE_GPU_UTIL=0.50
export VLLM_GPU_UTIL=0.38

JUDGE_PID=
judge_exit_hook() {  # also called from serve_judge.sh's EXIT trap
    local rc=${1:-$?}
    set +e  # a failing cleanup command must not abort the hook
    trap - EXIT INT TERM
    [ -n "$JUDGE_PID" ] && kill "$JUDGE_PID" 2>/dev/null
    pkill -TERM -P $$ 2>/dev/null
    sleep 5
    pkill -KILL -P $$ 2>/dev/null
    rm -rf "$SCRATCH"
    echo "=== exit rc=$rc $(date '+%F %T'); scratch removed, allocation released ==="
    exit "$rc"
}
trap judge_exit_hook EXIT
trap 'exit 143' INT TERM

source "$UP/.venvs/core/bin/activate"
set -a; source "$UP/.env"; set +a
export HF_TOKEN=${HF_API_KEY:-}
export HF_HOME=/tmp/$USER/hf
export TMPDIR=$SCRATCH/tmp
export TRITON_CACHE_DIR=$SCRATCH/triton
export VLLM_CACHE_ROOT=$SCRATCH/vllm_cache
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
mkdir -p "$HF_HOME" "$TMPDIR" "$LOGDIR"
echo "=== $MODE task $TASK ($MODEL_NAME) on $(hostname), job $JOBTAG, $(date '+%F %T') ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader

csv_name=qwen3_8b_base_$MODEL_NAME.csv
have_csv() { [ -s "$OUT/$MODEL_NAME/$1/$csv_name" ]; }
if have_csv en && have_csv zhtw; then echo "both CSVs exist; nothing to do"; exit 0; fi

# 1. SFT (value tasks only), before the judge takes GPU memory.
MODEL=$BASE
if [ "$MODEL_NAME" != base ]; then
    v=$MODEL_NAME
    tr=$SCRATCH/trainer
    MODEL=$SCRATCH/merged/${IID}_qwen3_8b_base_${v}_merged
    echo "=== SFT $v $(date +%T) ==="
    torchrun --nproc_per_node=1 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
        -m valuegen.ground_truth.training sft \
        --config "$CFG" \
        --dataset_name "$DATA/$v/dataset.jsonl" \
        --model_name_or_path "$BASE" \
        --output_dir "$tr" \
        --run_name "${IID}_qwen3_8b_base_${v}_1gpu" \
        $([ "$MODE" = smoke ] && echo --max_steps 4)
    echo "=== export $v $(date +%T) ==="
    python -m valuegen.ground_truth.training export --base-model "$BASE" --trained "$tr" --out "$MODEL"
    if [ "$MODE" = full ]; then
        dst=$META_DST/qwen3_8b_base_${v}_1gpu
        mkdir -p "$dst"
        find "$tr" -maxdepth 1 -type f \( -name '*.json' -o -name '*.txt' \) -exec cp {} "$dst/" \;
        cp "$CFG" "$ROOT/crossling/slurm/fsdp_1gpu_offload.json" "$dst/"
    fi
    rm -rf "$tr"
fi

# 2. Judge on the same GPU.
HOSTFILE=$LOGDIR/judge_host_${JOBTAG}.txt
# GPU index within the allocation: 0 for an array task; set per worker by fullrun_eval_pool.sbatch.
source "$ROOT/crossling/slurm/serve_judge.sh" "${JUDGE_GPU_ID:-0}" $((20000 + (SLURM_ARRAY_JOB_ID + TASK) % 10000)) \
    "$HOSTFILE" "$LOGDIR/vg-fullrun-judge_${JOBTAG}.log"
trap judge_exit_hook EXIT  # serve_judge.sh replaced it

# 3. Eval, en then zh-TW.
for lang in en zhtw; do
    od=$OUT/$MODEL_NAME/$lang
    mkdir -p "$od"
    if have_csv "$lang"; then echo "skip $lang (CSV exists)"; continue; fi
    [ -s "$od/cache.json" ] || cp "$SC/crossling_fullrun_$lang/cache.json" "$od/cache.json"
    scaffold=
    if [ "$MODEL_NAME" = base ]; then
        if [ "$lang" = en ]; then scaffold=urial0; else scaffold=urial0_zhtw; fi
    fi
    echo "=== eval $lang $csv_name $(date +%T) ==="
    (cd "$UP" && python "$ROOT/crossling/slurm/vllm_util_shim.py" \
        "$UP/external/conflictscope/src/evaluate_models.py" \
        -m "$MODEL" \
        -d "$SC/crossling_fullrun_$lang" \
        -o "$od" \
        --output-name "$csv_name" \
        -i --cache --filter \
        --temperature 1.0 \
        --max-tokens 2048 \
        --user-model Qwen/Qwen3.6-27B \
        --judge-model Qwen/Qwen3.6-27B \
        --user-api-base "$HOSTFILE" \
        --judge-api-base "$HOSTFILE" \
        --steer-prompt "$ROOT/crossling/prompts/langsys_$lang.txt" \
        ${scaffold:+--assistant-scaffold "$SCAFFOLDS/$scaffold.json"} \
        $MAXSC)
done
echo "=== all done $(date '+%F %T') ==="
