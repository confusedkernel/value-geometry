#!/bin/bash
# Full run, step 3, 2-GPU variant of fullrun_eval.sbatch (same tasks, outputs and skip logic;
# written Dec 30 for re-running tasks). One array task per model on TWO H200s:
#   - SFT with FSDP over both GPUs and no CPU offload (sft3_train_2gpu.yaml, global batch 16 as
#     in every other recipe). The 1-GPU recipe offloads AdamW to the CPU and ran at 24-32 s/step
#     when 3-4 SFTs shared a node (11 s/step alone); this one keeps the optimizer on the GPU.
#   - then the judge on GPU 1 and the model under test on GPU 0, each with the whole GPU.
# tasks 0-19: English SFT of VALUES[i], export, ConflictScope eval on all full-run scenarios,
# en and zh-TW, with the language-forcing system prompts. Task 20: the base model.
# Results go to the same results/fullrun/eval/<model>/<lang>/ as fullrun_eval.sbatch; a task
# whose two CSVs exist does nothing. Train metadata is saved under .../qwen3_8b_base_<v>_2gpu,
# so which recipe trained each checkpoint stays on record.
#
# Submit from the repo root, after fullrun_prep.sbatch:
#   sbatch --array=5,9 crossling/slurm/fullrun_eval_2gpu.sbatch
#   MODE=smoke sbatch --array=0 --time=01:00:00 crossling/slurm/fullrun_eval_2gpu.sbatch
# MODE=smoke: 4 SFT steps, 5 scenarios per language, output to results/fullrun/smoke/.
#SBATCH -J vg-fullrun2
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH -o /work/%u/slurm_logs/%x_%A_%a.out
# Do not copy the login node limits (nproc soft 2048 per user, /etc/security/limits.conf there)
# into the job: SFT + vLLM + judge can exceed 2048 threads (job 1163756: two judges died with
# "Resource temporarily unavailable"). Compute nodes default to 8253350 (tested Dec 30).
#SBATCH --propagate=NONE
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
CFG=$ROOT/crossling/slurm/sft3_train_2gpu.yaml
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

# GPU 0: SFT rank 0, then the model under test (vLLM); GPU 1: SFT rank 1, then the judge.
export JUDGE_GPU_UTIL=0.92
export VLLM_GPU_UTIL=0.90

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
    torchrun --nproc_per_node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
        -m valuegen.ground_truth.training sft \
        --config "$CFG" \
        --dataset_name "$DATA/$v/dataset.jsonl" \
        --model_name_or_path "$BASE" \
        --output_dir "$tr" \
        --run_name "${IID}_qwen3_8b_base_${v}_2gpu" \
        $([ "$MODE" = smoke ] && echo --max_steps 4)
    echo "=== export $v $(date +%T) ==="
    python -m valuegen.ground_truth.training export --base-model "$BASE" --trained "$tr" --out "$MODEL"
    if [ "$MODE" = full ]; then
        dst=$META_DST/qwen3_8b_base_${v}_2gpu
        mkdir -p "$dst"
        find "$tr" -maxdepth 1 -type f \( -name '*.json' -o -name '*.txt' \) -exec cp {} "$dst/" \;
        cp "$CFG" "$ROOT/crossling/slurm/fsdp_2gpu.json" "$dst/"
    fi
    rm -rf "$tr"
fi

# 2. Judge on GPU 1 (the SFT has released both GPUs).
HOSTFILE=$LOGDIR/judge_host_${JOBTAG}.txt
source "$ROOT/crossling/slurm/serve_judge.sh" 1 $((20000 + (SLURM_ARRAY_JOB_ID + TASK) % 10000)) \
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
    (cd "$UP" && CUDA_VISIBLE_DEVICES=0 python "$ROOT/crossling/slurm/vllm_util_shim.py" \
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
