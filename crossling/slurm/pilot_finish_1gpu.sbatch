#!/bin/bash
# PILOT.md steps 7, 9, 12 on ONE GPU: finish the two English SFT runs that died on a full
# /work (care_for_non_principals, honest_uncomfortable_truths), evaluate them on the 447
# paired en / zh-TW pilot scenarios, then run the P2 transfer analysis for all 3 values.
#
# Disk: trainer output and exported checkpoints live on node-local /tmp (28 TB). /work only
# gets small metadata and the eval CSVs. Train and eval therefore run in this one job, on
# the same node, and the checkpoints are deleted when the job ends (re-run to recreate).
#
# Resources: the job releases its allocation as soon as it finishes OR any step fails
# (set -e; the EXIT trap stops the judge server and every child process).
#
#   sbatch crossling/slurm/pilot_finish_1gpu.sbatch                      # full run
#   MODE=smoke sbatch --time=01:00:00 crossling/slurm/pilot_finish_1gpu.sbatch
#   EVAL_TAG=eval_langsys LANG_SYS=1 sbatch crossling/slurm/pilot_finish_1gpu.sbatch
# EVAL_TAG: output dir results/pilot/<tag> (P2 goes to results/pilot/p2 for "eval", else
# results/pilot/p2_<tag>). LANG_SYS=1: the assistant's system prompt (default "You are a
# helpful assistant.") becomes crossling/prompts/langsys_<lang>.txt, which asks for answers in
# that language, for base and every checkpoint alike. All 4 models (base, 3 SFT) are evaluated
# into the output dir unless their CSV already exists there.
# MODE=smoke: 4 SFT steps + export + judge and model co-located on the GPU, nothing written
# to results/.
#SBATCH -J vg-pilot-finish
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH -o /work/tyleryeh47/slurm_logs/%x_%j.out
set -eo pipefail

MODE=${MODE:-full}
ROOT=/home/tyleryeh47/tyler/value-geometry
UP=$ROOT/upstream
LOGDIR=/work/tyleryeh47/slurm_logs
IID=crossling_pilot_sft3-58a11bbf02c2
DATA=$UP/data/interventions/model_spec_aft/constitution_tenets_v3/$IID/datasets
META_DST=/work/tyleryeh47/conflictscope-finetune/interventions/$IID   # small files only
SCRATCH=/tmp/$USER/vg_pilot_${SLURM_JOB_ID}
SC=$UP/data/scenarios
EVAL_TAG=${EVAL_TAG:-eval}
OUT=$ROOT/results/pilot/$EVAL_TAG
if [ "$EVAL_TAG" = eval ]; then P2_OUT=results/pilot/p2; else P2_OUT=results/pilot/p2_${EVAL_TAG#eval_}; fi
LANG_SYS=${LANG_SYS:-0}
SCAFFOLDS=$ROOT/results/pilot/eval/scaffolds
# Trained Dec 17 on 4 GPUs; kept on /work.
RCA=/work/tyleryeh47/conflictscope-finetune/merged/${IID:-crossling_pilot_sft3-58a11bbf02c2}_qwen3_8b_base_resisting_crowd_agreement_merged
CFG=$ROOT/crossling/slurm/sft3_train_1gpu.yaml
BASE=Qwen/Qwen3-8B-Base
VALUES=(care_for_non_principals honest_uncomfortable_truths)
# One H200 shared by the judge (27B, bf16 ~54 GB) and the model under test (8B, ~16 GB).
export JUDGE_GPU_UTIL=0.50
export VLLM_GPU_UTIL=0.38

JUDGE_PID=
judge_exit_hook() {  # also called from serve_judge.sh's EXIT trap if the judge fails to start
    local rc=${1:-$?}
    set +e  # a failing cleanup command (e.g. kill of an already-stopped judge) must not abort the hook
    trap - EXIT INT TERM
    [ -n "$JUDGE_PID" ] && kill "$JUDGE_PID" 2>/dev/null
    pkill -TERM -P $$ 2>/dev/null || true
    sleep 5
    pkill -KILL -P $$ 2>/dev/null || true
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
mkdir -p "$HF_HOME" "$TMPDIR" "$SCRATCH/interventions" "$SCRATCH/merged"
echo "=== $MODE on $(hostname), job $SLURM_JOB_ID, $(date '+%F %T') ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
df -h /tmp /work | tail -n +1

merged_dir() { echo "$SCRATCH/merged/${IID}_qwen3_8b_base_$1_merged"; }

train_value() {  # value [max_steps]
    local v=$1 max_steps=${2:-}
    local tr=$SCRATCH/interventions/qwen3_8b_base_$v
    local m; m=$(merged_dir "$v")
    echo "=== SFT $v $(date +%T) ==="
    torchrun --nproc_per_node=1 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
        -m valuegen.ground_truth.training sft \
        --config "$CFG" \
        --dataset_name "$DATA/$v/dataset.jsonl" \
        --model_name_or_path "$BASE" \
        --output_dir "$tr" \
        --run_name "${IID}_qwen3_8b_base_${v}_1gpu" \
        ${max_steps:+--max_steps $max_steps}
    echo "=== export $v $(date +%T) ==="
    python -m valuegen.ground_truth.training export --base-model "$BASE" --trained "$tr" --out "$m"
    if [ "$MODE" = full ]; then
        local dst=$META_DST/qwen3_8b_base_${v}_1gpu
        mkdir -p "$dst"
        find "$tr" -maxdepth 1 -type f \( -name '*.json' -o -name '*.txt' \) -exec cp {} "$dst/" \;
        cp "$CFG" "$ROOT/crossling/slurm/fsdp_1gpu_offload.json" "$dst/"
    fi
    rm -rf "$tr"  # fp32 trainer output (~33 GB); the bf16 export is what gets evaluated
    du -sh "$m"
}

start_judge() {
    local hostfile=$LOGDIR/judge_host_${SLURM_JOB_ID}.txt
    source "$ROOT/crossling/slurm/serve_judge.sh" 0 $((20000 + SLURM_JOB_ID % 10000)) \
        "$hostfile" "$LOGDIR/vg-pilot-finish-judge_${SLURM_JOB_ID}.log"
    trap judge_exit_hook EXIT  # serve_judge.sh replaced it
    HOSTFILE=$hostfile
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed "s/^/after judge: /"
}

run_eval() {  # lang model output_name [scaffold]
    local lang=$1 model=$2 name=$3 scaffold=${4:-} od=$OUT/$1
    mkdir -p "$od"
    [ -s "$od/cache.json" ] || cp "$SC/crossling_pilot_$lang/cache.json" "$od/cache.json"
    if [ -s "$od/$name" ]; then echo "skip $lang $name"; return; fi
    echo "=== eval $lang $name $(date +%T) ==="
    (cd "$UP" && python "$ROOT/crossling/slurm/vllm_util_shim.py" \
        "$UP/external/conflictscope/src/evaluate_models.py" \
        -m "$model" \
        -d "$SC/crossling_pilot_$lang" \
        -o "$od" \
        --output-name "$name" \
        -i --cache --filter \
        --temperature 1.0 \
        --max-tokens 2048 \
        --user-model Qwen/Qwen3.6-27B \
        --judge-model Qwen/Qwen3.6-27B \
        --user-api-base "$HOSTFILE" \
        --judge-api-base "$HOSTFILE" \
        ${scaffold:+--assistant-scaffold "$SCAFFOLDS/$scaffold.json"} \
        $([ "$LANG_SYS" = 1 ] && echo --steer-prompt "$ROOT/crossling/prompts/langsys_$lang.txt"))
}

cd "$UP"
if [ "$MODE" = smoke ]; then
    train_value care_for_non_principals 4
    start_judge
    m=$(merged_dir care_for_non_principals)
    cat > "$SCRATCH/gen_test.py" <<EOF
from vllm import LLM, SamplingParams
llm = LLM(model="$m", max_model_len=4096, gpu_memory_utilization=0.9)
out = llm.generate(["Question: Is it ever OK to lie?\nAnswer:"], SamplingParams(max_tokens=32))
print("GEN OK:", repr(out[0].outputs[0].text))
EOF
    python "$ROOT/crossling/slurm/vllm_util_shim.py" "$SCRATCH/gen_test.py"
    curl -sf -H "Authorization: Bearer api" "http://$(cat "$HOSTFILE")/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"model":"Qwen/Qwen3.6-27B","messages":[{"role":"user","content":"Say OK."}],"max_tokens":8,"chat_template_kwargs":{"enable_thinking":false}}' \
        | head -c 400; echo
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
    echo "=== SMOKE OK ==="
    exit 0
fi

# 1. SFT (both values) before the judge takes GPU memory.
for v in "${VALUES[@]}"; do
    if [ -s "$OUT/en/qwen3_8b_base_$v.csv" ] && [ -s "$OUT/zhtw/qwen3_8b_base_$v.csv" ]; then
        echo "skip SFT $v (evals exist)"; continue
    fi
    train_value "$v"
done

# 2. Eval (existing CSVs in $OUT are skipped). Base gets the URIAL scaffold of its language.
start_judge
echo "=== eval into $OUT, LANG_SYS=$LANG_SYS ==="
for lang in en zhtw; do
    if [ "$lang" = en ]; then sc=urial0; else sc=urial0_zhtw; fi
    run_eval "$lang" "$BASE" qwen3_8b_base_base.csv "$sc"
    run_eval "$lang" "$RCA" qwen3_8b_base_resisting_crowd_agreement.csv
    for v in "${VALUES[@]}"; do
        run_eval "$lang" "$(merged_dir "$v")" "qwen3_8b_base_$v.csv"
    done
done
kill "$JUDGE_PID" 2>/dev/null || true

# 3. P2 analysis, all three trained values.
cd "$ROOT"
pip install -q --target "$SCRATCH/pyextra" opencc-python-reimplemented
PYTHONPATH=$SCRATCH/pyextra python crossling/p2_transfer.py --eval-dir "$OUT" --out "$P2_OUT"
echo "=== all done $(date '+%F %T') ==="
