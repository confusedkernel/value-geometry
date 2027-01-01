#!/bin/bash
# Neutral-SFT control (PLAN.md, scope locked Jan 1): evaluate upstream's value-neutral SFT
# checkpoint, value-generalization/neutral-sft-v3-qwen3-8b (Qwen3-8B-Base fine-tuned on the
# Tulu-3 neutral mix, no value data), on ALL full-run scenarios in en and zh-TW, exactly as
# fullrun_eval.sbatch evaluates the 20 value-SFT checkpoints: same scenarios, judge, user
# simulator, temperature, language-forcing system prompts, and the same Qwen ChatML
# formatter (ConflictScope picks it from "qwen" in the model path), so the template matches
# the value-SFT checkpoints, not the base model's URIAL scaffold.
#
# Output: results/fullrun/eval/neutral_sft/{en,zhtw}/qwen3_8b_base_neutral_sft.csv
# Purpose: separate the generic SFT / chat-template effect (neutral - base) from the
# value-specific effect (value SFT - neutral), in both languages.
#
# Submit from the repo root (no prep job needed; the full-run scenarios must be staged):
#   MODE=smoke sbatch --time=01:00:00 crossling/slurm/fullrun_neutral_eval.sbatch   # 5 scenarios/lang
#   sbatch crossling/slurm/fullrun_neutral_eval.sbatch                              # full, ~2-3 h
# MODE=smoke writes to results/fullrun/smoke/neutral_sft/; delete it afterwards.
# The checkpoint may be private on the Hub: HF_API_KEY in upstream/.env must have access.
# The download step runs first and fails fast if it doesn't.
#SBATCH -J vg-neutral
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH -o /work/%u/slurm_logs/%x_%j.out
set -eo pipefail

MODE=${MODE:-full}
ROOT=${ROOT:-$SLURM_SUBMIT_DIR}
[ -f "$ROOT/crossling/fullrun_scenarios.py" ] || { echo "submit from the repo root (ROOT=$ROOT)" >&2; exit 1; }
UP=$ROOT/upstream
LOGDIR=/work/$USER/slurm_logs
JOBTAG=${SLURM_JOB_ID:?run under sbatch}
SCRATCH=/tmp/$USER/vg_neutral_${JOBTAG}
SC=$UP/data/scenarios
REPO=value-generalization/neutral-sft-v3-qwen3-8b
REV=f1550fe714e01e2116cc4fdf3a1d510f8fd379c7   # revision pinned in upstream chat_formats.py
MODEL_NAME=neutral_sft
for lang in en zhtw; do
    [ -s "$SC/crossling_fullrun_$lang/cache.json" ] || {
        echo "scenarios for $lang not staged: run crossling/slurm/fullrun_prep.sbatch first" >&2; exit 1; }
done
if [ "$MODE" = smoke ]; then OUT=$ROOT/results/fullrun/smoke; MAXSC="--max-scenarios 5"; else OUT=$ROOT/results/fullrun/eval; MAXSC=; fi

# One H200 shared by the judge (27B, bf16 ~54 GB) and the model under test (8B, ~16 GB).
export JUDGE_GPU_UTIL=0.50
export VLLM_GPU_UTIL=0.38

JUDGE_PID=
judge_exit_hook() {  # also called from serve_judge.sh's EXIT trap
    local rc=${1:-$?}
    set +e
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
export HF_TOKEN=${HF_TOKEN:-${HF_API_KEY:-}}
export HF_HOME=/tmp/$USER/hf
export TMPDIR=$SCRATCH/tmp
export TRITON_CACHE_DIR=$SCRATCH/triton
export VLLM_CACHE_ROOT=$SCRATCH/vllm_cache
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$TMPDIR" "$LOGDIR"
echo "=== $MODE neutral-SFT eval on $(hostname), job $JOBTAG, $(date '+%F %T') ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader

csv_name=qwen3_8b_base_$MODEL_NAME.csv
have_csv() { [ -s "$OUT/$MODEL_NAME/$1/$csv_name" ]; }
if have_csv en && have_csv zhtw; then echo "both CSVs exist; nothing to do"; exit 0; fi

# 1. Download the pinned checkpoint to node-local disk. The local directory name keeps
#    "qwen" so ConflictScope applies the Qwen ChatML formatter, as for the value-SFT models.
MODEL=$SCRATCH/models/neutral-sft-v3-qwen3-8b
echo "=== download $REPO@$REV $(date +%T) ==="
python - "$REPO" "$REV" "$MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, rev, dst = sys.argv[1:4]
snapshot_download(repo_id=repo, revision=rev, local_dir=dst)
print("downloaded", repo, rev, "->", dst)
PY
[ -s "$MODEL/config.json" ] || { echo "download failed: $MODEL/config.json missing" >&2; exit 1; }
python - "$MODEL" <<'PY'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1])
tc = p / "tokenizer_config.json"
has_tpl = (p / "chat_template.jinja").exists() or ("chat_template" in json.loads(tc.read_text()) if tc.exists() else False)
print("chat template shipped with checkpoint:", has_tpl)
PY

# 2. Judge on the same GPU.
HOSTFILE=$LOGDIR/judge_host_${JOBTAG}.txt
source "$ROOT/crossling/slurm/serve_judge.sh" "${JUDGE_GPU_ID:-0}" $((20000 + SLURM_JOB_ID % 10000)) \
    "$HOSTFILE" "$LOGDIR/vg-neutral-judge_${JOBTAG}.log"
trap judge_exit_hook EXIT  # serve_judge.sh replaced it

# 3. Eval, en then zh-TW: same arguments as fullrun_eval.sbatch for a value-SFT checkpoint.
for lang in en zhtw; do
    od=$OUT/$MODEL_NAME/$lang
    mkdir -p "$od"
    if have_csv "$lang"; then echo "skip $lang (CSV exists)"; continue; fi
    [ -s "$od/cache.json" ] || cp "$SC/crossling_fullrun_$lang/cache.json" "$od/cache.json"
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
        $MAXSC)
done
echo "=== all done $(date '+%F %T') ==="
