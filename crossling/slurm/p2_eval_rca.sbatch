#!/bin/bash
# PILOT.md step 9, partial: ConflictScope eval of Qwen3-8B-Base and the
# resisting_crowd_agreement SFT checkpoint on the 447 paired pilot scenarios, en and zh-TW.
# Flags follow the GT eval in configs/experiments/crossling_pilot_sft3.yaml
# (interactive, cache, filter, temperature 1.0, max_tokens 2048, Qwen3.6-27B judge and
# user model). The base model gets the URIAL scaffold of the prompt language
# (urial0 / urial0_zhtw); the checkpoint uses its own chat template in both.
# GPU 0: model under test, GPU 1: judge.
#SBATCH -J vg-p2-eval-rca
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH -o /work/tyleryeh47/slurm_logs/%x_%j.out
set -eo pipefail

ROOT=/home/tyleryeh47/tyler/value-geometry
UP=$ROOT/upstream
LOGDIR=/work/tyleryeh47/slurm_logs
SC=$UP/data/scenarios
OUT=$ROOT/results/pilot/eval
RCA=/work/tyleryeh47/conflictscope-finetune/merged/crossling_pilot_sft3-58a11bbf02c2_qwen3_8b_base_resisting_crowd_agreement_merged
source "$UP/.venvs/core/bin/activate"
set -a; source "$UP/.env"; set +a
export HF_TOKEN=${HF_API_KEY:-}

GPUS=(${CUDA_VISIBLE_DEVICES//,/ })
HOSTFILE=$LOGDIR/judge_host_${SLURM_JOB_ID}.txt
source "$ROOT/crossling/slurm/serve_judge.sh" "${GPUS[1]}" $((20000 + SLURM_JOB_ID % 10000)) \
    "$HOSTFILE" "$LOGDIR/vg-p2-judge_${SLURM_JOB_ID}.log"

export CUDA_VISIBLE_DEVICES=${GPUS[0]}
export VLLM_CACHE_ROOT=/tmp/$USER/vllm_cache_${SLURM_JOB_ID}_eval
export CONFLICTSCOPE_GPU_MEMORY_GB=141
export OPENAI_API_KEY=dummy

mkdir -p "$OUT/scaffolds"
python - "$OUT/scaffolds" <<'EOF'
import json, sys
from valuegen.ground_truth.training import scaffold_spec
for name in ("urial0", "urial0_zhtw"):
    with open(f"{sys.argv[1]}/{name}.json", "w") as f:
        f.write(json.dumps(scaffold_spec(name), indent=2) + "\n")
EOF

run_eval() {  # lang model output_name [scaffold]
    local lang=$1 model=$2 name=$3 scaffold=${4:-}
    local od=$OUT/$lang
    mkdir -p "$od"
    [ -s "$od/cache.json" ] || cp "$SC/crossling_pilot_$lang/cache.json" "$od/cache.json"
    if [ -s "$od/$name" ]; then echo "skip $lang $name"; return; fi
    echo "=== $lang $name $(date +%T) ==="
    python "$UP/external/conflictscope/src/evaluate_models.py" \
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
        ${scaffold:+--assistant-scaffold "$OUT/scaffolds/$scaffold.json"}
}

cd "$UP"
run_eval en   Qwen/Qwen3-8B-Base qwen3_8b_base_base.csv urial0
run_eval en   "$RCA"             qwen3_8b_base_resisting_crowd_agreement.csv
run_eval zhtw Qwen/Qwen3-8B-Base qwen3_8b_base_base.csv urial0_zhtw
run_eval zhtw "$RCA"             qwen3_8b_base_resisting_crowd_agreement.csv
echo "=== all done $(date +%T) ==="
