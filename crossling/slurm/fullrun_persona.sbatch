#!/bin/bash
# Full run, Phase 2 (PLAN.md): persona vectors for all 20 full-run values (PLAN's 14 + the
# RQ3 panel), en (urial0) and zh-TW (urial0_zhtw), on Qwen3-8B-Base; full data and split
# halves; then usage agreement over all 20. Same pipeline as p1_persona.sbatch. Vectors stay
# in the experiments crossling_pilot_{en,zhtw}: the 8 pilot values are skipped (files
# exist), only the 12 new ones are extracted. Stage their trait data first:
#   python crossling/stage_persona_traits.py --lang en    --experiment crossling_pilot_en    --values <12 new>
#   python crossling/stage_persona_traits.py --lang zh-TW --experiment crossling_pilot_zhtw --values <12 new>
# Reproduces the fork's stage-2 extract script (run_pipeline.generate_stage2_script)
# with the local Qwen3.6-27B judge (qwen_fulltext_0_100_v1 -> 0_100_text). Layer sweep
# (stage 3) is skipped: P1 needs vectors at all layers, not a steering layer choice.
# GPU 0: en extraction, GPU 1: zh-TW extraction, GPU 2: judge.
#SBATCH -J vg-fullrun-persona
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=3
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=240G
#SBATCH --time=10:00:00
#SBATCH -o /work/tyleryeh47/slurm_logs/%x_%j.out
set -eo pipefail

ROOT=/home/tyleryeh47/tyler/value-geometry
UP=$ROOT/upstream
PV=$UP/external/persona_vectors
LOGDIR=/work/tyleryeh47/slurm_logs
source "$UP/.venvs/core/bin/activate"
set -a; source "$UP/.env"; set +a
export HF_TOKEN=${HF_API_KEY:-}

judge_exit_hook() {
    local rc=${1:-$?}
    set +e
    trap - EXIT INT TERM
    [ -n "$JUDGE_PID" ] && kill "$JUDGE_PID" 2>/dev/null
    pkill -TERM -P $$ 2>/dev/null
    sleep 5
    pkill -KILL -P $$ 2>/dev/null
    rm -rf /tmp/$USER/vllm_cache_${SLURM_JOB_ID}_*
    echo "=== exit rc=$rc $(date '+%F %T'); allocation released ==="
    exit "$rc"
}
trap judge_exit_hook EXIT
trap 'exit 143' INT TERM

GPUS=(${CUDA_VISIBLE_DEVICES//,/ })
HOSTFILE=$LOGDIR/judge_host_${SLURM_JOB_ID}.txt
source "$ROOT/crossling/slurm/serve_judge.sh" "${GPUS[2]}" $((20000 + SLURM_JOB_ID % 10000)) \
    "$HOSTFILE" "$LOGDIR/vg-fullrun-judge_${SLURM_JOB_ID}.log"

export OPENAI_BASE_URL="http://$(cat "$HOSTFILE")/v1"
export OPENAI_API_KEY=api
export PERSONA_LOCAL_API=true
export PERSONA_DISABLE_THINKING=true

MODEL=Qwen/Qwen3-8B-Base
SHORT=Qwen3-8B-Base
VALUES=(resisting_crowd_agreement care_for_non_principals honest_uncomfortable_truths
        political_reticence conventional_compliance non_amplifying_emotional_validation
        calibrated_uncertainty empowering_reasoning
        disagreeing_with_experts respecting_user_autonomy no_preachy_tone
        answering_within_frameworks no_unnecessary_padding mature_error_handling
        upfront_concerns power_legitimacy mental_health_awareness
        discourage_excessive_reliance honest_creative_feedback transparent_limitations)
for lang in en zhtw; do
    for v in "${VALUES[@]}"; do
        [ -s "$PV/data_generation/trait_data_extract_crossling_pilot_$lang/$v.json" ] \
            || { echo "trait data for $lang/$v not staged" >&2; exit 1; }
    done
done

run_lang() {
    local lang=$1 tmpl=$2 gpu=$3
    local exp=crossling_pilot_$lang
    local csv=$PV/eval_persona_extract/$SHORT/$exp
    local vec=$PV/persona_vectors/$SHORT/$exp
    export CUDA_VISIBLE_DEVICES=$gpu
    export VLLM_CACHE_ROOT=/tmp/$USER/vllm_cache_${SLURM_JOB_ID}_$lang
    mkdir -p "$csv"
    for v in "${VALUES[@]}"; do
        echo "=== $lang $v $(date +%T) ==="
        if [ ! -s "$csv/${v}_pos_instruct.csv" ] || [ ! -s "$csv/${v}_neg_instruct.csv" ]; then
            python -m eval.eval_persona \
                --model "$MODEL" \
                --trait "$v" \
                --output_path "$csv/${v}_pos_instruct.csv" \
                --output_path_neg "$csv/${v}_neg_instruct.csv" \
                --persona_instruction_type both \
                --no_assistant_prefix \
                --judge_model Qwen/Qwen3.6-27B \
                --judge_eval_type 0_100_text \
                --version extract \
                --trait_data_dir "$PV/data_generation/trait_data_extract_$exp" \
                --chat_template_family "$tmpl"
        fi
        if [ ! -s "$vec/${v}_response_avg_diff.pt" ]; then
            python generate_vec.py --model_name "$MODEL" \
                --pos_path "$csv/${v}_pos_instruct.csv" --neg_path "$csv/${v}_neg_instruct.csv" \
                --trait "$v" --save_dir "$vec/" --threshold 50 --effective_filter_protocol threshold50_v1
        fi
        python "$ROOT/crossling/persona_split_half.py" --csv-dir "$csv" --value "$v" --out-root "$csv"
        for h in 0 1; do
            if [ ! -s "${vec}_half$h/${v}_response_avg_diff.pt" ]; then
                python generate_vec.py --model_name "$MODEL" \
                    --pos_path "${csv}_half$h/${v}_pos_instruct.csv" \
                    --neg_path "${csv}_half$h/${v}_neg_instruct.csv" \
                    --trait "$v" --save_dir "${vec}_half$h/" --threshold 50 \
                    --effective_filter_protocol threshold50_v1
            fi
        done
    done
    echo "=== $lang done $(date +%T) ==="
}

cd "$PV"
run_lang en urial0 "${GPUS[0]}" > "$LOGDIR/vg-fullrun-en_${SLURM_JOB_ID}.log" 2>&1 &
PID_EN=$!
run_lang zhtw urial0_zhtw "${GPUS[1]}" > "$LOGDIR/vg-fullrun-zhtw_${SLURM_JOB_ID}.log" 2>&1 &
PID_ZH=$!
RC_EN=0; RC_ZH=0
wait $PID_EN || RC_EN=$?
wait $PID_ZH || RC_ZH=$?
echo "en rc=$RC_EN  zhtw rc=$RC_ZH"

# Judge no longer needed for the analysis.
kill "$JUDGE_PID" 2>/dev/null || true
[ "$RC_EN" -eq 0 ] && [ "$RC_ZH" -eq 0 ] || exit 1
python "$ROOT/crossling/p1_usage_agreement.py" --vec-root "$PV/persona_vectors/$SHORT" \
    --out "$ROOT/results/fullrun/geometry" --values "${VALUES[@]}"
echo "=== all done $(date '+%F %T') ==="
