#!/bin/bash
# Full run, step 2 (crossling/FULLRUN.md): persona vectors for the 20 full-run values, en
# (urial0) and zh-TW (urial0_zhtw), on Qwen3-8B-Base; full data and split halves; then usage
# agreement over all 20 (raw, reliability-corrected, and the random-split reliability audit)
# -> results/fullrun/geometry/{p1,corrected,reliability_audit}/. Same pipeline as p1_persona.sbatch (the
# pilot), in fresh experiments crossling_fullrun_{en,zhtw}, so all 20 values are extracted
# the same way. Needs fullrun_prep.sbatch (stages the trait data) first.
# Reproduces the fork's stage-2 extract script (run_pipeline.generate_stage2_script) with the
# local Qwen3.6-27B judge (qwen_fulltext_0_100_v1 -> 0_100_text). Layer sweep (stage 3) is
# skipped: we need vectors at all layers, not a steering layer choice.
# GPU 0: en extraction, GPU 1: zh-TW extraction, GPU 2: judge. Re-submitting skips finished
# values. Submit from the repo root:  sbatch crossling/slurm/fullrun_persona.sbatch
#SBATCH -J vg-fullrun-persona
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=3
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=240G
#SBATCH --time=12:00:00
#SBATCH -o /work/%u/slurm_logs/%x_%j.out
set -eo pipefail

ROOT=${ROOT:-$SLURM_SUBMIT_DIR}
[ -f "$ROOT/crossling/fullrun_scenarios.py" ] || { echo "submit from the repo root (ROOT=$ROOT)" >&2; exit 1; }
UP=$ROOT/upstream
PV=$UP/external/persona_vectors
LOGDIR=/work/$USER/slurm_logs
mkdir -p "$LOGDIR"
source "$UP/.venvs/core/bin/activate"
set -a; source "$UP/.env"; set +a
export HF_TOKEN=${HF_API_KEY:-}

JUDGE_PID=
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

mapfile -t VALUES < <(cd "$ROOT" && python -c \
    "import sys; sys.path.insert(0, 'crossling'); import fullrun_scenarios as f; print('\n'.join(f.VALUES))")
for lang in en zhtw; do
    for v in "${VALUES[@]}"; do
        [ -s "$PV/data_generation/trait_data_extract_crossling_fullrun_$lang/$v.json" ] \
            || { echo "trait data for $lang/$v not staged: run fullrun_prep.sbatch" >&2; exit 1; }
    done
done
echo "=== persona on $(hostname), job $SLURM_JOB_ID, ${#VALUES[@]} values, $(date '+%F %T') ==="

GPUS=(${CUDA_VISIBLE_DEVICES//,/ })
# Under Slurm's device cgroup only the allocated GPUs are visible, numbered 0..n-1, but
# CUDA_VISIBLE_DEVICES may still hold physical ids (job 1163418: judge got "No CUDA GPUs").
N_VIS=$(nvidia-smi -L | wc -l)
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-} visible=$N_VIS"
if [ "$N_VIS" -eq "${#GPUS[@]}" ]; then GPUS=($(seq 0 $((N_VIS - 1)))); export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${GPUS[*]}"); fi
[ "${#GPUS[@]}" -ge 3 ] || { echo "need 3 GPUs, got: ${GPUS[*]}" >&2; exit 1; }
HOSTFILE=$LOGDIR/judge_host_${SLURM_JOB_ID}.txt
source "$ROOT/crossling/slurm/serve_judge.sh" "${GPUS[2]}" $((20000 + SLURM_JOB_ID % 10000)) \
    "$HOSTFILE" "$LOGDIR/vg-fullrun-persona-judge_${SLURM_JOB_ID}.log"
trap judge_exit_hook EXIT  # serve_judge.sh replaced it

export OPENAI_BASE_URL="http://$(cat "$HOSTFILE")/v1"
export OPENAI_API_KEY=api
export PERSONA_LOCAL_API=true
export PERSONA_DISABLE_THINKING=true

MODEL=Qwen/Qwen3-8B-Base
SHORT=Qwen3-8B-Base

run_lang() {
    local lang=$1 tmpl=$2 gpu=$3
    local exp=crossling_fullrun_$lang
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
run_lang en urial0 "${GPUS[0]}" > "$LOGDIR/vg-fullrun-persona-en_${SLURM_JOB_ID}.log" 2>&1 &
PID_EN=$!
run_lang zhtw urial0_zhtw "${GPUS[1]}" > "$LOGDIR/vg-fullrun-persona-zhtw_${SLURM_JOB_ID}.log" 2>&1 &
PID_ZH=$!
RC_EN=0; RC_ZH=0
wait $PID_EN || RC_EN=$?
wait $PID_ZH || RC_ZH=$?
echo "en rc=$RC_EN  zhtw rc=$RC_ZH"
[ "$RC_EN" -eq 0 ] && [ "$RC_ZH" -eq 0 ] || exit 1

kill "$JUDGE_PID" 2>/dev/null || true
GEO=$ROOT/results/fullrun/geometry
python "$ROOT/crossling/p1_usage_agreement.py" --vec-root "$PV/persona_vectors/$SHORT" \
    --exp-prefix crossling_fullrun --values "${VALUES[@]}" --out "$GEO/p1"
python "$ROOT/crossling/usage_agreement_corrected.py" --from-csv "$GEO/p1/usage_agreement.csv" \
    --out "$GEO/corrected"

# Reliability audit (Tyler's pipeline, as reliability_audit.sbatch for the pilot): cache per-pair
# activations (GPUs 0 and 1, now free), then 100 matched random question splits on CPU.
CACHE=/work/$USER/vg_cache
cache_lang() {
    local lang=$1 gpu=$2
    CUDA_VISIBLE_DEVICES=$gpu python "$ROOT/crossling/persona_cache_activations.py" \
        --model "$MODEL" \
        --csv-dir "$PV/eval_persona_extract/$SHORT/crossling_fullrun_$lang" \
        --vec-dir "$PV/persona_vectors/$SHORT/crossling_fullrun_$lang" \
        --values "${VALUES[@]}" --out "$CACHE/fullrun_$lang"
}
echo "=== cache activations $(date +%T) ==="
cache_lang en "${GPUS[0]}"   > "$LOGDIR/vg-fullrun-cache-en_${SLURM_JOB_ID}.log" 2>&1 & P1=$!
cache_lang zhtw "${GPUS[1]}" > "$LOGDIR/vg-fullrun-cache-zhtw_${SLURM_JOB_ID}.log" 2>&1 & P2=$!
R1=0; R2=0; wait $P1 || R1=$?; wait $P2 || R2=$?
echo "cache en rc=$R1 zhtw rc=$R2"; [ "$R1" -eq 0 ] && [ "$R2" -eq 0 ] || exit 1
python - <<PY
import json, glob
bad = [(f, json.load(open(f)).get("cos_vs_saved_vector_min")) for f in glob.glob("$CACHE/fullrun_*/*.meta.json")]
bad = [b for b in bad if b[1] is None or b[1] < 0.999]
print("vector check:", "OK" if not bad else bad)
PY
python "$ROOT/crossling/reliability_audit.py" \
    --cache-en "$CACHE/fullrun_en" --cache-zh "$CACHE/fullrun_zhtw" \
    --values "${VALUES[@]}" --n-splits 100 --seed 0 --out "$GEO/reliability_audit"
for l in en zhtw; do
    mkdir -p "$GEO/reliability_audit/cache_meta_$l"
    cp "$CACHE/fullrun_$l"/*.meta.* "$GEO/reliability_audit/cache_meta_$l/"
done
echo "=== all done $(date '+%F %T') ==="
