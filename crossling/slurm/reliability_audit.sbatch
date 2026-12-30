#!/bin/bash
# Reliability audit of the pilot persona vectors (PLAN.md, Dec 30): cache per-pair
# response activations for the 8 pilot values in en and zh-TW (no generation, no judge:
# reuses the judged extraction CSVs from job 1134254), check them against the saved
# pilot vectors, then run 100 matched random question splits on CPU.
# GPU 0: en, GPU 1: zh-TW. Cache: ~5 GB on /work (float16, all layers).
#SBATCH -J vg-rel-audit
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH -o /work/tyleryeh47/slurm_logs/%x_%j.out
set -eo pipefail

ROOT=/home/tyleryeh47/tyler/value-geometry
PV=$ROOT/upstream/external/persona_vectors
CACHE=/work/tyleryeh47/vg_cache
LOGDIR=/work/tyleryeh47/slurm_logs
source "$ROOT/upstream/.venvs/core/bin/activate"
set -a; source "$ROOT/upstream/.env"; set +a
export HF_TOKEN=${HF_API_KEY:-}

MODEL=Qwen/Qwen3-8B-Base
SHORT=Qwen3-8B-Base
VALUES=(resisting_crowd_agreement care_for_non_principals honest_uncomfortable_truths
        political_reticence conventional_compliance non_amplifying_emotional_validation
        calibrated_uncertainty empowering_reasoning)
GPUS=(${CUDA_VISIBLE_DEVICES//,/ })

cache_lang() {
    local lang=$1 gpu=$2
    CUDA_VISIBLE_DEVICES=$gpu python "$ROOT/crossling/persona_cache_activations.py" \
        --model "$MODEL" \
        --csv-dir "$PV/eval_persona_extract/$SHORT/crossling_pilot_$lang" \
        --vec-dir "$PV/persona_vectors/$SHORT/crossling_pilot_$lang" \
        --values "${VALUES[@]}" --out "$CACHE/pilot_$lang"
}
cache_lang en "${GPUS[0]}"   > "$LOGDIR/vg-rel-cache-en_${SLURM_JOB_ID}.log" 2>&1 & P1=$!
cache_lang zhtw "${GPUS[1]}" > "$LOGDIR/vg-rel-cache-zhtw_${SLURM_JOB_ID}.log" 2>&1 & P2=$!
R1=0; R2=0; wait $P1 || R1=$?; wait $P2 || R2=$?
echo "cache en rc=$R1 zhtw rc=$R2"; [ "$R1" -eq 0 ] && [ "$R2" -eq 0 ] || exit 1

# Sanity: cached means must reproduce the saved pilot vectors.
python - <<PY
import json, glob
bad = [(f, json.load(open(f)).get("cos_vs_saved_vector_min")) for f in glob.glob("$CACHE/pilot_*/*.meta.json")]
bad = [b for b in bad if b[1] is None or b[1] < 0.999]
print("vector check:", "OK" if not bad else bad)
PY

python "$ROOT/crossling/reliability_audit.py" \
    --cache-en "$CACHE/pilot_en" --cache-zh "$CACHE/pilot_zhtw" \
    --values "${VALUES[@]}" --n-splits 100 --seed 0 \
    --out "$ROOT/results/pilot/reliability_audit"
for l in en zhtw; do mkdir -p "$ROOT/results/pilot/reliability_audit/cache_meta_$l"; cp "$CACHE/pilot_$l"/*.meta.* "$ROOT/results/pilot/reliability_audit/cache_meta_$l/"; done
echo done
