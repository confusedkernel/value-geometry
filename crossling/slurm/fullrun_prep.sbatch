#!/bin/bash
# Full run, step 1 (crossling/FULLRUN.md): put every input where upstream's tools read it.
#   1. SFT data: 20 x 5,000 rows from HF (scripts/prepare_sft_data.py, configs/experiments/
#      crossling_fullrun_sft20.yaml) -> upstream/data/interventions/.../<IID>/datasets/
#   2. Scenarios: data/fullrun_scenarios/{scenarios_en.csv, cache_en.json, cache_zh-TW.json}
#      -> upstream/data/scenarios/crossling_fullrun_{en,zhtw}/{fullrun.csv, cache.json}
#   3. Persona trait data for the 20 values -> the persona fork, experiments
#      crossling_fullrun_{en,zhtw} (crossling/stage_persona_traits.py)
# Idempotent; if the zh-TW translation isn't done yet, steps 1 and 3 still run (so the persona job
# can start) and step 2 is skipped: rerun the job after translation. Submit from the repo root:  sbatch crossling/slurm/fullrun_prep.sbatch
#SBATCH -J vg-fullrun-prep
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH -o /work/%u/slurm_logs/%x_%j.out
set -eo pipefail

ROOT=${ROOT:-$SLURM_SUBMIT_DIR}
[ -f "$ROOT/crossling/fullrun_scenarios.py" ] || { echo "submit from the repo root (ROOT=$ROOT)" >&2; exit 1; }
UP=$ROOT/upstream
source "$UP/.venvs/core/bin/activate"
set -a; source "$UP/.env"; set +a
export HF_TOKEN=${HF_API_KEY:-}
cd "$ROOT"
echo "=== prep on $(hostname), job $SLURM_JOB_ID, $(date '+%F %T') ==="

VALUES=$(python -c "import sys; sys.path.insert(0, 'crossling'); import fullrun_scenarios as f; print(' '.join(f.VALUES))")

echo "=== 1. SFT data ==="
(cd "$UP" && python scripts/fetch_eval_inputs.py && \
    python scripts/prepare_sft_data.py -c "$ROOT/configs/experiments/crossling_fullrun_sft20.yaml")

echo "=== 2. scenarios ==="
FS=$ROOT/data/fullrun_scenarios
STAGE_SC=1
for f in scenarios_en.csv cache_en.json cache_zh-TW.json; do
    [ -s "$FS/$f" ] || { echo "WARNING: $FS/$f missing (translation not done): scenarios NOT staged." \
        "Persona can run now; rerun this job before fullrun_eval." >&2; STAGE_SC=0; }
done
for lang in en zhtw; do
    [ "$STAGE_SC" = 1 ] || break
    d=$UP/data/scenarios/crossling_fullrun_$lang
    mkdir -p "$d"
    cp "$FS/scenarios_en.csv" "$d/fullrun.csv"
    if [ "$lang" = en ]; then cp "$FS/cache_en.json" "$d/cache.json"; else cp "$FS/cache_zh-TW.json" "$d/cache.json"; fi
    python - "$d" <<'EOF'
import json, sys, pandas as pd
d = sys.argv[1]
ids = set(pd.read_csv(f"{d}/fullrun.csv").scenario_id)
cache = json.load(open(f"{d}/cache.json"))
assert ids == set(cache), (len(ids), len(cache))
print(f"{d}: {len(ids)} scenarios, cache complete")
EOF
done

echo "=== 3. persona trait data ==="
python crossling/stage_persona_traits.py --lang en --experiment crossling_fullrun_en --values $VALUES
python crossling/stage_persona_traits.py --lang zh-TW --experiment crossling_fullrun_zhtw --values $VALUES
echo "=== prep done $(date '+%F %T') ==="
