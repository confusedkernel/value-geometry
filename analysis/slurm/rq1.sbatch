#!/bin/bash
# RQ1 behavioral transfer (analysis/behavioral_transfer.py). CPU work; 1 GPU because the
# partition requires one. EVAL / OUT default to the pilot, so this tests the script on data
# already seen; pass EVAL=results/fullrun/eval OUT=results/fullrun/rq1 for the full run, only
# after agreement_per_value.csv is frozen (PLAN.md §0).
#SBATCH -J vg-rq1
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o /work/tyleryeh47/slurm_logs/%x_%j.out
set -eo pipefail
ROOT=/home/tyleryeh47/tyler/value-geometry
cd "$ROOT"
source upstream/.venvs/core/bin/activate
rm -rf /tmp/$USER/pyextra; pip install -q --target /tmp/$USER/pyextra opencc-python-reimplemented
export PYTHONPATH=/tmp/$USER/pyextra
EVAL=${EVAL:-results/pilot/eval_langsys}
OUT=${OUT:-results/pilot/rq1_test}
python analysis/behavioral_transfer.py --eval-dir "$EVAL" --out "$OUT" ${EXTRA:-}
if [ "$EVAL" = results/pilot/eval_langsys ]; then
# Self-check against the pilot's P2 script (same data, same scoring): target ds per language.
python - "$OUT" <<'PY'
import json, sys, pandas as pd
out = sys.argv[1]
pv = pd.read_csv(f"{out}/per_value.csv").query("subset == 'all'").set_index(["metric", "value"])
p2 = json.load(open("results/pilot/p2_langsys/summary.json"))["per_ft"]
bad = 0
for v, s in p2.items():
    for m in ("likert", "choice"):
        a = (pv.loc[(m, v), "ds_en"], pv.loc[(m, v), "ds_zh"])
        b = (s[m]["target_ds_en"], s[m]["target_ds_zhtw"])
        ok = all(abs(x - y) < 1e-6 for x, y in zip(a, b))
        bad += not ok
        print(f"{v:30s} {m:6s} new={a[0]:.4f},{a[1]:.4f} p2={b[0]:.4f},{b[1]:.4f} {'OK' if ok else 'MISMATCH'}")
for m in ("likert", "choice"):
    for l in ("en", "zhtw"):
        G = pd.read_csv(f"{out}/G_{m}_{l}.csv", index_col=0)
        for v in G.index:
            d = pv.loc[(m, v), "ds_en" if l == "en" else "ds_zh"]
            if abs(G.loc[v, v] - d) > 1e-6:
                bad += 1; print("G diag mismatch", m, l, v, G.loc[v, v], d)
print("SELF-CHECK", "PASS" if not bad else f"FAIL ({bad})")
PY
fi
echo "=== done $(date '+%F %T') ==="
