#!/bin/bash
# Meaning agreement (PILOT.md, Finding 2): en vs. zh-TW value descriptions, 14 values,
# three multilingual encoders. Encoder weights go to node-local /tmp.
#SBATCH -J vg-meaning
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH -o /work/tyleryeh47/slurm_logs/%x_%j.out
set -eo pipefail

ROOT=/home/tyleryeh47/tyler/value-geometry
source "$ROOT/upstream/.venvs/core/bin/activate"
set -a; source "$ROOT/upstream/.env"; set +a
export HF_TOKEN=${HF_API_KEY:-}
export HF_HOME=/tmp/$USER/hf
mkdir -p "$HF_HOME"

cd "$ROOT"
python crossling/meaning_agreement.py --out results/pilot/meaning
