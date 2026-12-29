#!/bin/bash
#SBATCH -J vg-p2-analyze
#SBATCH -A mst114552
#SBATCH -p 8gpus
#SBATCH --qos=normal
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -o /work/tyleryeh47/slurm_logs/%x_%j.out
set -eo pipefail
ROOT=/home/tyleryeh47/tyler/value-geometry
cd "$ROOT"
source upstream/.venvs/core/bin/activate
rm -rf /tmp/$USER/pyextra; pip install -q --target /tmp/$USER/pyextra opencc-python-reimplemented
export PYTHONPATH=/tmp/$USER/pyextra
python crossling/p2_transfer.py --eval-dir results/pilot/eval --out results/pilot/p2
