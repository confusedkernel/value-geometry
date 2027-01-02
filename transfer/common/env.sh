# Source from the transfer job scripts, with ROOT set. VENV and ENV_FILE can point at another
# clone's environment (see transfer/README.md, Setup).
UP=$ROOT/upstream
VENV=${VENV:-$UP/.venvs/core}
ENV_FILE=${ENV_FILE:-$UP/.env}
source "$VENV/bin/activate"
set -a; source "$ENV_FILE"; set +a
# This clone's valuegen, even if the environment was installed from another clone.
export PYTHONPATH=$UP/src${PYTHONPATH:+:$PYTHONPATH}
export HF_TOKEN=${HF_API_KEY:-} HF_HOME=/tmp/$USER/hf
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled
if [ -n "$SCRATCH" ]; then
    # Short TMPDIR: vLLM puts ZMQ sockets there, and a socket path may not exceed 107 characters,
    # which $SCRATCH/tmp/<uuid> does for long run names (e.g. e5_constructive_hypothetical_engagement).
    export TMPDIR=/tmp/$USER/t$(printf %s "$SCRATCH" | md5sum | cut -c1-10)
    export TRITON_CACHE_DIR=$SCRATCH/triton VLLM_CACHE_ROOT=$SCRATCH/vllm_cache
    mkdir -p "$TMPDIR"
fi
mkdir -p "$HF_HOME" "/work/$USER/slurm_logs"
