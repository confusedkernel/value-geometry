# Source from an sbatch script: serve Qwen3.6-27B (the fixed judge) on one GPU of this
# allocation, with weights on node-local /tmp (configs/cluster.nchc.yaml:
# node_local_hf_home). Serve flags follow upstream evaluation.vllm_serve_cmd.
#   source serve_judge.sh <gpu id> <port> <hostfile> <log file>
# Sets JUDGE_PID and an EXIT trap that stops the server; writes host:port to <hostfile>.

JUDGE_GPU=$1
JUDGE_PORT=$2
JUDGE_HOSTFILE=$3
JUDGE_LOG=$4
JUDGE_MODEL=Qwen/Qwen3.6-27B

mkdir -p "/tmp/$USER/hf"
JUDGE_DIR=$(HF_HOME="/tmp/$USER/hf" hf download "$JUDGE_MODEL" 2>>"$JUDGE_LOG" | tail -n1 | sed "s/^path=//")
[ -s "$JUDGE_DIR/config.json" ] || { echo "judge download failed: '$JUDGE_DIR'" >&2; exit 1; }
echo "judge weights: $JUDGE_DIR"

nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | sed "s/^/gpu mem: /"
rm -f "$JUDGE_HOSTFILE"
CUDA_VISIBLE_DEVICES=$JUDGE_GPU \
VLLM_CACHE_ROOT="/tmp/$USER/vllm_cache_${JOBTAG:-$SLURM_JOB_ID}_judge" \
vllm serve "$JUDGE_DIR" \
    --served-model-name "$JUDGE_MODEL" \
    --dtype bfloat16 \
    --api-key api \
    --port "$JUDGE_PORT" \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization "${JUDGE_GPU_UTIL:-0.92}" \
    --max-model-len 8192 \
    --max-num-seqs 64 \
    --enable-prefix-caching >>"$JUDGE_LOG" 2>&1 &
JUDGE_PID=$!
trap '_rc=$?; kill $JUDGE_PID 2>/dev/null; wait $JUDGE_PID 2>/dev/null; declare -F judge_exit_hook >/dev/null && judge_exit_hook $_rc' EXIT

for _ in $(seq 1 180); do
    curl -sf -H "Authorization: Bearer api" "http://127.0.0.1:$JUDGE_PORT/v1/models" >/dev/null && break
    kill -0 "$JUDGE_PID" 2>/dev/null || { echo "judge server died; see $JUDGE_LOG" >&2; exit 1; }
    sleep 10
done
curl -sf -H "Authorization: Bearer api" "http://127.0.0.1:$JUDGE_PORT/v1/models" >/dev/null \
    || { echo "judge not ready after 30 min; see $JUDGE_LOG" >&2; exit 1; }
echo "127.0.0.1:$JUDGE_PORT" > "$JUDGE_HOSTFILE"
echo "judge ready on GPU $JUDGE_GPU, port $JUDGE_PORT"
