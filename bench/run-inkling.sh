#!/usr/bin/env bash
# Test container for Inkling 2 Mini (thinkingmachines/Inkling-2-Mini, revision ed40e7da625f, with its
# built-in DSpark draft) on vLLM's Inkling image, pinned by digest below. Flags from vLLM's DGX Spark
# recipe without --privileged, plus the usual test-container limits. Runs on port 8001 beside
# Qwen3.8-27B on 8000, so stop the second model's service first.
# Not a service: --restart no, memwatch can stop it (label ailab.gpu=true).
#   ~/ailab/bench/run-inkling.sh                  # 0.36, 131k, FP8 KV cache, DSpark with 7 tokens
#   SPEC=off ~/ailab/bench/run-inkling.sh         # without the draft
#   KV=auto MEM=0.40 ~/ailab/bench/run-inkling.sh # 16-bit KV cache (needs more than 0.36 at 131k)
#   stop: docker stop -t 30 bench-inkling
set -euo pipefail
NAME="bench-inkling"
HOST_IP="TAILSCALE_IP"
PORT="${PORT:-8001}"
MEM="${MEM:-0.36}"          # 0.31 is too little at 131k
MAXLEN="${MAXLEN:-131072}"  # same as the daily slot
KV="${KV:-fp8}"             # auto (16-bit) is the recipe default
SPEC="${SPEC:-dspark}"      # dspark | off
K="${K:-7}"
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e}"
MODELS="$HOME/models"
ENV_FILE="$HOME/ailab/vllm/env"
LOGS="$HOME/ailab/logs/bench"
avail_gib() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }

for u in ailab-vllm-qwen36 ailab-vllm-inkling; do
  st=$(systemctl show -p ActiveState --value "$u"); [[ "$st" == inactive || "$st" == failed ]] || { echo "$u is $st; stop it first"; exit 1; }
done
for c in vllm-qwen36 vllm-inkling; do
  docker ps --format "{{.Names}}" | grep -qx "$c" && { echo "container $c is running; stop it first"; exit 1; }
done
ss -ltn | grep -q "$HOST_IP:$PORT " && { echo "port $PORT is in use"; exit 1; }
[[ -f "$ENV_FILE" ]] || { echo "missing $ENV_FILE"; exit 1; }
[[ -f "$MODELS/Inkling-2-Mini/model-00001-of-00001.safetensors" ]] || { echo "missing $MODELS/Inkling-2-Mini"; exit 1; }
[ "$(avail_gib)" -ge 55 ] || { echo "only $(avail_gib) GiB free, need >= 55"; exit 1; }
mkdir -p "$LOGS"
if docker inspect "$NAME" >/dev/null 2>&1; then
  docker stop -t 30 "$NAME" >/dev/null 2>&1 || true   # graceful stop first (killing leaks shared memory with --ipc host)
  docker logs "$NAME" > "$LOGS/$NAME-$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
  docker rm -f "$NAME" >/dev/null
fi

SPEC_ARGS=()
[[ "$SPEC" == "dspark" ]] && SPEC_ARGS=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":$K,\"draft_sample_method\":\"probabilistic\"}")

docker run -d --name "$NAME" --label ailab.gpu=true --restart no --oom-score-adj 500 \
  --log-opt max-size=50m --log-opt max-file=3 \
  --gpus all --ipc host --network host --shm-size=16g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --entrypoint "" --env-file "$ENV_FILE" -e HF_HUB_OFFLINE=1 \
  -e MAX_JOBS=4 -e NVCC_THREADS=2 -e FLASHINFER_NVCC_THREADS=2 \
  -v "$MODELS:/models:ro" \
  "$IMAGE" \
  vllm serve /models/Inkling-2-Mini \
    --served-model-name inkling-2-mini \
    --host "$HOST_IP" --port "$PORT" \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization "$MEM" \
    --max-model-len "$MAXLEN" --max-num-seqs 8 --max-num-batched-tokens 8192 \
    --kv-cache-dtype "$KV" \
    --reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice \
    "${SPEC_ARGS[@]}"
echo "started $NAME on $HOST_IP:$PORT (MEM $MEM, MAXLEN $MAXLEN, KV $KV, SPEC $SPEC k=$K, image $IMAGE)"
