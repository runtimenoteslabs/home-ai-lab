#!/usr/bin/env bash
# Inkling 2 Mini (thinkingmachines/Inkling-2-Mini, revision ed40e7da625f, NVFP4 + MXFP8 checkpoint with its
# built-in DSpark draft) on vLLM's Inkling image, pinned by digest. NVIDIA's 26.10 image can't load its
# looped layers. An alternative second model to Qwen3.6-35B-A3B on port 8001 (see install-inkling.sh).
#   - 0.36 with an FP8 KV cache holds one full 131k request beside Qwen3.8-27B at 0.34, with about
#     30 GiB left for the host. It doesn't fit Qwen3.6's 0.31 at 131k.
#   - DSpark proposes 7 tokens per step. It helps on reasoning-heavy work and costs speed on plain prose.
#   - Reasoning effort defaults to medium here. The model's own default is high, which scored no higher
#     on the task suite (bench/ailab-evals.py) and took about half as long again.
#     Clients override it per request with chat_template_kwargs.reasoning_effort.
# Normally started by systemd (ailab-vllm-inkling.service, SUPERVISED=1), which waits for Qwen3.8-27B
# to finish loading first. Labelled ailab.gpu=true so ailab-memwatch stops it before memory runs out.
# Sampling: the model's own default (temperature 1.0).
set -euo pipefail

NAME="vllm-inkling"
HOST_IP="TAILSCALE_IP"   # ailab's Tailscale address
PORT=8001
MODELS="$HOME/models"
ENV_FILE="$HOME/ailab/vllm/env"   # same API key as port 8000
IMAGE="vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"
MEM=0.36
MAXLEN=131072
EFFORT="${EFFORT:-medium}"

[[ -r "$ENV_FILE" ]] || { echo "missing $ENV_FILE" >&2; exit 1; }
[[ -f "$MODELS/Inkling-2-Mini/model-00001-of-00001.safetensors" ]] || { echo "missing $MODELS/Inkling-2-Mini" >&2; exit 1; }

# keep the previous run's log before removing its container (crash post-mortems)
if docker inspect "$NAME" >/dev/null 2>&1; then
  mkdir -p "$HOME/ailab/logs/vllm"
  docker logs --tail 3000 "$NAME" > "$HOME/ailab/logs/vllm/$NAME-$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
  ls -1t "$HOME/ailab/logs/vllm/$NAME-"*.log 2>/dev/null | tail -n +21 | xargs -r rm -f   # keep the last 20
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true

docker run -d \
  --name "$NAME" \
  --label ailab.gpu=true \
  --restart no \
  --oom-score-adj 500 \
  --log-opt max-size=50m --log-opt max-file=3 \
  --gpus all \
  --ipc host \
  --network host \
  --shm-size=16g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --entrypoint "" \
  --env-file "$ENV_FILE" \
  -e HF_HUB_OFFLINE=1 \
  -e MAX_JOBS=4 -e NVCC_THREADS=2 -e FLASHINFER_NVCC_THREADS=2 \
  -v "$MODELS:/models:ro" \
  "$IMAGE" \
  vllm serve /models/Inkling-2-Mini \
    --served-model-name inkling-2-mini \
    --host "$HOST_IP" \
    --port "$PORT" \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization "$MEM" \
    --max-model-len "$MAXLEN" \
    --max-num-seqs 8 \
    --max-num-batched-tokens 8192 \
    --kv-cache-dtype fp8 \
    --default-chat-template-kwargs "{\"reasoning_effort\":\"$EFFORT\"}" \
    --reasoning-parser inkling \
    --tool-call-parser inkling \
    --enable-auto-tool-choice \
    --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'

echo "started $NAME on http://$HOST_IP:$PORT/v1  (logs: docker logs -f $NAME)"

if [[ "${SUPERVISED:-0}" == "1" ]]; then
  rc=$(docker wait "$NAME")
  echo "$NAME exited with code $rc"
  exit "$rc"
fi
echo "not supervised: stop with 'docker stop $NAME'. Normally use: sudo systemctl start|stop ailab-vllm-inkling"
