#!/usr/bin/env bash
# Test server for the Qwen4 adapter benchmark: the vllm/qwen4-35b-a3b.sh recipe with LoRA enabled.
# Differences from the recipe:
#   - listens on 127.0.0.1 only, so no other client can share the GPU during a run;
#   - --enable-lora with --max-loras 2, so both adapters stay loaded and the arms can alternate per job;
#   - SPEC=mtp adds the recipe's MTP speculative config (SPEC=none serves without speculation);
#   - MEM 0.55, because the second model on the box is stopped for the run.
# Adapters go in $MODELS/adapters/rdsm and $MODELS/adapters/harness-hub.
# Restore production afterwards: docker stop vllm-qwen4-r && PROFILE=mtp ../../vllm/qwen4-35b-a3b.sh
set -euo pipefail

NAME="vllm-qwen4-r"
HOST_IP="127.0.0.1"
SPEC_MODE="${SPEC:-none}"
PORT=8001
MODELS="$HOME/models"
ENV_FILE="$HOME/ailab/vllm/env"
CACHE="$HOME/ailab/cache/qwen4"
IMAGE="vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
MEM=0.55
MAXLEN=262144
VL=/usr/local/lib/python3.14/dist-packages/vllm
O="$HOME/ailab/vllm/overlay"
PICO_SO="$O/ailab-q4-pico12/so"

[[ -r "$ENV_FILE" ]] || { echo "missing $ENV_FILE" >&2; exit 1; }
[[ -f "$MODELS/Qwen4-35B-A3B-FP8/model.safetensors.index.json" ]] || { echo "missing FP8 model" >&2; exit 1; }
[[ -f "$MODELS/adapters/rdsm/adapter_model.safetensors" ]] || { echo "missing rdsm adapter" >&2; exit 1; }
[[ -f "$MODELS/adapters/harness-hub/adapter_model.safetensors" ]] || { echo "missing harness-hub adapter" >&2; exit 1; }

# Overlay pins, copied verbatim from the production script (mtp profile pins only).
PINS=(
  "ailab-q4-llgemm/low_latency_gemm.pico.py:models/qwen4_exp/nvidia/low_latency_gemm.py:3ef62449eca90449c4c9e00e444d89f372516bc65d1df9bb7ae9f5afa37e51d7"
  "ailab-q4-pico12/ailab_q4_pico12.py:models/qwen4_exp/nvidia/ailab_q4_pico12.py:e22680f986b6913c9b1db2ed07605ae18425ce68baeca090ca57ce8a03820888"
)
PLANS="$O/ailab-q4-llgemm/plans-qf3.json"
PLANS_SHA="7bead81bf6e2a3bdad7e46270cee6ac563b5d340a51332366c33a7122b9494aa"

OVL_ARGS=()
for entry in "${PINS[@]}"; do
  IFS=: read -r f dst want <<<"$entry"
  got=$(sha256sum "$O/$f" | cut -d" " -f1)
  [[ "$got" == "$want" ]] || { echo "overlay $f changed: $got != $want" >&2; exit 1; }
  OVL_ARGS+=(--mount "type=bind,src=$O/$f,dst=$VL/$dst,readonly")
done
[[ "$(sha256sum "$PLANS" | cut -d" " -f1)" == "$PLANS_SHA" ]] || { echo "GEMM plans changed" >&2; exit 1; }
(cd "$PICO_SO" && sha256sum --quiet -c SHA256SUMS) || { echo "pico12 .so changed since it was built" >&2; exit 1; }
OVL_ARGS+=(--mount "type=bind,src=$PLANS,dst=/opt/ailab-q4/plans.json,readonly" -e AILAB_Q4_GEMM_PLANS=/opt/ailab-q4/plans.json
           --mount "type=bind,src=$PICO_SO,dst=/opt/ailab-q4-pico12,readonly" -e AILAB_Q4_PICO12=all)

if docker inspect "$NAME" >/dev/null 2>&1; then
  mkdir -p "$HOME/ailab/logs/vllm"
  docker logs --tail 3000 "$NAME" > "$HOME/ailab/logs/vllm/$NAME-$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
  ls -1t "$HOME/ailab/logs/vllm/$NAME-"*.log 2>/dev/null | tail -n +21 | xargs -r rm -f
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true
SPEC_ARGS=()
if [[ "$SPEC_MODE" == mtp ]]; then
  SPEC_ARGS=(--speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"}')
elif [[ "$SPEC_MODE" != none ]]; then
  echo "SPEC must be none or mtp" >&2; exit 1
fi
mkdir -p "$CACHE/vllm" "$CACHE/flashinfer"

docker run -d \
  --name "$NAME" \
  --label ailab.gpu=true \
  --restart no \
  --oom-score-adj 500 \
  --log-opt max-size=50m --log-opt max-file=3 \
  --gpus all \
  --ipc host \
  --network host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --env-file "$ENV_FILE" \
  -e HF_HUB_OFFLINE=1 \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -v "$MODELS:/models:ro" \
  -v "$CACHE/vllm:/root/.cache/vllm" \
  -v "$CACHE/flashinfer:/root/.cache/flashinfer" \
  "${OVL_ARGS[@]}" \
  "$IMAGE" \
  /models/Qwen4-35B-A3B-FP8 \
    --served-model-name qwen4-35b-a3b \
    --host "$HOST_IP" \
    --port "$PORT" \
    --trust-remote-code \
    --gpu-memory-utilization "$MEM" \
    --max-model-len "$MAXLEN" \
    --max-num-seqs 8 \
    --kv-cache-dtype fp8 \
    --engram-config '{"disk_offload":true}' \
    --enable-lora \
    --max-lora-rank 32 \
    --max-loras 2 \
    --lora-modules "rdsm-rl=/models/adapters/rdsm" "harness-hub=/models/adapters/harness-hub" \
    "${SPEC_ARGS[@]}" \
    --enable-prefix-caching \
    --disable-flashinfer-autotune \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4

echo "started $NAME (spec=$SPEC_MODE) on http://$HOST_IP:$PORT/v1 (models: qwen4-35b-a3b, rdsm-rl, harness-hub)"
echo "readiness: curl -sf -H \"Authorization: Bearer \$KEY\" http://$HOST_IP:$PORT/v1/models"
echo "restore production afterwards: docker stop $NAME && ~/ailab/vllm/qwen4-35b-a3b.sh"