#!/usr/bin/env bash
# Qwen4-35B-A3B (Qwen/Qwen4-35B-A3B-FP8, revision 4d35041f, the official FP8 checkpoint) on vLLM's qwen4 image, pinned by
# digest. Port 8001 beside Qwen3.8-27B on 8000 (Inkling's slot; 6 Dec 2026).
#   - Weights: the official FP8 checkpoint, unchanged. EvalScope GPQA Diamond 174/198 plain, 172/198 with this script's
#     kernels (GE7); every 4-bit option we tried scored 167-169.
#   - PROFILE=mtp (default): the model's own MTP head, 1 token, its LM head as an NVFP4 copy for drafting only.
#     Tech2Wild's harness 52.5-53.0 tok/s single stream, 110.5-113.7 at 4 streams (QW6, EG1).
#   - PROFILE=dflash: RadixArk's DFlash2 drafter (cb9d9b21), 4 tokens, NVFP4 draft head, adaptive verify width (ours,
#     theta 0.3 at T=0, 0.2 sampled). Faster on code and structured output (knapcio decode_table code 71.4, structured
#     76.5 vs 59.4 / 59.3), slower on prose and Tech2Wild's essay (46.6 / 88.5). vLLM's qwen4 image refuses DFlash for
#     Qwen 4 and never captures the hidden states the drafter reads; five overlay files add that (ailab-q4-dflash).
#   - Both profiles: GB10 skinny-GEMM plans for Qwen 4's BF16 linears (QF3) and pico12, 12-bit exactly coded BF16 GEMVs at
#     1..16 rows (pico by Andy Shu, MIT, with knapcio's inkling_pico12 bindings, MIT; our Qwen 4 wiring). Same weight
#     bits, ~0.79 of the BF16 bytes, a different summation order (greedy text can change; GPQA 172 vs 174).
#   - FP8 KV cache; the PLE n-gram table stays in the checkpoint files (--engram-config disk_offload, read per step on
#     the host; warming it made no difference, EG1). At 0.50 the KV pool holds ~1.1M tokens (4.2 full 262K contexts).
#   - Overlay files are mounted read-only and checked by SHA-256 before start; the pico .so files against the
#     SHA256SUMS written when they were built (nvcc builds aren't byte-reproducible). Build them with
#     qwen4-overlay/build-qwen4-overlay.sh; qwen4-overlay/README.md has their sources and how they were measured.
# Labelled ailab.gpu=true so ailab-memwatch stops it before memory runs out. Sampling: the model's own defaults.
set -euo pipefail

PROFILE="${PROFILE:-mtp}"
NAME="vllm-qwen4"
HOST_IP="TAILSCALE_IP"   # ailab's Tailscale address
PORT=8001
MODELS="$HOME/models"
ENV_FILE="$HOME/ailab/vllm/env"   # same API key as port 8000
CACHE="$HOME/ailab/cache/qwen4"   # persistent compile caches
IMAGE="vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
MEM=0.50
MAXLEN=262144
VL=/usr/local/lib/python3.14/dist-packages/vllm
O="$HOME/ailab/vllm/overlay"
PICO_SO="$O/ailab-q4-pico12/so"

[[ -r "$ENV_FILE" ]] || { echo "missing $ENV_FILE" >&2; exit 1; }
[[ -f "$MODELS/Qwen4-35B-A3B-FP8/model.safetensors.index.json" ]] || { echo "missing $MODELS/Qwen4-35B-A3B-FP8" >&2; exit 1; }

# src:dst:sha256 (dst relative to the image's vllm package)
PINS=(
  "ailab-q4-llgemm/low_latency_gemm.pico.py:models/qwen4_exp/nvidia/low_latency_gemm.py:3ef62449eca90449c4c9e00e444d89f372516bc65d1df9bb7ae9f5afa37e51d7"
  "ailab-q4-pico12/ailab_q4_pico12.py:models/qwen4_exp/nvidia/ailab_q4_pico12.py:e22680f986b6913c9b1db2ed07605ae18425ce68baeca090ca57ce8a03820888"
)
PLANS="$O/ailab-q4-llgemm/plans-qf3.json"
PLANS_SHA="7bead81bf6e2a3bdad7e46270cee6ac563b5d340a51332366c33a7122b9494aa"
if [[ "$PROFILE" == dflash ]]; then
  PINS+=(
    "ailab-q4-dflash/model.py:models/qwen4_exp/nvidia/model.py:8b1e63c54a40b79726a3ab497cd2139b708ce4cd83a99a60ba61dbb6f7f5c78e"
    "ailab-q4-dflash/config.py:model_executor/models/config.py:4027183a20c4dc79e950e68c76b21294180eb54378a577574c9e69a791c72466"
    "ailab-q4-dflash/dflash_config.py:v1/worker/gpu/spec_decode/dflash/config.py:cb51bc4764e51bc42dc5f4e92c4ef78dc6708d82af2f3f325ca90c616cefc620"
    "ailab-q4-dflash/dflash_utils.py:v1/worker/gpu/spec_decode/dflash/utils.py:4a48ce4ba70d9d6ff2d16da2f3c699b55eb4c1837f2a320bff34cf827559ccbf"
    "ailab-q4-dflash/model_runner.py:v1/worker/gpu/model_runner.py:3893f9e73cc7f6601f8ae052d8cb69c63a0e131998baa99648de69477219162d"
  )
  DRAFT="$MODELS/Qwen4-35B-A3B-Dflash2"   # RadixArk/Qwen4-35B-A3B-Dflash2 at revision cb9d9b21
  [[ "$(stat -c %s "$DRAFT/model.safetensors" 2>/dev/null)" == 790326352 ]] || { echo "DFlash2 drafter missing or wrong size in $DRAFT" >&2; exit 1; }
  SPEC='{"method":"dflash","model":"/models/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":4,"kv_cache_dtype":"auto","draft_sample_method":"probabilistic","draft_lm_head_quantization":"nvfp4"}'
  EXTRA_ENV=(-e AILAB_B=1 -e AILAB_B_K=4 -e AILAB_B_THETA0=0.3 -e AILAB_B_THETA1=0.2 -e VLLM_MOE_SKIP_PADDING=1)
elif [[ "$PROFILE" == mtp ]]; then
  SPEC='{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"}'
  EXTRA_ENV=()
else
  echo "PROFILE must be mtp or dflash" >&2; exit 1
fi

OVL_ARGS=()
for entry in "${PINS[@]}"; do
  IFS=: read -r f dst want <<<"$entry"
  got=$(sha256sum "$O/$f" | cut -d" " -f1)
  [[ "$got" == "$want" ]] || { echo "overlay $f changed: $got != $want" >&2; exit 1; }
  OVL_ARGS+=(--mount "type=bind,src=$O/$f,dst=$VL/$dst,readonly")
done
[[ "$(sha256sum "$PLANS" | cut -d" " -f1)" == "$PLANS_SHA" ]] || { echo "GEMM plans changed" >&2; exit 1; }
(cd "$PICO_SO" && sha256sum --quiet -c SHA256SUMS) || { echo "$PICO_SO changed since it was built" >&2; exit 1; }
OVL_ARGS+=(--mount "type=bind,src=$PLANS,dst=/opt/ailab-q4/plans.json,readonly" -e AILAB_Q4_GEMM_PLANS=/opt/ailab-q4/plans.json
           --mount "type=bind,src=$PICO_SO,dst=/opt/ailab-q4-pico12,readonly" -e AILAB_Q4_PICO12=all)

# keep the previous run's log before removing its container (crash post-mortems)
if docker inspect "$NAME" >/dev/null 2>&1; then
  mkdir -p "$HOME/ailab/logs/vllm"
  docker logs --tail 3000 "$NAME" > "$HOME/ailab/logs/vllm/$NAME-$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
  ls -1t "$HOME/ailab/logs/vllm/$NAME-"*.log 2>/dev/null | tail -n +21 | xargs -r rm -f   # keep the last 20
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true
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
  "${EXTRA_ENV[@]}" \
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
    --speculative-config "$SPEC" \
    --enable-prefix-caching \
    --disable-flashinfer-autotune \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4

echo "started $NAME ($PROFILE) on http://$HOST_IP:$PORT/v1  (logs: docker logs -f $NAME)"

if [[ "${SUPERVISED:-0}" == "1" ]]; then
  rc=$(docker wait "$NAME")
  echo "$NAME exited with code $rc"
  exit "$rc"
fi
echo "not supervised: stop with 'docker stop $NAME'"
