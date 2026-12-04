#!/usr/bin/env bash
# Inkling 2 Mini (thinkingmachines/Inkling-2-Mini, revision ed40e7da625f, NVFP4 + MXFP8 checkpoint) on vLLM's
# Inkling image, pinned by digest (NVIDIA's 26.10 image can't load its looped layers), with the
# incoai/Inkling-2-Mini-DFlash2 draft model. The second model beside Qwen3.8-27B on port 8001 (see install-inkling.sh).
#   - 0.36 with an FP8 KV cache holds 1.42 to 1.56 full 131k requests beside Qwen3.8-27B at 0.34 (the pool varies a
#     little with each start), and serves up to 24 requests at once (--max-num-seqs 24).
#   - Eleven files and two folders of compiled extensions are mounted read-only over the image and checked by SHA-256
#     before start: tonyd2wild's DFlash2 patches, vLLM PR #69288, INT8 draft-only weight copies (with sxuff's
#     gemv_q8), adaptive verify width, a faster prefill expert-GEMM launch configuration, 12-bit coded BF16 GEMVs
#     (Andy Shu's pico, as packaged by knapcio) and knapcio's certified greedy LM head.
#     vllm/overlay/README.md has their sources and how to build them.
#   - Draft sampling is probabilistic. vLLM's default (greedy) treats each drafted token as certain, so sampled
#     requests accept fewer drafts. Both are exact.
#   - Reasoning effort defaults to medium here. The model's own default is high, which scored no higher
#     on the task suite (bench/ailab-evals.py) and took about half as long again.
#     Clients override it per request with chat_template_kwargs.reasoning_effort.
#   - Compile caches persist in ~/ailab/cache/inkling-q8, so restarts skip most compilation. After an image change,
#     clear them and rebuild the overlay files (each builder refuses a different stock file):
#     docker run --rm -v "$HOME/ailab/cache/inkling-q8:/c" --entrypoint sh "$IMAGE" -c 'rm -rf /c/*'
# Normally started by systemd (ailab-vllm-inkling.service, SUPERVISED=1), which waits for Qwen3.8-27B
# to finish loading first. Labelled ailab.gpu=true so ailab-memwatch stops it before memory runs out.
# Sampling: the model's own default (temperature 1.0).
set -euo pipefail

NAME="vllm-inkling"
HOST_IP="TAILSCALE_IP"   # ailab's Tailscale address
PORT=8001
MODELS="$HOME/models"
ENV_FILE="$HOME/ailab/vllm/env"   # same API key as port 8000
CACHE="$HOME/ailab/cache/inkling-q8"  # persistent compile caches
IMAGE="vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"
MEM=0.36
MAXLEN=131072
EFFORT="${EFFORT:-medium}"
DRAFT="$MODELS/Inkling-2-Mini-DFlash2"   # incoai/Inkling-2-Mini-DFlash2 at revision 4f9088ea66c2
DRAFT_BYTES=989975616                    # size of its model.safetensors (SHA-256 217980ab00d1...)
OVL="$HOME/ailab/vllm/overlay/tonyd2wild-dflash2-2fe0eb57"   # tonyd2wild's patched vLLM files (commit 2fe0eb57), pinned below
VL=/usr/local/lib/python3.14/dist-packages/vllm
OVERLAY=(
  "qwen3_dflash.py:model_executor/models/qwen3_dflash.py:24d1a16a0604ee65d676735d9d5111d54c966ef8d6874cbbcbb4c2bcf4b52f03"
  # qwen3_dflash2.py comes from the INT8 overlay below, built from tonyd2wild's file (0c69145c...)
  "dflash2_speculator.py:v1/worker/gpu/spec_decode/dflash2/speculator.py:c305af8f8f7788fc21172d30318f044ac1b7476ca41d6cefe49ac8211083a06a"
  "eagle3_utils.py:v1/worker/gpu/spec_decode/eagle/eagle3_utils.py:1f3a98c7448cf11776aae69ddca4058125c8c230ba2b0ee2854cf14fe0dc9738"
)

[[ -r "$ENV_FILE" ]] || { echo "missing $ENV_FILE" >&2; exit 1; }
[[ -f "$MODELS/Inkling-2-Mini/model-00001-of-00001.safetensors" ]] || { echo "missing $MODELS/Inkling-2-Mini" >&2; exit 1; }
[[ "$(stat -c %s "$DRAFT/model.safetensors" 2>/dev/null)" == "$DRAFT_BYTES" ]] || { echo "DFlash2 drafter missing or wrong size in $DRAFT" >&2; exit 1; }
OVL_ARGS=()
for entry in "${OVERLAY[@]}"; do
  f="${entry%%:*}"; rest="${entry#*:}"; dst="${rest%%:*}"; want="${rest##*:}"
  got=$(sha256sum "$OVL/$f" | cut -d" " -f1)
  [[ "$got" == "$want" ]] || { echo "overlay $f changed: $got != $want" >&2; exit 1; }
  OVL_ARGS+=(--mount "type=bind,src=$OVL/$f,dst=$VL/$dst,readonly")
done
# vLLM PR #69288: power-of-two max_ctas in expert_plan(), pinned
PR69288="$HOME/ailab/vllm/overlay/vllm-pr69288-31e6bb2/ops/trtllm_bmm.py"
PR69288_SHA="e0fee03e5e365b86ced3999b8d866fcfa4d83a8f438296caf06f6e007e50d63e"
[[ "$(sha256sum "$PR69288" | cut -d" " -f1)" == "$PR69288_SHA" ]] || { echo "PR69288 overlay changed" >&2; exit 1; }
OVL_ARGS+=(--mount "type=bind,src=$PR69288,dst=$VL/models/inkling2/nvidia/ops/trtllm_bmm.py,readonly")
# INT8 draft-only weight copies: our qwen3_dflash2.py plus sxuff's gemv_q8, pinned
Q8DF="$HOME/ailab/vllm/overlay/ailab-dflash2-q8"
[[ "$(sha256sum "$Q8DF/qwen3_dflash2.py" | cut -d" " -f1)" == "161c583832ea13d8a0406c622c1b80835309ea6e9235fb020a7be270a733ac29" ]] || { echo "ailab qwen3_dflash2.py changed" >&2; exit 1; }
[[ "$(sha256sum "$Q8DF/inkling_gemv_q8.py" | cut -d" " -f1)" == "b3deb328d4106d5f53a958b13f838a77eb637a949fb77817ab5c25e5820fa2ba" ]] || { echo "inkling_gemv_q8.py changed" >&2; exit 1; }
OVL_ARGS+=(--mount "type=bind,src=$Q8DF/qwen3_dflash2.py,dst=$VL/model_executor/models/qwen3_dflash2.py,readonly"
          --mount "type=bind,src=$Q8DF/inkling_gemv_q8.py,dst=$VL/model_executor/models/inkling_gemv_q8.py,readonly"
          -e AILAB_DFLASH2_Q8=1)

# Adaptive verify width: our model_runner.py plus the certified head's hook (overlay/build-pico-cert.sh), pinned
BPOL="$HOME/ailab/vllm/overlay/ailab-cert/model_runner.py"
[[ "$(sha256sum "$BPOL" | cut -d" " -f1)" == "aacc61a523e71dd9059aa9081e9fa33fa67153b12583dc69d22e7a2e1d3a0b28" ]] || { echo "adaptive verify width + cert model_runner.py changed" >&2; exit 1; }
OVL_ARGS+=(--mount "type=bind,src=$BPOL,dst=$VL/v1/worker/gpu/model_runner.py,readonly"
          -e AILAB_B=1 -e AILAB_B_THETA0=0.3 -e AILAB_B_THETA1=0.1)

# Prefill expert-GEMM launch configuration: our moe_sm120.py, pinned
PFG="$HOME/ailab/vllm/overlay/ailab-prefill-gemm/moe_sm120.py"
[[ "$(sha256sum "$PFG" | cut -d" " -f1)" == "9de5b0f13e6174ff1449730eda2a8ddfcc01712f9501882faa13c073370e86f4" ]] || { echo "ailab prefill GEMM overlay changed" >&2; exit 1; }
OVL_ARGS+=(--mount "type=bind,src=$PFG,dst=$VL/models/inkling2/nvidia/ops/moe_sm120.py,readonly")

# pico12: Inkling's qkvr / wo_ud / LM-head GEMVs at 1-16 rows on exactly coded 12-bit BF16 weights (pico by Andy Shu,
# MIT, as packaged by knapcio, MIT). Same weight bits, ~0.77 of the bytes, a different FP32 summation order.
# Certified greedy LM head (knapcio's inkling_cert, MIT): on verify steps where every request is greedy, a 6-bit
# screening copy of the head bounds every logit and pico's exact GEMV runs only where the argmax can be; same token as
# the full head. Sampled requests are untouched. Both built by overlay/build-pico-cert.sh; the cert model.py installs
# both. The Python files are pinned here; the .so files are checked against the SHA256SUMS written at build time,
# because nvcc builds aren't byte-reproducible.
PICO12_DIR="$HOME/ailab/vllm/overlay/ailab-pico12"
CERT_DIR="$HOME/ailab/vllm/overlay/ailab-cert"
PINS=("$PICO12_DIR:ailab_pico12.py:models/inkling2/nvidia/ops/ailab_pico12.py:c929dac241c692a8439711f8378042383a9e0f13fadb6164cd23c898cc6f6fbc"
      "$CERT_DIR:ailab_cert.py:models/inkling2/nvidia/ops/ailab_cert.py:83a84f3e352669ea98d6f749c4c07e07a3e041b141ea5562870312eb377a2146"
      "$CERT_DIR:model.py:models/inkling2/nvidia/model.py:50835c9c5ff4c842069b41ca88aff614589ebe5a0bb27ac205e9f81f60ee9b15")
for entry in "${PINS[@]}"; do
  IFS=: read -r d f dst want <<<"$entry"
  got=$(sha256sum "$d/$f" | cut -d" " -f1)
  [[ "$got" == "$want" ]] || { echo "overlay $d/$f changed: $got != $want" >&2; exit 1; }
  OVL_ARGS+=(--mount "type=bind,src=$d/$f,dst=$VL/$dst,readonly")
done
for d in "$PICO12_DIR/so" "$CERT_DIR/so"; do
  (cd "$d" && sha256sum --quiet -c SHA256SUMS) || { echo "$d changed since build-pico-cert.sh" >&2; exit 1; }
done
OVL_ARGS+=(--mount "type=bind,src=$PICO12_DIR/so,dst=/opt/ailab-pico12,readonly"
          -e AILAB_PICO12=dense,lmhead -e AILAB_PICO12_SO_DIR=/opt/ailab-pico12 -e AILAB_PICO12_PDL=0
          --mount "type=bind,src=$CERT_DIR/so,dst=/opt/ailab-cert,readonly"
          -e AILAB_CERT_HEAD=1 -e AILAB_CERT_SO_DIR=/opt/ailab-cert -e AILAB_CERT_LOG_EVERY=20000 -e AILAB_CERT_DEAD=anchor)

# keep the previous run's log before removing its container (crash post-mortems)
if docker inspect "$NAME" >/dev/null 2>&1; then
  mkdir -p "$HOME/ailab/logs/vllm"
  docker logs --tail 3000 "$NAME" > "$HOME/ailab/logs/vllm/$NAME-$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
  ls -1t "$HOME/ailab/logs/vllm/$NAME-"*.log 2>/dev/null | tail -n +21 | xargs -r rm -f   # keep the last 20
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p "$CACHE"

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
  -v "$CACHE:/cache" \
  -e XDG_CACHE_HOME=/cache -e TRITON_CACHE_DIR=/cache/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor -e CUDA_CACHE_PATH=/cache/cuda \
  -e FLASHINFER_WORKSPACE_BASE=/cache -e VLLM_CACHE_ROOT=/cache/vllm \
  "${OVL_ARGS[@]}" \
  "$IMAGE" \
  vllm serve /models/Inkling-2-Mini \
    --served-model-name inkling-2-mini \
    --host "$HOST_IP" \
    --port "$PORT" \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization "$MEM" \
    --max-model-len "$MAXLEN" \
    --max-num-seqs 24 \
    --max-num-batched-tokens 4096 \
    --kv-cache-dtype fp8 \
    --safetensors-load-strategy eager \
    --default-chat-template-kwargs "{\"reasoning_effort\":\"$EFFORT\"}" \
    --reasoning-parser inkling \
    --tool-call-parser inkling \
    --enable-auto-tool-choice \
    --speculative-config '{"method":"dflash","model":"/models/Inkling-2-Mini-DFlash2","num_speculative_tokens":7,"kv_cache_dtype":"auto","draft_sample_method":"probabilistic"}'

echo "started $NAME on http://$HOST_IP:$PORT/v1  (logs: docker logs -f $NAME)"

if [[ "${SUPERVISED:-0}" == "1" ]]; then
  rc=$(docker wait "$NAME")
  echo "$NAME exited with code $rc"
  exit "$rc"
fi
echo "not supervised: stop with 'docker stop $NAME'. Normally use: sudo systemctl start|stop ailab-vllm-inkling"
