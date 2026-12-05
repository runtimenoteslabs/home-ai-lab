#!/usr/bin/env bash
# Build the overlay files that ../qwen4-35b-a3b.sh mounts over vLLM's qwen4 image. No GPU needed (~2 min on 4 CPUs).
# Inputs:
#   - this folder's builders, our pico12 module and the GEMM plans;
#   - vLLM's qwen4 image: its stock files, and its CUDA compiler for the pico12 extensions;
#   - the CUDA sources of knapcio's inkling_pico12 overlay (MIT) at fecdf82be468, which include pico by Andy Shu (MIT),
#     fetched here and checked against ../overlay/pico-cert-sources.sha256 (the same sources as the Inkling build);
#   - ../overlay/build_pico12.py, our build script for those extensions.
# Outputs, in the folders the launch script reads:
#   ~/ailab/vllm/overlay/ailab-q4-llgemm/   low_latency_gemm.pico.py, plans-qf3.json
#   ~/ailab/vllm/overlay/ailab-q4-pico12/   ailab_q4_pico12.py, so/*.so, so/SHA256SUMS
#   ~/ailab/vllm/overlay/ailab-q4-dflash/   model.py, config.py, dflash_config.py, dflash_utils.py, model_runner.py
# Every Python output must match the SHA-256 pinned in ../qwen4-35b-a3b.sh, and the script stops if one doesn't. nvcc builds
# aren't byte-reproducible, so the .so hashes are written to so/SHA256SUMS at build time and the launch script checks those.
# OVERLAY_DIR=/some/dir builds somewhere else, for example to compare with an existing build.
set -euo pipefail
IMAGE="vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
VL=/usr/local/lib/python3.14/dist-packages/vllm
KNAPCIO=fecdf82be468b331d82d4e6b601ce1d7379d6fe7   # knapcio/Inkling-2-Mini-1x-DGX-Spark v2.9.9
HERE=$(cd "$(dirname "$0")" && pwd)
O="${OVERLAY_DIR:-$HOME/ailab/vllm/overlay}"; L="$O/ailab-q4-llgemm"; P="$O/ailab-q4-pico12"; D="$O/ailab-q4-dflash"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$L" "$P/so" "$D"

echo "1. stock files from the image"
for f in models/qwen4_exp/nvidia/low_latency_gemm.py models/qwen4_exp/nvidia/model.py model_executor/models/config.py \
         v1/worker/gpu/spec_decode/dflash/config.py v1/worker/gpu/spec_decode/dflash/utils.py v1/worker/gpu/model_runner.py; do
  docker run --rm --entrypoint cat "$IMAGE" "$VL/$f" > "$T/$(echo "$f" | tr / _)"
done

echo "2. overlay files (each builder refuses any input but the image's stock file)"
python3 -I "$HERE/make_q4_llgemm_pico.py" "$T/models_qwen4_exp_nvidia_low_latency_gemm.py" "$L/low_latency_gemm.pico.py"
python3 -I "$HERE/make_q4_dflash.py" "$T/models_qwen4_exp_nvidia_model.py" "$D/model.py"
python3 -I "$HERE/make_q4_allowlist.py" "$T/model_executor_models_config.py" "$D/config.py"
python3 -I "$HERE/make_q4_dflash_head.py" "$T/v1_worker_gpu_spec_decode_dflash_config.py" "$D/dflash_config.py" \
  "$T/v1_worker_gpu_spec_decode_dflash_utils.py" "$D/dflash_utils.py"
python3 -I "$HERE/make_q4_b_policy_runner.py" "$T/v1_worker_gpu_model_runner.py" "$D/model_runner.py"
cp "$HERE/ailab_q4_pico12.py" "$P/"
cp "$HERE/plans-qf3.json" "$L/"

echo "3. knapcio's CUDA sources at ${KNAPCIO:0:12}"
git init -q "$T/k"
git -C "$T/k" fetch -q --depth 1 https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark.git "$KNAPCIO"
git -C "$T/k" checkout -q FETCH_HEAD
rm -rf "$P/src"; mkdir -p "$P/src"
cp -r "$T/k/overlay/inkling_pico12/csrc" "$T/k/overlay/inkling_pico12/third_party" "$P/src/"
(cd "$O" && grep "  ailab-pico12/src/" "$HERE/../overlay/pico-cert-sources.sha256" \
  | sed 's#  ailab-pico12/src/#  ailab-q4-pico12/src/#' | sha256sum --quiet -c)
cp "$HERE/../overlay/build_pico12.py" "$P/"

echo "4. the pico12 extensions, compiled inside the qwen4 image"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp --cpus 4 -v "$P:/w" --entrypoint "" "$IMAGE" \
  python3 /w/build_pico12.py /w/src /w/build /w/so
(cd "$P/so" && sha256sum ./ailab_pico12_ext.so ./ailab_pico12_range_ext.so > SHA256SUMS)

echo "5. the Python outputs against the launch script's pins"
check() { [[ "$(sha256sum "$1" | cut -d' ' -f1)" == "$2" ]] || { echo "$1 is not the pinned $2" >&2; exit 1; }; }
check "$L/low_latency_gemm.pico.py" 3ef62449eca90449c4c9e00e444d89f372516bc65d1df9bb7ae9f5afa37e51d7
check "$L/plans-qf3.json" 7bead81bf6e2a3bdad7e46270cee6ac563b5d340a51332366c33a7122b9494aa
check "$P/ailab_q4_pico12.py" e22680f986b6913c9b1db2ed07605ae18425ce68baeca090ca57ce8a03820888
check "$D/model.py" 8b1e63c54a40b79726a3ab497cd2139b708ce4cd83a99a60ba61dbb6f7f5c78e
check "$D/config.py" 4027183a20c4dc79e950e68c76b21294180eb54378a577574c9e69a791c72466
check "$D/dflash_config.py" cb51bc4764e51bc42dc5f4e92c4ef78dc6708d82af2f3f325ca90c616cefc620
check "$D/dflash_utils.py" 4a48ce4ba70d9d6ff2d16da2f3c699b55eb4c1837f2a320bff34cf827559ccbf
check "$D/model_runner.py" 3893f9e73cc7f6601f8ae052d8cb69c63a0e131998baa99648de69477219162d
echo "built: $L, $P and $D"
cat "$P/so/SHA256SUMS"
