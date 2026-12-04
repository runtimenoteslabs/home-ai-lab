#!/usr/bin/env bash
# Build the pico12 and certified-greedy-head overlays that ../inkling-2-mini.sh mounts. No GPU needed (~2 min on 4 CPUs).
# Inputs:
#   - this folder's files (ailab_pico12.py, ailab_cert.py and the builders);
#   - vLLM's Inkling image: its stock model.py and model_runner.py, and its CUDA compiler for the extensions;
#   - the CUDA sources of knapcio's inkling_pico12 and inkling_cert overlays (MIT) at fecdf82be468, which include
#     pico by Andy Shu (MIT). They're fetched here and checked against pico-cert-sources.sha256.
# Outputs, in the folders the launch script reads:
#   ~/ailab/vllm/overlay/ailab-pico12/  ailab_pico12.py, model.py (input to the cert model.py), so/*.so, so/SHA256SUMS
#   ~/ailab/vllm/overlay/ailab-cert/    ailab_cert.py, model.py, model_runner.py, so/ailab_cert_ext.so, so/SHA256SUMS
# The Python outputs must match the SHA-256s pinned in ../inkling-2-mini.sh, and the script stops if they don't.
# nvcc builds aren't byte-reproducible: the debug line tables and an anonymous-namespace hash differ between builds,
# while every kernel's machine code was identical in our rebuild. So the .so hashes are recorded at build time in
# so/SHA256SUMS, and the launch script checks the .so files against that.
# OVERLAY_DIR=/some/dir builds somewhere else, for example to compare with an existing build.
set -euo pipefail
IMAGE="vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"
VL=/usr/local/lib/python3.14/dist-packages/vllm
KNAPCIO=fecdf82be468b331d82d4e6b601ce1d7379d6fe7   # knapcio/Inkling-2-Mini-1x-DGX-Spark v2.9.9
HERE=$(cd "$(dirname "$0")" && pwd)
O="${OVERLAY_DIR:-$HOME/ailab/vllm/overlay}"; P="$O/ailab-pico12"; C="$O/ailab-cert"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$P/src" "$P/so" "$C/src" "$C/so"

echo "1. knapcio's CUDA sources at ${KNAPCIO:0:12}"
git init -q "$T/k"
git -C "$T/k" fetch -q --depth 1 https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark.git "$KNAPCIO"
git -C "$T/k" checkout -q FETCH_HEAD
rm -rf "$P/src/csrc" "$P/src/third_party"
cp -r "$T/k/overlay/inkling_pico12/csrc" "$T/k/overlay/inkling_pico12/third_party" "$P/src/"
cp "$T/k/overlay/inkling_cert/csrc/cert_ext.cu" "$T/k/overlay/inkling_cert/csrc/screen6.cuh" \
   "$T/k/overlay/inkling_cert/csrc/certwide_screen.cuh" "$C/src/"
(cd "$O" && sha256sum --quiet -c "$HERE/pico-cert-sources.sha256")

echo "2. our files"
cp "$HERE/ailab_pico12.py" "$HERE/make_pico12.py" "$HERE/build_pico12.py" "$P/"
cp "$HERE/ailab_cert.py" "$HERE/make_cert_model.py" "$HERE/make_cert_runner.py" "$HERE/build_cert.py" "$C/"

echo "3. model.py and model_runner.py from the image's stock files"
docker run --rm --entrypoint cat "$IMAGE" "$VL/models/inkling2/nvidia/model.py" > "$T/model.stock.py"
docker run --rm --entrypoint cat "$IMAGE" "$VL/v1/worker/gpu/model_runner.py" > "$T/model_runner.stock.py"
python3 -I "$HERE/make_pico12.py" "$T/model.stock.py" "$P/model.py"
python3 -I "$HERE/make_cert_model.py" "$P/model.py" "$C/model.py"
python3 -I "$HERE/make_b_policy_runner.py" "$T/model_runner.stock.py" "$T/model_runner.bpol.py"
python3 -I "$HERE/make_cert_runner.py" "$T/model_runner.bpol.py" "$C/model_runner.py"

echo "4. the extensions, compiled inside the image (same container paths as our build)"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp --cpus 4 -v "$P:/w" --entrypoint "" "$IMAGE" \
  python3 /w/build_pico12.py /w/src /w/build /w/so
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp --cpus 4 -v "$C:/w" -v "$P/src/third_party/pico:/pico:ro" \
  --entrypoint "" "$IMAGE" python3 /w/build_cert.py /w/src /pico /w/build /w/so
(cd "$P/so" && sha256sum ailab_pico12_ext.so ailab_pico12_range_ext.so > SHA256SUMS)
(cd "$C/so" && sha256sum ailab_cert_ext.so > SHA256SUMS)

echo "5. the Python outputs against the launch script's pins"
check() { [[ "$(sha256sum "$1" | cut -d' ' -f1)" == "$2" ]] || { echo "$1 is not the pinned $2" >&2; exit 1; }; }
check "$P/ailab_pico12.py" c929dac241c692a8439711f8378042383a9e0f13fadb6164cd23c898cc6f6fbc
check "$P/model.py" c464db71759a1aa9f1180ec7aa8d21cf64b57cfc6fb78c5fa9adffe2f1a44832
check "$C/ailab_cert.py" 83a84f3e352669ea98d6f749c4c07e07a3e041b141ea5562870312eb377a2146
check "$C/model.py" 50835c9c5ff4c842069b41ca88aff614589ebe5a0bb27ac205e9f81f60ee9b15
check "$C/model_runner.py" aacc61a523e71dd9059aa9081e9fa33fa67153b12583dc69d22e7a2e1d3a0b28
echo "built: $P and $C"
cat "$P/so/SHA256SUMS" "$C/so/SHA256SUMS"
