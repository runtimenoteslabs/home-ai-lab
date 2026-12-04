# Inkling 2 Mini overlays for vLLM's Inkling image

[`../inkling-2-mini.sh`](../inkling-2-mini.sh) mounts these files read-only over vLLM's `inkling-2-mini` image (`vllm/vllm-openai@sha256:c2dc759f…`, vLLM 0.1.dev25855+g7cb5dae22) and refuses to start if any of them changes. The results are in the post [Getting 101 tok/s from Inkling 2 Mini in vLLM on one GB10](https://runtimenotes.com/blog/getting-101-tok-s-from-inkling-2-mini-in-vllm-on-one-gb10/).

Every builder starts from one exact file and refuses any other, so after an image update each one must be rebuilt and checked again.

| Mounted file (under `vllm/`) | Where it comes from | SHA-256 |
|---|---|---|
| `model_executor/models/qwen3_dflash.py` | tonyd2wild's DFlash2 support, [tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark) at `2fe0eb57` | `24d1a16a0604ee65d676735d9d5111d54c966ef8d6874cbbcbb4c2bcf4b52f03` |
| `v1/worker/gpu/spec_decode/dflash2/speculator.py` | the same repo (`dflash2_speculator.py`) | `c305af8f8f7788fc21172d30318f044ac1b7476ca41d6cefe49ac8211083a06a` |
| `v1/worker/gpu/spec_decode/eagle/eagle3_utils.py` | the same repo | `1f3a98c7448cf11776aae69ddca4058125c8c230ba2b0ee2854cf14fe0dc9738` |
| `models/inkling2/nvidia/ops/trtllm_bmm.py` | `make_pr69288.py` from the image's file (`06079d73…`): the open vLLM PR [#69288](https://github.com/vllm-project/vllm/pull/69288) at `31e6bb2164`, power-of-two `max_ctas` | `e0fee03e5e365b86ced3999b8d866fcfa4d83a8f438296caf06f6e007e50d63e` |
| `model_executor/models/qwen3_dflash2.py` | `make_dflash2_q8.py` from tonyd2wild's patched file (`0c69145c…`): INT8 draft-only weight copies | `161c583832ea13d8a0406c622c1b80835309ea6e9235fb020a7be270a733ac29` |
| `model_executor/models/inkling_gemv_q8.py` | sxuff's `gemv_q8.py`, [sxuff/inkling-2-mini-spark](https://github.com/sxuff/inkling-2-mini-spark) at `35a4fd8` | `b3deb328d4106d5f53a958b13f838a77eb637a949fb77817ab5c25e5820fa2ba` |
| `v1/worker/gpu/model_runner.py` | `make_b_policy_runner.py` from the image's file (`8be0e35c…`, giving `b775fde6…`): adaptive verify width, the idea of [knapcio's SGLang recipe](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark) built for vLLM, on with `AILAB_B=1`; then `make_cert_runner.py`: the certified head's begin/end hook around the target's logits | `aacc61a523e71dd9059aa9081e9fa33fa67153b12583dc69d22e7a2e1d3a0b28` |
| `models/inkling2/nvidia/ops/moe_sm120.py` | `make_prefill_gemm.py` from the image's file (`9ce1e2ed…`): prefill expert-GEMM launch configuration | `9de5b0f13e6174ff1449730eda2a8ddfcc01712f9501882faa13c073370e86f4` |
| `models/inkling2/nvidia/ops/ailab_pico12.py` | ours: vLLM wiring for 12-bit coded BF16 GEMVs, on with `AILAB_PICO12=dense,lmhead` | `c929dac241c692a8439711f8378042383a9e0f13fadb6164cd23c898cc6f6fbc` |
| `models/inkling2/nvidia/ops/ailab_cert.py` | ours: vLLM wiring for the certified greedy LM head, on with `AILAB_CERT_HEAD=1` | `83a84f3e352669ea98d6f749c4c07e07a3e041b141ea5562870312eb377a2146` |
| `models/inkling2/nvidia/model.py` | `make_pico12.py` from the image's file (`d5a4b105…`, giving `c464db71…`), then `make_cert_model.py`: installs both | `50835c9c5ff4c842069b41ca88aff614589ebe5a0bb27ac205e9f81f60ee9b15` |
| `/opt/ailab-pico12/` (not under `vllm/`) | `ailab_pico12_ext.so` and `ailab_pico12_range_ext.so`: knapcio's `inkling_pico12` bindings and Andy Shu's pico, compiled by `build_pico12.py` | `so/SHA256SUMS`, written at build time |
| `/opt/ailab-cert/` (not under `vllm/`) | `ailab_cert_ext.so`: knapcio's `inkling_cert` kernel, compiled by `build_cert.py` against the same pico copy | `so/SHA256SUMS`, written at build time |

Build a file from the image's stock version, for example the prefill GEMM:

```bash
IMAGE="vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"
VL=/usr/local/lib/python3.14/dist-packages/vllm
docker run --rm --entrypoint cat "$IMAGE" "$VL/models/inkling2/nvidia/ops/moe_sm120.py" > moe_sm120.stock.py
python3 -I make_prefill_gemm.py moe_sm120.stock.py moe_sm120.py
sha256sum moe_sm120.py
```

`make_pr69288.py` works the same way with `trtllm_bmm.py`. `make_dflash2_q8.py` takes tonyd2wild's patched `qwen3_dflash2.py` as its input.

The pico12 and certified-head files come from one script, which needs no GPU and takes about two minutes:

```bash
./build-pico-cert.sh
```

It fetches the CUDA sources of knapcio's `inkling_pico12` and `inkling_cert` overlays from [knapcio/Inkling-2-Mini-1x-DGX-Spark](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark) at `fecdf82be468` (MIT, with pico by Andy Shu, MIT, vendored in its `third_party/pico`). It checks them against `pico-cert-sources.sha256`, then builds `model.py` and `model_runner.py` from the image's stock files (through `make_b_policy_runner.py`) and compiles the three extensions inside the image. The Python outputs must match the pins above. nvcc builds aren't byte-reproducible: in our rebuild, the debug line tables and one anonymous-namespace hash differed, while every kernel's machine code was identical. So the script records the `.so` hashes in `so/SHA256SUMS`, and the launch script checks the files against that.

### pico12 and the certified greedy head

Both ideas and all of their kernels are other people's work. Our part is the wiring for vLLM's Inkling image.

- **pico12** (pico by Andy Shu, packaged for SGLang's Inkling by knapcio as `inkling_pico12`). Each BF16 matrix is coded in tiles of 8 rows × 32 values: the sign and mantissa bytes are kept, and each exponent is stored as a 4-bit offset from the tile's minimum. On Inkling's weights that is 0.77 of the BF16 bytes. The GEMV decodes the tiles back to the same BF16 bits on the fly. `ailab_pico12.py` uses it for the attention `qkvr` and `wo_ud` projections and the target LM head at 1 to 16 rows; prefill and everything else read the BF16 originals, which stay in memory (+1.71 GB). The weights are bit-identical, but the FP32 summation order differs from vLLM's GEMV, so the last bits of an output can differ and greedy text can change at near-ties.
- **Certified greedy LM head** (knapcio's `inkling_cert`). On a verify step where every request is greedy, only each row's argmax matters. A 6-bit copy of the head (358 MB) bounds every logit, pico's exact GEMV runs only on the vocabulary tiles that can hold the argmax, and every other logit becomes −inf. vLLM's own softcap, vocabulary slice and argmax then return the same token as the full head. In a check mode that ran both, 30,214 live rows gave 0 mismatches. A step is certified only when no request samples or needs logprobs, logits processing or a grammar; every other step runs the full head.

The environment switches the script sets: `AILAB_DFLASH2_Q8=1` (INT8 draft copies), `AILAB_B=1` with `AILAB_B_THETA0=0.3` and `AILAB_B_THETA1=0.1` (verify-width thresholds at temperature 0 and for sampled requests), `AILAB_PICO12=dense,lmhead` and `AILAB_CERT_HEAD=1` (`check` runs the full head and compares every token). With a switch off, the matching file behaves like the stock one.

The launch script reads these files from fixed folders under `~/ailab/vllm/overlay/` (its `OVL`, `PR69288`, `Q8DF`, `BPOL`, `PFG`, `PICO12_DIR` and `CERT_DIR` variables) and checks each hash before `docker run`.

## Measured with knapcio's harness

knapcio's [same-harness comparison](https://github.com/knapcio/inkling-2-mini-spark-bench) runs public Inkling 2 Mini recipes through one set of scripts. I ran its speed steps against this recipe on my GB10 on 4 Dec 2026, and earlier on 28 Nov before pico12 and the certified head. These are single runs on my box, not his: my GPU clock isn't capped (his boxes cap at 2,200 MHz), and Inkling runs at 0.36 beside an idle Qwen3.8-27B.

| Test (his settings) | 4 Dec, tok/s | 28 Nov, tok/s |
|---|---:|---:|
| speedbench full, c1, temperature 0, reasoning effort low: all 73 prompts / prose / code | **72.4** / 66.6 / 79.7 | 66.1 / 60.1 / 74.0 |
| Thinking load, temperature 0.8, effort high: c1 median per request / c8 aggregate / c24 aggregate | 77.6 / 249.1 / 490.3 | 76.5 / 258.8 / 473.4 |
| Decode table, temperature 0, effort none, prose: c1 per stream / c8 aggregate / c24 aggregate | 68.7 / 197.0 / 380.8 | 61.2 / 201.7 / 367.9 |
| Decode table, temperature 0, effort none, code: c1 per stream / c8 aggregate / c24 aggregate | 68.9 / 199.6 / 387.7 | 62.3 / 199.2 / 385.9 |

The certified head only acts when every running request is greedy, so it speeds up speedbench and the decode table but not the thinking load, which samples. The median server step in the 4 Dec speedbench run was 39.9 ms at 2.90 tokens per step.

By his rules this recipe is lossy, because the KV cache is FP8. The target weights are the official checkpoint. Speculative decoding, the INT8 draft copies, adaptive verify width and the certified head don't change the target's tokens. pico12 reads bit-identical weights but sums in a different order, so greedy text can change at near-ties; with it on, my task suite and long-context needle tests held.

The commands, against a running server (`HOST` and the API key are yours):

```bash
# speedbench e95a638 (github.com/knapcio/speedbench), run from its checkout
OPENAI_API_KEY=... python3 -m speedbench run --url http://HOST:8001 --model inkling-2-mini --mode full --metrics --out speedbench.json
# think_load.py and decode_table.py from inkling-2-mini-spark-bench 0ba283c4 send no API key; ../../bench/kauth.py adds the header
VLLM_API_KEY=... python3 -I kauth.py think_load.py --url http://HOST:8001 --model inkling-2-mini --concurrency 24 --requests 48 --max-tokens 4096
VLLM_API_KEY=... python3 -I kauth.py decode_table.py --url http://HOST:8001 --model inkling-2-mini \
  --prompts speedbench/prompts/speedbench-v1.json --types prose,code --conc 1,8,24
```
