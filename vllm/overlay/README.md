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
| `v1/worker/gpu/model_runner.py` | `make_b_policy_runner.py` from the image's file (`8be0e35c…`): adaptive verify width, the idea of [knapcio's SGLang recipe](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark) built for vLLM, on with `AILAB_B=1` | `b775fde6735f1ceb058b26b42495d3effd2929362d204965a4b07d1ef9b70f62` |
| `models/inkling2/nvidia/ops/moe_sm120.py` | `make_prefill_gemm.py` from the image's file (`9ce1e2ed…`): prefill expert-GEMM launch configuration | `9de5b0f13e6174ff1449730eda2a8ddfcc01712f9501882faa13c073370e86f4` |

Build a file from the image's stock version, for example the prefill GEMM:

```bash
IMAGE="vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"
VL=/usr/local/lib/python3.14/dist-packages/vllm
docker run --rm --entrypoint cat "$IMAGE" "$VL/models/inkling2/nvidia/ops/moe_sm120.py" > moe_sm120.stock.py
python3 -I make_prefill_gemm.py moe_sm120.stock.py moe_sm120.py
sha256sum moe_sm120.py
```

`make_pr69288.py` and `make_b_policy_runner.py` work the same way with `trtllm_bmm.py` and `model_runner.py`. `make_dflash2_q8.py` takes tonyd2wild's patched `qwen3_dflash2.py` as its input.

The environment switches the script sets: `AILAB_DFLASH2_Q8=1` (INT8 draft copies), `AILAB_B=1` with `AILAB_B_THETA0=0.3` and `AILAB_B_THETA1=0.1` (verify-width thresholds at temperature 0 and for sampled requests). With a switch off, the matching file behaves like the stock one.

The launch script reads these files from fixed folders under `~/ailab/vllm/overlay/` (its `OVL`, `PR69288`, `Q8DF`, `BPOL` and `PFG` variables) and checks each hash before `docker run`.

## Measured with knapcio's harness

knapcio's [same-harness comparison](https://github.com/knapcio/inkling-2-mini-spark-bench) runs public Inkling 2 Mini recipes through one set of scripts. I ran its speed steps against this recipe on my GB10 on 28 Nov 2026. These are single runs on my box, not his: my GPU clock isn't capped (his boxes cap at 2,200 MHz), and Inkling runs at 0.36 beside an idle Qwen3.8-27B.

| Test (his settings) | tok/s |
|---|---:|
| speedbench full, c1, reasoning effort low: all 73 prompts / prose / code | 66.1 / 60.1 / 74.0 |
| Thinking load, effort high: c1 median per request / c8 aggregate / c24 aggregate | 76.5 / 258.8 / 473.4 |
| Decode table, effort none, prose: c1 per stream / c8 aggregate / c24 aggregate | 61.2 / 201.7 / 367.9 |
| Decode table, effort none, code: c1 per stream / c8 aggregate / c24 aggregate | 62.3 / 199.2 / 385.9 |

By his rules this recipe is lossy, because the KV cache is FP8. The target weights are the official checkpoint, and speculative decoding and the overlays are exact: in my tests none of them changed greedy outputs.

The commands, against a running server (`HOST` and the API key are yours):

```bash
# speedbench e95a638 (github.com/knapcio/speedbench), run from its checkout
OPENAI_API_KEY=... python3 -m speedbench run --url http://HOST:8001 --model inkling-2-mini --mode full --metrics --out speedbench.json
# think_load.py and decode_table.py from inkling-2-mini-spark-bench 0ba283c4 send no API key; ../../bench/kauth.py adds the header
VLLM_API_KEY=... python3 -I kauth.py think_load.py --url http://HOST:8001 --model inkling-2-mini --concurrency 24 --requests 48 --max-tokens 4096
VLLM_API_KEY=... python3 -I kauth.py decode_table.py --url http://HOST:8001 --model inkling-2-mini \
  --prompts speedbench/prompts/speedbench-v1.json --types prose,code --conc 1,8,24
```
