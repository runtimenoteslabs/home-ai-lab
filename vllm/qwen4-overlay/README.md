# Qwen4-35B-A3B overlays for vLLM's qwen4 image

[`../qwen4-35b-a3b.sh`](../qwen4-35b-a3b.sh) serves the official FP8 checkpoint, [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) at revision `4d35041f`, on one GB10 with vLLM's `qwen4` image, pinned by digest. The weights are not requantized. The overlay files in this folder add GB10 GEMM plans, 12-bit exactly coded BF16 GEMVs (pico12) and, in the `dflash` profile, the hidden-state capture that RadixArk's DFlash2 drafter needs. On Tech2Wild's harness the default `mtp` profile decodes 52.5 to 53.0 tok/s single stream and 110.7 to 112.4 tok/s across four streams, against 44.5 to 45.5 and 102.9 to 106.4 for the same image without the overlays. EvalScope GPQA Diamond: 172 of 198 with the overlays, 174 without.

## Results

One DGX Spark-class GB10 (MSI EdgeXpert), 5 and 6 Dec 2026, the client on the same machine. Qwen3.8-27B stays loaded on port 8000; its scheduler log showed no running requests during the SparkModelBench and served-speed runs.

### Tech2Wild's harness

[`bench/ab_bench.py`](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark/blob/70473ebd9445/bench/ab_bench.py) at `70473ebd`: an essay prompt, 512 output tokens, temperature 0.7, presence penalty 1.5, thinking off; three single-stream runs and one four-stream run per pass, two passes.

| Setup | 1 stream, tok/s | 4 streams, tok/s |
|---|---:|---:|
| Same image, no overlays: MTP=1, NVFP4 draft head | 44.5 to 45.5 | 102.9 to 106.4 |
| + GB10 GEMM plans | 46.2 to 47.2 | 103.2 to 105.9 |
| **`mtp` profile: + pico12** | **52.5 to 53.0**\* | **110.5 to 113.7** |
| `dflash` profile | 46.6 | 88.5 to 89.7 |

Each range covers two to six server starts. \*One further start, the first through the launch script, measured 50.6; two repeats with the launch script measured 52.7 and 53.0.

Tech2Wild's published numbers on the same harness, both on RadixArk's NVFP4 checkpoint: 48.1 / 140.9 with vLLM, 59.7 / 146.6 with the TensorFold engine.

### SparkModelBench

[Enntity's SparkModelBench](https://github.com/enntity/sparkmodelbench) at `8077f15f` (RigMark and RigMark Quality by Alex Ellis), all seven lanes, effort low.

| Lane | `mtp` | `dflash` |
|---|---:|---:|
| RigMark Quality tasks passed | 9 / 12 | 10 / 12 |
| Fidelity, mean NLL over 55,671 tokens (official FP8 anchor 0.9152) | 0.91604 | 0.91589 |
| 2-hop needles, 16K to 128K | 24 / 24 | 24 / 24 |
| Decode, code / prose / structured, tok/s | 58.1 / 51.9 / 61.7 | 76.4 / 50.5 / 102.8 |
| Concurrency, aggregate tok/s at 1 / 2 / 4 / 8 requests | 56 / 82 / 121 / 175 | 59 / 94 / 122 / 182 |
| Staggered four 16K requests, median wall | 32.3 s | 33.6 s |
| Cold prefill at 8K / 128K, tok/s | 4,121 / 3,804 | 4,193 / 4,012 |

Scored locally with the leaderboard's own `leaderboard/build.py` against the 15 Qwen 4 runs on it on 6 Dec, the `dflash` run comes to 78.4 and the `mtp` run to 75.6, placing 7th and 9th. The only other run on the official FP8 weights scores 76.0; the six runs above both are on 4-bit checkpoints. These two runs are not on the public leaderboard.

### Quality

| Check | Result |
|---|---|
| EvalScope 1.15.1 GPQA Diamond, 98,304 output tokens, reasoning effort high, 8 requests in flight so every decode step goes through pico12 | **172 / 198** (Qwen's published score: 86.9%) |
| The same, official FP8 without the overlays, 64 in flight | 174 / 198 |
| Faster weight or MoE-kernel options we tried, same settings: RadixArk NVFP4; NVFP4 through Marlin; official FP8 through Marlin; Enntity's NVFP4 + MXFP8 in vLLM | 169, 168, 169, 167 |
| Chat, reasoning, a tool-call round trip and an image, both profiles | 4 / 4 each |
| Three 8-character codes at 25 / 50 / 75% depth, ~131K and ~250K-token prompts, two samples each, both profiles | 4 / 4 each |

The GEMM plans and pico12 read the same weight bits but sum in a different order than cuBLAS, so greedy text can change at near-ties: each changed all three of our greedy probe prompts. The 172 above was measured with both on. Speculative decoding in both profiles is exact: drafts only decide how many tokens a step can accept.

## The mounted files

| Mounted file (under `vllm/`, unless noted) | Where it comes from | SHA-256 |
|---|---|---|
| `models/qwen4_exp/nvidia/low_latency_gemm.py` | `make_q4_llgemm_pico.py` from the image's file (`6181194b…`): GB10 skinny-GEMM plans from a JSON file (`AILAB_Q4_GEMM_PLANS`) and the pico12 hooks (`AILAB_Q4_PICO12`) | `3ef62449eca90449c4c9e00e444d89f372516bc65d1df9bb7ae9f5afa37e51d7` |
| `/opt/ailab-q4/plans.json` (not under `vllm/`) | `plans-qf3.json`: plans for 14 BF16 shapes at 2 and 8 rows, measured with `q4-gemm-sweep.py` | `7bead81bf6e2a3bdad7e46270cee6ac563b5d340a51332366c33a7122b9494aa` |
| `models/qwen4_exp/nvidia/ailab_q4_pico12.py` | ours: Qwen 4 wiring for pico12, a port of `../overlay/ailab_pico12.py` | `e22680f986b6913c9b1db2ed07605ae18425ce68baeca090ca57ce8a03820888` |
| `/opt/ailab-q4-pico12/` (not under `vllm/`) | `ailab_pico12_ext.so`, `ailab_pico12_range_ext.so`: knapcio's `inkling_pico12` bindings and Andy Shu's pico, compiled in the qwen4 image by `../overlay/build_pico12.py` | `so/SHA256SUMS`, written at build time |
| `models/qwen4_exp/nvidia/model.py` (`dflash`) | `make_q4_dflash.py` from the image's file (`7231086c…`): captures layers 20, 24, 28, 32 and 36's attention input for the drafter | `8b1e63c54a40b79726a3ab497cd2139b708ce4cd83a99a60ba61dbb6f7f5c78e` |
| `model_executor/models/config.py` (`dflash`) | `make_q4_allowlist.py` from the image's file (`307e3633…`): lets `dflash` past Qwen 4's speculative-method check | `4027183a20c4dc79e950e68c76b21294180eb54378a577574c9e69a791c72466` |
| `v1/worker/gpu/spec_decode/dflash/config.py` and `utils.py` (`dflash`) | `make_q4_dflash_head.py` from the image's files (`4f4d7187…`, `5ed8574d…`): `draft_lm_head_quantization` for DFlash drafters | `cb51bc4764e51bc42dc5f4e92c4ef78dc6708d82af2f3f325ca90c616cefc620`, `4a48ce4ba70d9d6ff2d16da2f3c699b55eb4c1837f2a320bff34cf827559ccbf` |
| `v1/worker/gpu/model_runner.py` (`dflash`) | `make_q4_b_policy_runner.py` from the image's file (`52284254…`): adaptive verify width, `../overlay/make_b_policy_runner.py` with four speculative tokens | `3893f9e73cc7f6601f8ae052d8cb69c63a0e131998baa99648de69477219162d` |

[`build-qwen4-overlay.sh`](build-qwen4-overlay.sh) builds all of them from the image's stock files and checks every Python output against these hashes. Each builder refuses any input but the stock file it was written for, so a new image needs new builders.

## What each change does

Each change was measured against controls on both sides (control, change, control) with the rule fixed before the run.

### GB10 GEMM plans

The image ships SM121 skinny-GEMM plans for K = 2560 shapes only. Qwen 4's hidden size is 2048, so all of its BF16 linears and its LM head ran cuBLAS. `plans-qf3.json` holds plans for the model's 14 BF16 shapes at 2 rows (one MTP request) and 8 rows (four). Single stream rose 3.8%; four streams changed by -1%.

### pico12

The BF16 linears and LM head (about 4.6 GB read per decode step) are coded at 0.786 of their BF16 bytes; the GEMV decodes them to the same BF16 bits for calls of 1 to 16 rows and falls back to the plans or cuBLAS above that. Single stream rose 11.4%, four streams 5.7%. The packs cost KV space: the pool goes from 1.44M tokens to between 1.06M and 1.11M, still four 262K-token requests.

### DFlash2 for Qwen 4

vLLM's qwen4 image has the DFlash2 speculator and drafter class but refuses `dflash` for Qwen 4 and never captures the hidden states the drafter reads. `make_q4_dflash.py` adds the capture at the point SGLang's Qwen 4 port uses ([PR #55182](https://github.com/sgl-project/sglang/pull/55182)): the attention input of layers 20, 24, 28, 32 and 36, one 2048-wide stream each. At the default block size the QSA indexer limits speculation to four tokens. `draft_lm_head_quantization` (NVFP4) and our adaptive verify width each added about 5%. With pico12 on in both, against the `mtp` profile on knapcio's decode table (temperature 0, one stream) it is faster on code (71.4 vs 59.4 tok/s) and structured output (76.5 vs 59.3), slower on prose (46.5 vs 51.3), and 11% slower on Tech2Wild's essay, so MTP stays the default.

### Tried and left out

- RadixArk NVFP4, either checkpoint through Marlin, and Enntity's NVFP4 + MXFP8 quant: faster, but GPQA 167 to 169.
- The image's own `enable_adaptive_verification`: refused for Qwen 4 (its PLE short-conv backend can't take trimmed query lengths).
- Seven DFlash2 tokens with `--block-size 6720`: runs, no faster on mixed prompts, 5% slower single stream and 15% slower at four streams.
- GEMM plans chosen from a cache-cold sweep: 3 to 5% slower than the cache-warm ones.
- Warming the PLE n-gram table's page cache before decode: no difference.

## Build and run

```bash
./vllm/qwen4-overlay/build-qwen4-overlay.sh       # once per image; ~2 min, no GPU
./vllm/qwen4-35b-a3b.sh                            # mtp profile, port 8001
PROFILE=dflash ./vllm/qwen4-35b-a3b.sh             # code and structured output
```

The script expects `~/models/Qwen4-35B-A3B-FP8` (and `~/models/Qwen4-35B-A3B-Dflash2` for `dflash`, RadixArk's drafter at `cb9d9b21`, which has no stated license) and the API key in `~/ailab/vllm/env`. Replace `TAILSCALE_IP` with the address to serve on.

## Credits

- [pico](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark/tree/fecdf82be468/overlay/inkling_pico12) by Andy Shu, with knapcio's PyTorch bindings (both MIT), fetched and compiled at build time.
- The hidden-state capture point follows SGLang's Qwen 4 port; RadixArk trained and published the DFlash2 drafter.
- Adaptive verify width is the idea of knapcio's SGLang Inkling recipe, which we built for vLLM in `../overlay/`.
- Measured with Tech2Wild's harness and Enntity's SparkModelBench (AGPL-3.0, used only to measure), which runs Alex Ellis's RigMark and RigMark Quality (MIT).
