#!/usr/bin/env python3
"""mb_expert_gemm: launch-config sweep of Inkling2's SM120/121 NVFP4 prefill expert GEMM
(vllm/models/inkling2/nvidia/ops/moe_sm120.py `_expert_gemm`), at the shapes of one 4096-token prefill chunk.
Run inside the vLLM image (GPU); a serving container can stay up if it is idle:
  python3 mb_expert_gemm.py [--tokens 4096] [--tile 128] [--out results.json]
Routing: tokens x top-8 rows over 128 experts (multinomial, seed 0), each expert's rows padded to `tile`-row tiles, the
tile table laid out as moe.py does (expert per tile, row limit per tile, tile count; MAX_CTAS rounded up to a power of
two as PR69288 does). Inputs are random bytes (FP4 values and E4M3 scales; timing does not depend on values).
Shapes: gate/up N=2304 K=2304 and down N=2304 K=1152 (Inkling 2 Mini). Stock config for tile 128:
BM 128, BN 64, BK 512, 8 warps, 2 stages. Each config's valid output rows are compared bit for bit with the stock
config's (exactness), and timed with triton.testing.do_bench (median ms)."""
import argparse, itertools, json, math

import torch
from vllm.triton_utils import triton
from vllm.models.inkling2.nvidia.ops.moe_sm120 import _expert_gemm

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, default=4096)
ap.add_argument("--tile", type=int, default=128)
ap.add_argument("--out", default="")
a = ap.parse_args()
dev = "cuda"
E, TOPK, TILE = 128, 8, a.tile
g = torch.Generator().manual_seed(0)
counts = torch.multinomial(torch.ones(E), a.tokens * TOPK, replacement=True, generator=g).bincount(minlength=E).tolist()
ntiles = [math.ceil(c / TILE) for c in counts]
num_tiles = sum(ntiles)
rows_routed = sum(counts)
max_ctas = min(E, rows_routed) + (rows_routed - min(E, rows_routed)) // TILE
max_ctas = 1 << (max_ctas - 1).bit_length()                       # PR69288
tiles = torch.zeros(2 * max_ctas + 3, dtype=torch.int32)
t = 0
valid = torch.zeros(max_ctas * TILE, dtype=torch.bool)
for e, (c, n) in enumerate(zip(counts, ntiles)):
    start = t * TILE
    for j in range(n):
        tiles[t + j] = e
        tiles[max_ctas + t + j] = start + c
    valid[start:start + c] = True
    t += n
tiles[2 * max_ctas] = num_tiles
tiles[2 * max_ctas + 1] = num_tiles * TILE
tiles = tiles.to(dev)
rows = max_ctas * TILE
print(f"tokens {a.tokens}, routed rows {rows_routed}, rows/expert min {min(counts)} max {max(counts)}, "
      f"tiles {num_tiles}, MAX_CTAS {max_ctas}, tile {TILE}")


def rand_u8(*shape):
    return torch.randint(0, 256, shape, dtype=torch.uint8, device=dev)


def rand_e4m3(*shape):  # finite positive E4M3 scales around 1
    return (torch.rand(shape, device=dev) * 1.5 + 0.25).to(torch.float8_e4m3fn)


def launch(act, act_scale, row_scale, w, w_scale, ones, out, N, K, BM, BN, BK, warps, stages):
    _expert_gemm[(max_ctas, triton.cdiv(TILE, BM), triton.cdiv(N, BN))](
        act, act_scale, row_scale, w, w_scale, ones, out, tiles,
        MAX_CTAS=max_ctas, N=N, K=K, TILE=TILE, BM=BM, BN=BN, BK=BK, num_warps=warps, num_stages=stages)


STOCK = (128, 128 if TILE >= 256 else 64, 512, 8, 2)
GRID = [c for c in itertools.product((64, 128), (64, 128, 256), (256, 512), (4, 8), (2, 3, 4)) if c[0] <= TILE]
results = {}
for name, N, K in (("gate_up", 2304, 2304), ("down", 2304, 1152)):
    act = rand_u8(rows, K // 2)
    act_scale = rand_e4m3(rows * (K // 16))
    row_scale = torch.rand(rows, device=dev) + 0.5
    w = rand_u8(E, N, K // 2)
    w_scale = rand_e4m3(E, N, K // 16)
    ones = torch.ones(E, device=dev)
    flops = 2.0 * rows_routed * N * K
    ref = torch.empty((rows, N), dtype=torch.bfloat16, device=dev)
    launch(act, act_scale, row_scale, w, w_scale, ones, ref, N, K, *STOCK)
    torch.cuda.synchronize()
    vm = valid.to(dev)
    res = []
    for cfg in [STOCK] + [c for c in GRID if c != STOCK]:
        out = torch.empty((rows, N), dtype=torch.bfloat16, device=dev)
        try:
            launch(act, act_scale, row_scale, w, w_scale, ones, out, N, K, *cfg)
            torch.cuda.synchronize()
            same = bool(torch.equal(out[vm], ref[vm]))
            ms = triton.testing.do_bench(lambda: launch(act, act_scale, row_scale, w, w_scale, ones, out, N, K, *cfg),
                                         warmup=10, rep=60)
            res.append({"cfg": cfg, "ms": round(ms, 4), "tflops": round(flops / ms / 1e9, 1), "exact": same})
        except Exception as e:
            res.append({"cfg": cfg, "error": repr(e)[:120]})
    ok = sorted((r for r in res if "ms" in r), key=lambda r: r["ms"])
    stock = next(r for r in res if r["cfg"] == STOCK)
    print(f"\n== {name} (N {N}, K {K}): stock {STOCK} {stock.get('ms')} ms, {stock.get('tflops')} TFLOP/s")
    for r in ok[:10]:
        print(f"  BM/BN/BK/warps/stages {r['cfg']}: {r['ms']:.4f} ms, {r['tflops']:6.1f} TFLOP/s, "
              f"x{stock['ms'] / r['ms']:.2f} vs stock, exact {r['exact']}")
    print(f"  {sum(1 for r in res if 'error' in r)} configs failed to compile or launch")
    results[name] = res
if a.out:
    json.dump({"counts": counts, "max_ctas": max_ctas, "tile": TILE, "results": results}, open(a.out, "w"), indent=1)
