#!/usr/bin/env python3
"""q4-gemm-sweep (5 Dec 2026): tune the qwen4 image's CuTe-DSL skinny GEMM for this checkpoint's BF16 linear shapes on GB10.
Runs inside the image with the GPU (nothing else on it). For each (N, K) and row count: time F.linear (cuBLAS) and each
SkinnyGemmConfig in a grid, both inside CUDA graphs (as in decode), check the output against F.linear, and keep the best
config only if it is >= 5% faster. Writes {"NxK": {"rows": {config fields}}} for make_q4_llgemm.py's AILAB_Q4_GEMM_PLANS.
  python3 q4-gemm-sweep.py shapes.json plans.json [rows=2,8]
shapes.json: [[N, K], ...]"""
import itertools
import json
import sys
import time

import torch
import torch.nn.functional as F
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
    row_stride_ok,
    shape_dynamic_skinny_gemm,
)

shapes = [tuple(s) for s in json.load(open(sys.argv[1]))]
out_path = sys.argv[2]
rows_list = [int(r) for r in (sys.argv[3] if len(sys.argv) > 3 else "2,8").split(",")]
assert shape_dynamic_skinny_gemm.is_available(), "skinny GEMM not available on this GPU"
dev = torch.device("cuda")
REPS = 50


def graph_time(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(REPS):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(5):
        t0 = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / REPS)
    return best


grid = [dict(block_size=b, outputs_per_block=o, k_unroll=u, vector_width=v)
        for b, o, u, v in itertools.product((64, 128, 256), (1, 2, 4), (1, 2, 4), (4, 8))]
plans, report = {}, []
for (N, K) in shapes:
    w = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02
    for r in rows_list:
        x = torch.randn(r, K, dtype=torch.bfloat16, device=dev)
        ref = F.linear(x, w)
        t_cublas = graph_time(lambda: F.linear(x, w))
        best = None
        for g in grid:
            for sk in (K, None):
                cfg = SkinnyGemmConfig(r, g["block_size"], g["outputs_per_block"], k_unroll=g["k_unroll"],
                                       vector_width=g["vector_width"], static_k=sk)
                try:
                    if not row_stride_ok(x, cfg):
                        continue
                    y = shape_dynamic_skinny_gemm(x, w, cfg)
                    err = ((y.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-6)).item()
                    if err > 2e-2:
                        continue
                    t = graph_time(lambda: shape_dynamic_skinny_gemm(x, w, cfg))
                except Exception as e:  # noqa: BLE001 (unsupported config for this shape)
                    continue
                if best is None or t < best[0]:
                    best = (t, cfg, err)
        line = {"N": N, "K": K, "rows": r, "cublas_us": round(t_cublas * 1e6, 2),
                "cublas_GBps": round(N * K * 2 / t_cublas / 1e9, 1)}
        if best:
            t, cfg, err = best
            line.update({"best_us": round(t * 1e6, 2), "best_GBps": round(N * K * 2 / t / 1e9, 1),
                         "speedup": round(t_cublas / t, 3), "err": err,
                         "cfg": dict(num_rows=cfg.num_rows, block_size=cfg.block_size, outputs_per_block=cfg.outputs_per_block,
                                     k_unroll=cfg.k_unroll, vector_width=cfg.vector_width, static_k=cfg.static_k)})
            if t_cublas / t >= 1.05:
                plans.setdefault(f"{N}x{K}", {})[str(r)] = line["cfg"]
        report.append(line)
        print(json.dumps(line), flush=True)
    del w
json.dump(plans, open(out_path, "w"), indent=1)
print("PLANS", json.dumps({k: list(v) for k, v in plans.items()}))
