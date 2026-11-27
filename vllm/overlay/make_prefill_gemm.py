"""Build the prefill expert-GEMM overlay of vllm/models/inkling2/nvidia/ops/moe_sm120.py.
Only the launch config of the NVFP4 prefill branch (token tile >= 128, Mini's N 2304 / K 1152|2304) changes:
  stock: BM 128, BN 64 (tile 128) or 128 (tile >= 256), BK 512, 8 warps, 2 stages
  ailab: BM 128, BN 256, BK 256, 8 warps, 2 stages
bench/mb_expert_gemm.py on GB10 measured it about 2x faster at one 4,096-token chunk, with outputs bit-identical to
stock. Decode tiles (<= 64) are unchanged.
usage: make_prefill_gemm.py <stock moe_sm120.py> <out moe_sm120.py>"""
import hashlib, sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
got = hashlib.sha256(s.encode()).hexdigest()
STOCK = "9ce1e2ed3929d97ece30e7b0dbe5bdb672968bfbca70fbb51cc45cd88e514998"  # this image's moe_sm120.py
assert got == STOCK, f"stock moe_sm120.py differs: {got}"
old = ("    block_m, block_n, num_warps = 32, 64, 4\n"
       "    if plan.tile >= 128 and n == 2304 and k in (1152, 2304):\n"
       "        # Mini's prefill tiles reuse each weight load across more routed rows.\n"
       "        block_m = 128\n"
       "        block_n = 128 if plan.tile >= 256 else 64\n"
       "        num_warps = 8\n")
new = ("    block_m, block_n, block_k, num_warps = 32, 64, 512, 4\n"
       "    if plan.tile >= 128 and n == 2304 and k in (1152, 2304):\n"
       "        # Mini's prefill tiles reuse each weight load across more routed rows.\n"
       "        # ailab (27 Nov 2026): BN 256 / BK 256 measured 1.9-2.1x faster on GB10 at tile 128 and 1.3-1.4x at\n"
       "        # tile 256 (was BN 64 or 128, BK 512), outputs bit-identical (mb_expert_gemm.py).\n"
       "        block_m = 128\n"
       "        block_n = 256\n"
       "        block_k = 256\n"
       "        num_warps = 8\n")
old_bk = ("        BM=block_m,\n"
          "        BN=block_n,\n"
          "        BK=512,\n")
new_bk = ("        BM=block_m,\n"
          "        BN=block_n,\n"
          "        BK=block_k,\n")
for a, b in ((old, new), (old_bk, new_bk)):
    assert s.count(a) == 1, "anchor not found exactly once: " + a[:60]
    s = s.replace(a, b)
open(dst, "w").write(s)
print("built", dst, hashlib.sha256(s.encode()).hexdigest())
