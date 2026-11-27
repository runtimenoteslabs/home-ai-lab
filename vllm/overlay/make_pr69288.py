"""Build the vLLM PR #69288 overlay (lpalbou, open, head 31e6bb2164) from this image's own trtllm_bmm.py.
The PR changes one line of logic in expert_plan(): off the TRT-LLM-gen path, round max_ctas (a Triton constexpr)
up to the next power of two so prompt lengths share compiled kernels (12-15 variants instead of ~one per length)."""
import hashlib, sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
STOCK = "06079d73cf93872baf42c23c9d95e9981c2517d74c7bfe976717839f8de94939"
got = hashlib.sha256(s.encode()).hexdigest()
assert got == STOCK, f"stock trtllm_bmm.py differs: {got}"
old = ("    if not use_sm100_kernels():\n"
       "        # No TRT-LLM-gen kernels (Hopper): only `route`'s layout.\n"
       "        return ExpertPlan(tile, max_ctas, (0, 0))\n")
new = ("    if not use_sm100_kernels():\n"
       "        # No TRT-LLM-gen kernels (Hopper, SM12x): only `route`'s layout. The\n"
       "        # Triton kernels take MAX_CTAS as a constexpr, so round this upper\n"
       "        # bound up to a power of two to share compiled kernels across sizes.\n"
       "        # (ailab overlay, 25 Nov 2026: vLLM PR #69288 @ 31e6bb2164, applied to this image's file.)\n"
       "        return ExpertPlan(tile, 1 << (max_ctas - 1).bit_length(), (0, 0))\n")
assert s.count(old) == 1
s = s.replace(old, new)
open(dst, "w").write(s)
print("patched sha256", hashlib.sha256(s.encode()).hexdigest())
