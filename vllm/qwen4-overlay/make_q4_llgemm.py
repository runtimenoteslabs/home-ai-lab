#!/usr/bin/env python3
"""make_q4_llgemm (5 Dec 2026): build an overlay of the qwen4 image's models/qwen4_exp/nvidia/low_latency_gemm.py.

The image's GB10 (SM121) skinny-GEMM plans are keyed to K = 2560 shapes; this checkpoint's hidden size is 2048, so no
BF16 linear gets the low-latency kernel and all run F.linear (cuBLAS). The overlay adds two switches, both off by default
(the file then behaves like the stock one):
  AILAB_Q4_GEMM_LOG=1         log every eligible BF16 linear / lm_head (runtime name and (N, K) shape) at load
  AILAB_Q4_GEMM_PLANS=<json>  extra (12, 1) plans {"NxK": {"rows": {SkinnyGemmConfig fields}}} measured by q4-gemm-sweep.py
Refuses any input but the stock file (sha256 6181194b...).
  python3 -I make_q4_llgemm.py low_latency_gemm.stock.py low_latency_gemm.py
"""
import hashlib
import sys

STOCK_SHA = "6181194b2c0838256e3a425b5ebaaa50db97b92ff76c6add01c68184896b27fe"
A1 = "    (12, 1): QWEN4_EXP_SM121_GEMM_PLANS,\n}\n"
ADD1 = A1 + '''
# ailab: extra GB10 plans from AILAB_Q4_GEMM_PLANS (JSON, measured on this box), appended by make_q4_llgemm.py
import json as _ailab_json  # noqa: E402
import os as _ailab_os  # noqa: E402

from vllm.logger import init_logger as _ailab_init_logger  # noqa: E402

_ailab_logger = _ailab_init_logger(__name__)
_ailab_plans_path = _ailab_os.environ.get("AILAB_Q4_GEMM_PLANS", "")
if _ailab_plans_path:
    _ailab_n = 0
    for _ailab_key, _ailab_rows in _ailab_json.load(open(_ailab_plans_path)).items():
        _ailab_N, _ailab_K = (int(_t) for _t in _ailab_key.split("x"))
        QWEN4_EXP_SM121_GEMM_PLANS[(_ailab_N, _ailab_K)] = {
            int(_r): SkinnyGemmConfig(**_c) for _r, _c in _ailab_rows.items()
        }
        _ailab_n += 1
    _ailab_logger.info("ailab q4 gemm: %d extra SM121 plans from %s", _ailab_n, _ailab_plans_path)
'''
A2 = '''    if dtype != torch.bfloat16 or not plans:
        return
    if not shape_dynamic_skinny_gemm.is_available():
        return
'''
ADD2 = '''    if _ailab_os.environ.get("AILAB_Q4_GEMM_LOG") == "1":
        _ailab_seen: dict = {}
        for _ailab_name, _ailab_child in module.named_modules():
            _lin = isinstance(_ailab_child, LinearBase) and type(_ailab_child.quant_method) is UnquantizedLinearMethod
            _head = isinstance(_ailab_child, ParallelLMHead) and type(_ailab_child.quant_method) is UnquantizedEmbeddingMethod
            _w = getattr(_ailab_child, "weight", None)
            if (_lin or _head) and _w is not None and _w.dim() == 2:
                _ailab_seen.setdefault((_w.shape[0], _w.shape[1]), []).append(_ailab_name)
        for (_n, _k), _names in sorted(_ailab_seen.items(), key=lambda kv: -kv[0][0] * kv[0][1] * len(kv[1])):
            _ailab_logger.info("ailab q4 gemm shape %dx%d x%d planned=%s e.g. %s", _n, _k, len(_names),
                               (_n, _k) in plans, _names[0])
''' + A2


def main():
    src, dst = sys.argv[1], sys.argv[2]
    data = open(src, "rb").read()
    got = hashlib.sha256(data).hexdigest()
    if got != STOCK_SHA:
        sys.exit(f"make_q4_llgemm: {src} sha256 {got} is not the image's stock file ({STOCK_SHA})")
    text = data.decode()
    for a in (A1, A2):
        if text.count(a) != 1:
            sys.exit(f"make_q4_llgemm: anchor not found exactly once: {a[:60]!r}")
    text = text.replace(A1, ADD1).replace(A2, ADD2)
    open(dst, "w").write(text)
    print("out", dst, hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
