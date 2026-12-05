#!/usr/bin/env python3
"""make_q4_llgemm_pico (5 Dec 2026): low_latency_gemm.py overlay with QF3's switches plus the pico12 port's hooks.

Starts from the image's stock models/qwen4_exp/nvidia/low_latency_gemm.py (6181194b...), applies make_q4_llgemm.py's two
edits (AILAB_Q4_GEMM_PLANS, AILAB_Q4_GEMM_LOG), then:
  P1. imports ailab_q4_pico12 (mounted beside this file) only when AILAB_Q4_PICO12 is set; otherwise _ailab_pico = None
      and the file behaves like make_q4_llgemm.py's output
  P2. _Qwen4ExpLowLatencyApply.process_weights_after_loading: after the stock hook, code the layer's weight
  P3. enable_qwen4_exp_low_latency_gemm: also routes BF16 linears / the LM head without a skinny-GEMM plan through the
      custom op when pico will code them (warm-up configs only for planned shapes)
  P4. the qwen4_exp_low_latency_gemm custom op tries the coded GEMV first (1..16 rows), then the plan, then F.linear
  python3 -I make_q4_llgemm_pico.py low_latency_gemm.stock.py low_latency_gemm.pico.py
"""
import hashlib
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("make_q4_llgemm", os.path.join(HERE, "make_q4_llgemm.py"))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

P1_OLD = base.ADD1
P1_NEW = base.ADD1 + '''
# ailab: pico12 port (ailab_q4_pico12.py, mounted beside this file), only when AILAB_Q4_PICO12 is set
_ailab_pico = None
if _ailab_os.environ.get("AILAB_Q4_PICO12", "").strip().lower() not in ("", "0", "off", "none", "no", "false"):
    from . import ailab_q4_pico12 as _ailab_pico  # noqa: E402
'''
EDITS = [
    (  # P2
        "class _Qwen4ExpLowLatencyApply:\n"
        "    def apply(\n",
        "class _Qwen4ExpLowLatencyApply:\n"
        "    def process_weights_after_loading(self, layer: nn.Module) -> None:\n"
        "        super().process_weights_after_loading(layer)  # type: ignore[misc]\n"
        "        if _ailab_pico is not None:  # ailab: code this weight for the pico GEMV\n"
        "            _ailab_pico.register(\n"
        "                layer.weight,\n"
        "                getattr(layer, \"prefix\", \"\") or f\"layer{id(layer):x}\",\n"
        "                isinstance(self, Qwen4ExpLowLatencyEmbeddingMethod),\n"
        "            )\n"
        "\n"
        "    def apply(\n",
    ),
    (  # P4
        "def _qwen4_exp_low_latency_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:\n"
        "    plans = QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.get(\n",
        "def _qwen4_exp_low_latency_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:\n"
        "    if _ailab_pico is not None:  # ailab: coded GEMV at 1..16 rows\n"
        "        _ailab_y = _ailab_pico.try_gemv(x, weight)\n"
        "        if _ailab_y is not None:\n"
        "            return _ailab_y\n"
        "    plans = QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.get(\n",
    ),
    (  # P3
        "        plan = plans.get((weight.shape[0], weight.shape[1]))\n"
        "        if plan is None:\n"
        "            continue\n"
        "        if is_linear:\n"
        "            child.quant_method = Qwen4ExpLowLatencyLinearMethod()\n"
        "        else:\n"
        "            child.quant_method = Qwen4ExpLowLatencyEmbeddingMethod()\n"
        "        warmup_configs.update(plan.values())\n",
        "        plan = plans.get((weight.shape[0], weight.shape[1]))\n"
        "        if plan is None and not (\n"
        "            _ailab_pico is not None and _ailab_pico.wants(weight, not is_linear)\n"
        "        ):\n"
        "            continue\n"
        "        if is_linear:\n"
        "            child.quant_method = Qwen4ExpLowLatencyLinearMethod()\n"
        "        else:\n"
        "            child.quant_method = Qwen4ExpLowLatencyEmbeddingMethod()\n"
        "        if plan is not None:\n"
        "            warmup_configs.update(plan.values())\n",
    ),
]


def main():
    src, dst = sys.argv[1], sys.argv[2]
    data = open(src, "rb").read()
    got = hashlib.sha256(data).hexdigest()
    if got != base.STOCK_SHA:
        sys.exit(f"make_q4_llgemm_pico: {src} sha256 {got} is not the image's stock file ({base.STOCK_SHA})")
    text = data.decode()
    for old, new in [(base.A1, base.ADD1), (base.A2, base.ADD2), (P1_OLD, P1_NEW)] + EDITS:
        if text.count(old) != 1:
            sys.exit(f"make_q4_llgemm_pico: anchor not found exactly once: {old[:70]!r}")
        text = text.replace(old, new)
    open(dst, "w").write(text)
    print("out", dst, hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
