#!/usr/bin/env python3
"""make_q4_dflash_head (5 Dec 2026): let a DFlash/DFlash2 drafter use a quantized copy of the target's lm_head
(`"draft_lm_head_quantization": "nvfp4" | "fp8"` in --speculative-config), as the image already allows for EAGLE/MTP
and DSpark. The DFlash2 drafter's candidate step (qwen3_dflash2 compute_candidates -> get_top_k_tokens) runs a full
248,320 x 2,048 BF16 GEMV over the shared target head every step (~1 GB); the target's own head is untouched, and
the draft probabilities used by the rejection sampler come from the same quantized head, so the output distribution is
unchanged (only acceptance can move). Our QW2 did the same for MTP: greedy identical, +11% c1.

Two overlays, built only from the image's stock files:
  v1/worker/gpu/spec_decode/dflash/config.py  4f4d7187... : DFlashSpeculatorConfig accepts the option (EAGLE's check)
  v1/worker/gpu/spec_decode/dflash/utils.py   5ed8574d... : load_dflash_model installs quantized_lm_head_copy(...)
  python3 -I make_q4_dflash_head.py dflash_config.stock.py dflash_config.py dflash_utils.stock.py dflash_utils.py
"""
import hashlib
import sys

CFG_SHA = "4f4d7187f4c8f78572c361cc7acf5e02252e5dd6e439295f4867d48d2a1c0160"
UTL_SHA = "5ed8574db58d9c4799ec75b097bcf54693875f8896546cdad4819ca375bb3285"

CFG_EDITS = [(
    "    @classmethod\n"
    "    def adapt_draft_model_config(cls, spec: \"SpeculativeConfig\") -> None:\n",
    "    # ailab: a quantized copy of the shared target lm_head for the drafter (as EAGLE / DSpark).\n"
    "    supported_options = frozenset({\"draft_lm_head_quantization\"})\n"
    "\n"
    "    @classmethod\n"
    "    def apply_options(cls, spec: \"SpeculativeConfig\") -> None:\n"
    "        from vllm.v1.worker.gpu.spec_decode.eagle.config import (\n"
    "            check_draft_lm_head_quantization,\n"
    "        )\n"
    "\n"
    "        check_draft_lm_head_quantization(spec)\n"
    "\n"
    "    @classmethod\n"
    "    def adapt_draft_model_config(cls, spec: \"SpeculativeConfig\") -> None:\n",
)]
UTL_EDITS = [(
    "        if draft_lm_head is not None:\n"
    "            del dflash_model.lm_head\n"
    "        dflash_model.lm_head = target_lm_head\n",
    "        if draft_lm_head is not None:\n"
    "            del dflash_model.lm_head\n"
    "        quantization = speculative_config.draft_lm_head_quantization\n"
    "        if quantization is not None:\n"
    "            # ailab: the drafter reads a quantized copy; the target keeps its own head.\n"
    "            from vllm.model_executor.layers.quantization.online.lm_head import (\n"
    "                quantized_lm_head_copy,\n"
    "            )\n"
    "\n"
    "            dflash_model.lm_head = quantized_lm_head_copy(target_lm_head, quantization)\n"
    "        else:\n"
    "            dflash_model.lm_head = target_lm_head\n",
)]


def build(src, dst, sha, edits):
    data = open(src, "rb").read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha:
        sys.exit(f"make_q4_dflash_head: {src} sha256 {got} is not the image's stock file ({sha})")
    text = data.decode()
    for old, new in edits:
        if text.count(old) != 1:
            sys.exit(f"make_q4_dflash_head: anchor not found exactly once in {src}: {old[:70]!r}")
        text = text.replace(old, new)
    open(dst, "w").write(text)
    print("out", dst, hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    a = sys.argv[1:]
    build(a[0], a[1], CFG_SHA, CFG_EDITS)
    build(a[2], a[3], UTL_SHA, UTL_EDITS)
