"""Build the INT8 DFlash2 draft overlay from tonyd2wild's patched qwen3_dflash2.py.

Adds, behind AILAB_DFLASH2_Q8=1 (off = byte-for-byte tonyd2wild's behaviour):
  - custom op ailab_dflash2_q8_linear(x, weight, q, scale): sxuff's weight-only INT8 GEMV (gemv_q8,
    mounted as vllm/model_executor/models/inkling_gemv_q8.py) for <= 64 rows, else F.linear (the stock CUDA path for
    these shapes: no skinny-GEMM plans). Opaque to torch.compile, so the row branch adds no guards.
  - _AilabQ8LinearMethod(UnquantizedLinearMethod): apply() uses the layer's INT8 copy; still an UnquantizedLinearMethod
    for the isinstance checks in qwen3_dflash.py.
  - in attach_target(): INT8 copies (non-persistent buffers, made once at load so CUDA graphs see fixed addresses) of
    the drafter's fc / qkv_proj / o_proj / gate_up_proj / down_proj, and of the target LM head that the drafter shares
    for its candidates; an _apply_head override on the drafter's OWN candidate LogitsProcessor only. The target's head,
    its logits processor and every verification GEMM are untouched, so outputs can't change; only proposals can.
usage: make_dflash2_q8.py <tonyd2wild qwen3_dflash2.py> <out qwen3_dflash2.py>
"""
import hashlib, sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
BASE = "0c69145cda0a4a51d86c9498a3fe9e2aac6bf2d9286324549819886001726bf8"
got = hashlib.sha256(s.encode()).hexdigest()
assert got == BASE, f"base file differs from tonyd2wild's patched qwen3_dflash2.py: {got}"

edits = [
    # 1. imports
    ("from vllm.utils.torch_utils import direct_register_custom_op\n",
     "from vllm.utils.torch_utils import direct_register_custom_op\n"
     "import os as _ailab_os  # ailab AB9\n"
     "from vllm.logger import init_logger as _ailab_init_logger  # ailab AB9\n"
     "from vllm.model_executor.layers.linear import (  # ailab AB9\n"
     "    UnquantizedLinearMethod as _AilabUnquantizedLinearMethod,\n"
     ")\n"),
    ("from .utils import maybe_prefix\n",
     "from .utils import maybe_prefix\n"
     "from .inkling_gemv_q8 import MAX_M as _AILAB_Q8_MAX_M  # ailab AB9: sxuff's gemv_q8.py\n"
     "from .inkling_gemv_q8 import gemv_q8 as _ailab_gemv_q8\n"
     "from .inkling_gemv_q8 import quantize_rows as _ailab_quantize_rows\n"),
    # 2. custom op + linear method, after the existing score_edges op
    ('direct_register_custom_op(\n    op_name="dflash2_score_edges",\n    op_func=dflash2_score_edges_impl,\n'
     '    fake_impl=dflash2_score_edges_fake,\n)\n',
     'direct_register_custom_op(\n    op_name="dflash2_score_edges",\n    op_func=dflash2_score_edges_impl,\n'
     '    fake_impl=dflash2_score_edges_fake,\n)\n'
     '\n\n'
     '# ---- ailab (25 Nov 2026, AB9): INT8 copies of the draft-only weight reads -----------------------------------\n'
     '# AILAB_DFLASH2_Q8=1: low-M draft GEMMs (<= 64 rows = 8 requests x block 8) read per-row INT8 copies through\n'
     "# sxuff's weight-only INT8 GEMV; above that (context precompute, prefill) the stock F.linear runs. The target\n"
     '# verifies every token with its own BF16 weights and head, so outputs are unchanged; only proposals can change.\n'
     '_AILAB_Q8_LOG = _ailab_init_logger(__name__)\n'
     '\n\n'
     'def ailab_dflash2_q8_linear_impl(\n'
     '    x: torch.Tensor, weight: torch.Tensor, q: torch.Tensor, scale: torch.Tensor\n'
     ') -> torch.Tensor:\n'
     '    rows = x.numel() // x.shape[-1]\n'
     '    if 0 < rows <= _AILAB_Q8_MAX_M and x.dtype == torch.bfloat16:\n'
     '        return _ailab_gemv_q8(x, q, scale)\n'
     '    return F.linear(x, weight)\n'
     '\n\n'
     'def ailab_dflash2_q8_linear_fake(\n'
     '    x: torch.Tensor, weight: torch.Tensor, q: torch.Tensor, scale: torch.Tensor\n'
     ') -> torch.Tensor:\n'
     '    return x.new_empty((*x.shape[:-1], weight.shape[0]))\n'
     '\n\n'
     'direct_register_custom_op(\n'
     '    op_name="ailab_dflash2_q8_linear",\n'
     '    op_func=ailab_dflash2_q8_linear_impl,\n'
     '    fake_impl=ailab_dflash2_q8_linear_fake,\n'
     ')\n'
     '\n\n'
     '# The drafter\'s candidate LogitsProcessor runs with head_dtype=float32 (Inkling): stock _apply_head then does\n'
     '# torch.mm(flat, weight.t(), out_dtype=float32). Same here with an fp32-output INT8 GEMV for <= 64 rows; above\n'
     '# that, exactly the stock torch.mm. (AB9 missed this branch: the head stayed BF16. Found in PR2, 25 Nov.)\n'
     'def ailab_dflash2_q8_head_fp32_impl(\n'
     '    x: torch.Tensor, weight: torch.Tensor, q: torch.Tensor, scale: torch.Tensor\n'
     ') -> torch.Tensor:\n'
     '    flat = x.reshape(-1, x.shape[-1])\n'
     '    if 0 < flat.shape[0] <= _AILAB_Q8_MAX_M and x.dtype == torch.bfloat16:\n'
     '        out = _ailab_gemv_q8(flat, q, scale, out_dtype=torch.float32)\n'
     '    else:\n'
     '        out = torch.mm(flat, weight.t(), out_dtype=torch.float32)\n'
     '    return out.reshape(*x.shape[:-1], -1)\n'
     '\n\n'
     'def ailab_dflash2_q8_head_fp32_fake(\n'
     '    x: torch.Tensor, weight: torch.Tensor, q: torch.Tensor, scale: torch.Tensor\n'
     ') -> torch.Tensor:\n'
     '    return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=torch.float32)\n'
     '\n\n'
     'direct_register_custom_op(\n'
     '    op_name="ailab_dflash2_q8_head_fp32",\n'
     '    op_func=ailab_dflash2_q8_head_fp32_impl,\n'
     '    fake_impl=ailab_dflash2_q8_head_fp32_fake,\n'
     ')\n'
     '\n\n'
     'class _AilabQ8LinearMethod(_AilabUnquantizedLinearMethod):\n'
     '    """UnquantizedLinearMethod whose apply() reads the layer\'s INT8 copy for low-M calls."""\n'
     '\n'
     '    def apply(self, layer, x, bias=None):\n'
     '        if bias is None and hasattr(layer, "ailab_q8_w"):\n'
     '            return torch.ops.vllm.ailab_dflash2_q8_linear(\n'
     '                x, layer.weight, layer.ailab_q8_w, layer.ailab_q8_s\n'
     '            )\n'
     '        return super().apply(layer, x, bias)\n'
     '# ---- end ailab AB9 ------------------------------------------------------------------------------------------\n'),
    # 3. hook at the end of attach_target
    ("            self.model.target_embed_norm = embed_norm\n",
     "            self.model.target_embed_norm = embed_norm\n"
     '        if _ailab_os.environ.get("AILAB_DFLASH2_Q8", "0") == "1":  # ailab AB9\n'
     "            self._ailab_enable_q8()\n"
     "\n"
     "    @torch.no_grad()\n"
     "    def _ailab_enable_q8(self) -> None:\n"
     '        """ailab AB9: per-row INT8 copies of the draft-only weight reads, made once at load."""\n'
     "        n_bytes, done = 0, 0\n"
     "        mods = []\n"
     '        fc = getattr(self.model, "fc", None)\n'
     "        if isinstance(fc, nn.Module):\n"
     "            mods.append(fc)\n"
     "        for layer in self.model.layers:\n"
     "            mods += [layer.self_attn.qkv_proj, layer.self_attn.o_proj,\n"
     "                     layer.mlp.gate_up_proj, layer.mlp.down_proj]\n"
     "        for mod in mods:\n"
     '            w = getattr(mod, "weight", None)\n'
     "            if (\n"
     '                type(getattr(mod, "quant_method", None)) is not _AilabUnquantizedLinearMethod\n'
     "                or w is None or w.dtype != torch.bfloat16 or w.dim() != 2\n"
     '                or getattr(mod, "bias", None) is not None\n'
     "            ):\n"
     "                continue\n"
     '            q, sc = _ailab_quantize_rows(w, "int8")\n'
     '            mod.register_buffer("ailab_q8_w", q, persistent=False)\n'
     '            mod.register_buffer("ailab_q8_s", sc, persistent=False)\n'
     "            mod.quant_method = _AilabQ8LinearMethod()\n"
     "            n_bytes += q.numel() + sc.numel() * 4\n"
     "            done += 1\n"
     "        head = self.lm_head\n"
     '        hw = getattr(head, "weight", None)\n'
     "        head_ok = hw is not None and hw.dtype == torch.bfloat16 and hw.dim() == 2\n"
     "        if head_ok:\n"
     '            q, sc = _ailab_quantize_rows(hw, "int8")\n'
     '            self.register_buffer("ailab_head_q8_w", q, persistent=False)\n'
     '            self.register_buffer("ailab_head_q8_s", sc, persistent=False)\n'
     "            proc = self.candidate_logits_processor\n"
     "            orig = proc._apply_head\n"
     "\n"
     "            def _apply_head(lm_head, hidden_states, embedding_bias, _orig=orig, _proc=proc):\n"
     "                if embedding_bias is None and lm_head is head:\n"
     "                    if _proc.head_dtype is None or _proc.head_dtype == hidden_states.dtype:\n"
     "                        return torch.ops.vllm.ailab_dflash2_q8_linear(\n"
     "                            hidden_states, lm_head.weight, self.ailab_head_q8_w, self.ailab_head_q8_s\n"
     "                        )\n"
     "                    if _proc.head_dtype == torch.float32 and hidden_states.is_cuda:\n"
     "                        return torch.ops.vllm.ailab_dflash2_q8_head_fp32(\n"
     "                            hidden_states, lm_head.weight, self.ailab_head_q8_w, self.ailab_head_q8_s\n"
     "                        )\n"
     "                return _orig(lm_head, hidden_states, embedding_bias)\n"
     "\n"
     "            proc._apply_head = _apply_head\n"
     "            n_bytes += q.numel() + sc.numel() * 4\n"
     "        _AILAB_Q8_LOG.info(\n"
     '            "ailab AB9: INT8 draft-only copies for %d drafter linears, shared head %s (%.0f MB); "\n'
     '            "candidate head_dtype %s",\n'
     '            done, "yes" if head_ok else "no", n_bytes / 1e6, self.candidate_logits_processor.head_dtype,\n'
     "        )\n"),
]
for old, new in edits:
    assert s.count(old) == 1, "not found exactly once: " + old[:80]
    s = s.replace(old, new)
open(dst, "w").write(s)
print("built", dst, hashlib.sha256(s.encode()).hexdigest())
