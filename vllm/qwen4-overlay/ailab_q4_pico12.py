"""ailab_q4_pico12 (ailab, 5 Dec 2026): Qwen 4's small-batch BF16 linears and LM head on exactly coded 12-bit weights.

Port of our Inkling module (home-ai-lab vllm/overlay/ailab_pico12.py, 4 Dec 2026) to vLLM's qwen4 image
(vllm/vllm-openai@sha256:63a160da..., models/qwen4_exp/nvidia). The kernels are pico by Andy Shu (MIT) with knapcio's
PyTorch bindings from his inkling_pico12 overlay (MIT, github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark @ fecdf82be468),
built unmodified for this image by build_pico12.py. pico codes a BF16 matrix in 12 bits per weight where it can and
decodes to the same BF16 bits on the fly; EXT.encode refuses any matrix whose coding does not decode bit for bit.

Wiring (low_latency_gemm.py overlay built by make_q4_llgemm_pico.py; everything off unless AILAB_Q4_PICO12 is set):
  register(weight, label)  after a layer's weights load (Qwen4ExpLowLatency*Method.process_weights_after_loading)
  try_gemv(x, weight)      first thing in the qwen4_exp_low_latency_gemm custom op: the coded GEMV at 1..16 rows,
                           None otherwise (the op then runs its skinny-GEMM plan or F.linear as before)
Levers (AILAB_Q4_PICO12, comma list): dense = every BF16 linear the dispatch covers; lmhead = the LM head; all = both.
The BF16 originals stay for prefill, > 16 rows and every other reader. Outputs are BF16, as the stock op's; the weights
are bit-identical, only the summation order differs from cuBLAS / the skinny GEMM.
"""

import importlib.machinery
import importlib.util
import os
import sys

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MAX_ROWS = 16  # pico's dsk::kMaxRows
LEVERS = ("dense", "lmhead")
EXT_NAME = "ailab_pico12_ext"


class Cfg:
    levers: tuple = ()
    so_dir = "/opt/ailab-q4-pico12"
    wk = 16
    pdl = False


CFG = Cfg()
EXT = None
PACKS = {}  # label -> Pack (kept across reloads)
DENSE = {}  # (weight data_ptr, N, K) -> Pack
STATE = {"first": set(), "warned": set(), "bytes": 0, "raw": 0, "n": 0}


def parse_levers(raw):
    items = [x.strip().lower() for x in (raw or "").split(",") if x.strip()]
    if not items or any(x in ("0", "off", "none", "no", "false") for x in items):
        return ()
    out = []
    for x in items:
        if x == "all":
            out.extend(LEVERS)
        elif x in LEVERS:
            out.append(x)
        else:
            raise RuntimeError(f"ailab_q4_pico12: unknown AILAB_Q4_PICO12 entry {x!r} (known: {', '.join(LEVERS)}, all)")
    return tuple(dict.fromkeys(out))


def configure():
    CFG.levers = parse_levers(os.environ.get("AILAB_Q4_PICO12", ""))
    CFG.so_dir = os.environ.get("AILAB_Q4_PICO12_SO_DIR", "").strip() or "/opt/ailab-q4-pico12"
    CFG.wk = int(os.environ.get("AILAB_Q4_PICO12_WK", "16"))
    CFG.pdl = os.environ.get("AILAB_Q4_PICO12_PDL", "0") == "1"
    return CFG


def enabled(kind=None):
    return bool(CFG.levers) if kind is None else kind in CFG.levers


def load_ext():
    global EXT
    if EXT is None:
        path = os.path.join(CFG.so_dir, EXT_NAME + ".so")
        if not os.path.isfile(path):
            raise RuntimeError(f"ailab_q4_pico12: {path} is missing")
        if EXT_NAME in sys.modules:
            EXT = sys.modules[EXT_NAME]
        else:
            loader = importlib.machinery.ExtensionFileLoader(EXT_NAME, path)
            spec = importlib.util.spec_from_file_location(EXT_NAME, path, loader=loader)
            mod = importlib.util.module_from_spec(spec)
            loader.exec_module(mod)
            sys.modules[EXT_NAME] = mod
            EXT = mod
    return EXT


def shape_reason(n, k):
    if n % 8:
        return f"N={n} not a multiple of 8"
    if k % 32:
        return f"K={k} not a multiple of 32"
    if k // 32 < CFG.wk:
        return f"K={k} has fewer than wk={CFG.wk} steps of 32"
    if n >= 2**31 or (n // 8) * (k // 32) >= 2**31:
        return f"[{n}, {k}] too large"
    return None


def wants(weight, is_head):
    """Whether this weight would be coded (used to route layers without a skinny-GEMM plan through the custom op)."""
    if not enabled("lmhead" if is_head else "dense"):
        return False
    return weight is not None and weight.dim() == 2 and shape_reason(weight.shape[0], weight.shape[1]) is None


class Pack:
    __slots__ = ("buf", "n", "k", "mt", "label")

    def __init__(self, buf, n, k, label):
        self.buf, self.n, self.k, self.label = buf, n, k, label
        self.mt = 2 if n % 16 == 0 else 1  # n-tiles of 8 rows per warp


def _warn_once(key, msg):
    if key not in STATE["warned"]:
        STATE["warned"].add(key)
        logger.warning("ailab_q4_pico12: %s", msg)


def register(weight, label, is_head):
    """Code a loaded [N, K] BF16 weight. On a reload of the same label the coding is written into the existing buffer,
    so CUDA graphs captured on it stay valid. Skips (with one warning) a weight pico cannot take."""
    if not wants(weight, is_head):
        return None
    w = weight.detach()
    if w.dtype != torch.bfloat16 or not w.is_cuda or not w.is_contiguous():
        _warn_once(("skip", label), f"{label}: {w.dtype} {tuple(w.shape)} contiguous={w.is_contiguous()}; stock path")
        return None
    load_ext()
    n, k = w.shape
    raw_buf, _raw, _tiles = EXT.encode(w)  # raises unless the coding decodes to w bit for bit
    old = PACKS.get(label)
    if old is not None:
        if (old.n, old.k) != (n, k) or raw_buf.numel() > old.buf.numel():
            raise RuntimeError(f"ailab_q4_pico12: reloaded {label} needs {raw_buf.numel()} bytes, its buffer (captured "
                               f"in CUDA graphs) holds {old.buf.numel()}: restart the server")
        old.buf[: raw_buf.numel()].copy_(raw_buf)
        pack = old
    else:
        buf = torch.empty(raw_buf.numel(), dtype=torch.uint8, device=w.device)
        buf.copy_(raw_buf)
        pack = Pack(buf, n, k, label)
        PACKS[label] = pack
        STATE["bytes"] += buf.numel()
        STATE["raw"] += n * k * 2
        STATE["n"] += 1
    del raw_buf
    DENSE[(w.data_ptr(), n, k)] = pack
    if STATE["n"] in (1, 50, 100, 200, 300):
        logger.info("ailab_q4_pico12: %d weights coded, %.2f GB coded for %.2f GB BF16 (%.3f)", STATE["n"],
                    STATE["bytes"] / 1e9, STATE["raw"] / 1e9, STATE["bytes"] / max(1, STATE["raw"]))
    return pack


def try_gemv(x, weight):
    """x[M, K] @ W^T on the coded weight for 1..16 rows; None when pico does not take the call."""
    if not CFG.levers or weight.dim() != 2:
        return None
    pack = DENSE.get((weight.data_ptr(), weight.shape[0], weight.shape[1]))
    if pack is None or x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[1] != pack.k:
        return None
    m = x.shape[0]
    if not 0 < m <= MAX_ROWS or torch.compiler.is_compiling():
        return None
    if x.stride(1) != 1 or (m > 1 and x.stride(0) != pack.k) or x.data_ptr() % 16:
        x = x.contiguous().clone() if x.data_ptr() % 16 else x.contiguous()
    out = torch.empty((m, pack.n), dtype=torch.bfloat16, device=x.device)
    EXT.gemv(x, pack.buf, pack.n, pack.k, out, pack.mt, CFG.wk, CFG.pdl)
    if pack.n not in STATE["first"]:
        STATE["first"].add(pack.n)
        logger.info("ailab_q4_pico12: first call on [%d x %d] (%d rows, %s)", pack.n, pack.k, m, pack.label)
    return out


configure()
if CFG.levers:
    logger.info("ailab_q4_pico12 armed: levers=%s wk=%d pdl=%d so_dir=%s (pico by Andy Shu, MIT; knapcio's "
                "inkling_pico12 bindings, MIT)", ",".join(CFG.levers), CFG.wk, int(CFG.pdl), CFG.so_dir)
