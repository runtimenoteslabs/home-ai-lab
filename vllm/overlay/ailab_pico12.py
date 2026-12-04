# SPDX-License-Identifier: Apache-2.0
"""ailab_pico12 (ailab, 4 Dec 2026): Inkling 2 Mini's small-batch BF16 projections on exactly coded 12-bit weights.

Idea and kernels are not ours: pico by Andy Shu (MIT) codes a BF16 matrix in tiles of 8 rows x 32 values (sign +
mantissa bytes kept, exponents as 4-bit offsets from the tile minimum; tiles spanning more than 16 exponents stay raw),
about 0.76 of the BF16 bytes on Inkling's weights, and its GEMV decodes that to the same BF16 bits on the fly. knapcio
packaged it for SGLang's Inkling (inkling_pico12 overlay, MIT, github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark at
fecdf82be468); the two extensions here are built from those sources unmodified (build_pico12.py). This module is ours:
the wiring for vLLM's Inkling image (vllm/vllm-openai@sha256:c2dc759f..., models/inkling2/nvidia).

    AILAB_PICO12=dense,lmhead     (unset / empty / 0: install() does nothing, every call is stock)
      dense    Inkling2Attention.qkvr (the shared-source call over all rows, and the full layers' q / k / v row ranges)
               and .wo_ud, at 1..16 rows: attention.linear is replaced by a wrapper that falls back to the stock
               function for anything it does not take
      lmhead   the target's FP32-logit LM head (Inkling2LogitsProcessor._apply_head) at 1..16 rows
    AILAB_PICO12_SO_DIR   folder with ailab_pico12_ext.so and ailab_pico12_range_ext.so (default /opt/ailab-pico12)
    AILAB_PICO12_WK       warps along K per CTA, 1..16 (default 16, pico's probe setting); same bits for any value
    AILAB_PICO12_PDL      0 (default) plain launches; 1 programmatic dependent launch (same bits)
    AILAB_PICO12_RANGES   1 (default): the full layers' three row-range calls go to pico's range kernel; 0: stock

Exactness: every coded weight decodes to the BF16 original bit for bit (checked at load by pico's bf16x_check, and
the load fails otherwise). pico accumulates in FP32 on the tensor cores and rounds once, like the stock Triton GEMV,
but in a different summation order, so outputs can differ in the last bits and greedy text can change at near-ties.

The packs are made after every weight (re)load by Inkling2ForConditionalGeneration.process_weights_after_loading
(finalize_model_weights runs it last, after every submodule). A reload re-codes into the same buffers, so CUDA graphs
captured on them stay valid. The BF16 originals stay: prefill, more than 16 rows and every other reader use them.
Per-call work allocates with torch.empty (the graph pool under capture), launches on the current stream and never
syncs, so the calls are captured into CUDA graphs like the stock ones.
"""

import importlib.machinery
import importlib.util
import os
import sys
import time

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MAX_ROWS = 16  # pico's dsk::kMaxRows
LEVERS = ("dense", "lmhead")
EXT_NAMES = ("ailab_pico12_ext", "ailab_pico12_range_ext")


class Cfg:
    levers: tuple = ()
    so_dir = "/opt/ailab-pico12"
    wk = 16
    pdl = False
    ranges = True


CFG = Cfg()
EXT = None
RANGE_EXT = None
STOCK = {}  # "linear", "apply_head", "root_hook" -> the stock callables (None for a missing root hook)
PACKS = {}  # label -> Pack (kept across reloads)
DENSE = {}  # (weight data_ptr, rows, cols) -> Entry
HEAD = {}  # lm_head weight data_ptr -> Pack
STATE = {"installed": False, "prepared": 0, "first": set(), "warned": set()}
REQUIRE_CUDA = True  # the CPU unit test turns this off and installs stand-in extensions


def parse_levers(raw):
    items = [x.strip().lower() for x in (raw or "").split(",") if x.strip()]
    if not items or any(x in ("0", "off", "none", "no", "false") for x in items):
        if len(items) > 1:
            raise RuntimeError(f"ailab_pico12: AILAB_PICO12={raw!r} mixes 'off' with levers")
        return ()
    out = []
    for x in items:
        if x == "all":
            out.extend(LEVERS)
        elif x in LEVERS:
            out.append(x)
        else:
            raise RuntimeError(f"ailab_pico12: unknown AILAB_PICO12 entry {x!r} (known: {', '.join(LEVERS)}, all)")
    return tuple(dict.fromkeys(out))


def _int_env(name, default, lo, hi):
    raw = os.environ.get(name, "").strip()
    try:
        v = int(raw) if raw else default
    except ValueError as exc:
        raise RuntimeError(f"ailab_pico12: {name}={raw!r} is not an integer") from exc
    if not lo <= v <= hi:
        raise RuntimeError(f"ailab_pico12: {name}={v} not in [{lo}, {hi}]")
    return v


def configure(levers=None, so_dir=None, wk=None, pdl=None, ranges=None):
    """Settings from the environment, overridable by arguments (the GPU check uses the arguments)."""
    CFG.levers = parse_levers(os.environ.get("AILAB_PICO12", "")) if levers is None else tuple(levers)
    CFG.so_dir = so_dir or os.environ.get("AILAB_PICO12_SO_DIR", "").strip() or "/opt/ailab-pico12"
    CFG.wk = _int_env("AILAB_PICO12_WK", 16, 1, 16) if wk is None else int(wk)
    CFG.pdl = bool(_int_env("AILAB_PICO12_PDL", 0, 0, 1)) if pdl is None else bool(pdl)
    CFG.ranges = bool(_int_env("AILAB_PICO12_RANGES", 1, 0, 1)) if ranges is None else bool(ranges)
    return CFG


def describe():
    return (f"levers={','.join(CFG.levers) or 'none'} wk={CFG.wk} pdl={int(CFG.pdl)} ranges={int(CFG.ranges)} "
            f"so_dir={CFG.so_dir}")


# ---- extensions -----------------------------------------------------------------------------------------------


def _load_so(name):
    path = os.path.join(CFG.so_dir, name + ".so")
    if not os.path.isfile(path):
        raise RuntimeError(f"ailab_pico12: {path} is missing")
    if name in sys.modules:
        return sys.modules[name]
    loader = importlib.machinery.ExtensionFileLoader(name, path)
    spec = importlib.util.spec_from_file_location(name, path, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    sys.modules[name] = mod
    return mod


def load_exts():
    global EXT, RANGE_EXT
    if EXT is None:
        EXT = _load_so(EXT_NAMES[0])
    if RANGE_EXT is None and CFG.ranges:
        RANGE_EXT = _load_so(EXT_NAMES[1])
    return EXT, RANGE_EXT


# ---- packs ----------------------------------------------------------------------------------------------------


def choose_mt(n):
    """n-tiles of 8 rows per warp: 2 when N allows (wo_ud, head), else 1 (qkvr's 8600 rows)."""
    return 2 if n % 16 == 0 else 1


def shape_reason(n, k, wk=None):
    wk = CFG.wk if wk is None else wk
    if n % 8:
        return f"N={n} not a multiple of 8"
    if k % 32:
        return f"K={k} not a multiple of 32"
    if k // 32 < wk:
        return f"K={k} has fewer than wk={wk} steps of 32"
    if n >= 2**31 or (n // 8) * (k // 32) >= 2**31:
        return f"[{n}, {k}] too large"
    return None


class Pack:
    __slots__ = ("buf", "n", "k", "mt", "raw_tiles", "tiles", "wptr", "label")

    def __init__(self, buf, n, k, raw_tiles, tiles, wptr, label):
        self.buf, self.n, self.k, self.mt = buf, n, k, choose_mt(n)
        self.raw_tiles, self.tiles, self.wptr, self.label = raw_tiles, tiles, wptr, label

    @property
    def nbytes(self):
        return self.buf.numel()

    @property
    def raw_bytes(self):
        return self.n * self.k * 2


class Entry:
    """One registered call shape: the pack, and for a range call the output rows [lo, hi) of the packed matrix."""

    __slots__ = ("pack", "kind", "lo", "hi", "mt")

    def __init__(self, pack, kind, lo, hi):
        self.pack, self.kind, self.lo, self.hi = pack, kind, lo, hi
        self.mt = pack.mt if kind == "full" or (lo % (8 * pack.mt) == 0 and hi % (8 * pack.mt) == 0) else 1


def encode(weight, label):
    """Code a contiguous [N, K] BF16 weight into a torch-owned buffer (counted as model memory). On a reload of the
    same label the new coding is written into the existing buffer, so CUDA graphs captured on it stay valid."""
    w = weight.detach()
    if w.dtype != torch.bfloat16 or w.dim() != 2 or (REQUIRE_CUDA and not w.is_cuda):
        raise RuntimeError(f"ailab_pico12: {label} is {w.dtype} {tuple(w.shape)} on {w.device}, not a CUDA BF16 matrix")
    n, k = w.shape
    why = shape_reason(n, k)
    if why is not None:
        raise RuntimeError(f"ailab_pico12: {label}: {why}")
    if not w.is_contiguous():
        raise RuntimeError(f"ailab_pico12: {label} is not contiguous")
    raw_buf, raw, tiles = EXT.encode(w)  # fails unless the coding decodes to w bit for bit (bf16x_check)
    old = PACKS.get(label)
    if old is not None:
        if (old.n, old.k) != (n, k) or raw_buf.numel() > old.buf.numel():
            raise RuntimeError(f"ailab_pico12: reloaded {label} codes to {raw_buf.numel()} bytes, its buffer (captured "
                               f"in CUDA graphs) holds {old.buf.numel()}: restart the server")
        old.buf[: raw_buf.numel()].copy_(raw_buf)
        old.raw_tiles, old.tiles, old.wptr = int(raw), int(tiles), w.data_ptr()
        return old
    buf = torch.empty(raw_buf.numel(), dtype=torch.uint8, device=w.device)
    buf.copy_(raw_buf)
    del raw_buf  # pico's cudaMalloc'd copy is freed here
    pack = Pack(buf, n, k, int(raw), int(tiles), w.data_ptr(), label)
    PACKS[label] = pack
    return pack


def register_full(weight, label):
    pack = encode(weight, label)
    DENSE[(weight.data_ptr(), pack.n, pack.k)] = Entry(pack, "full", 0, pack.n)
    return pack


def register_qkvr(weight, split_sizes, q_side_splits, label):
    """The shared-source call (all rows) plus the full layers' three row slices, exactly as Inkling2Attention._project
    slices the weight: [0, sum(q_side_splits)), [q_side, q_side + kv), [q_side + kv, q_side + 2 kv). Returns
    (pack, number of range entries)."""
    pack = register_full(weight, label)
    n_ranges = 0
    if CFG.ranges:
        q_side, kv = sum(split_sizes[:4]), split_sizes[4]
        k_end = q_side + kv
        esz = weight.element_size()
        for lo, hi in ((0, sum(q_side_splits)), (q_side, k_end), (k_end, k_end + kv)):
            if lo % 8 or hi % 8 or not 0 <= lo < hi <= pack.n or (lo, hi) == (0, pack.n):
                _warn_once(("range", label, lo, hi), f"{label}: rows [{lo}, {hi}) not a pico range; stock for it")
                continue
            DENSE[(weight.data_ptr() + lo * pack.k * esz, hi - lo, pack.k)] = Entry(pack, "range", lo, hi)
            n_ranges += 1
    return pack, n_ranges


def register_head(weight):
    pack = encode(weight, "lm_head")
    HEAD.clear()
    HEAD[weight.data_ptr()] = pack
    return pack


# ---- per-call paths -------------------------------------------------------------------------------------------


def _warn_once(key, msg):
    if key not in STATE["warned"]:
        STATE["warned"].add(key)
        logger.warning("ailab_pico12: %s", msg)


def _first(kind, m, entry):
    if kind not in STATE["first"]:
        STATE["first"].add(kind)
        logger.info("ailab_pico12: first %s call (%d rows, %s [%d, %d) of %d)", kind, m, entry.pack.label,
                    entry.lo, entry.hi, entry.pack.n)


def rows_of(x):
    return x.numel() // x.shape[-1] if x.dim() >= 1 and x.shape[-1] else 0


def x_ok(x, k):
    return (
        (x.is_cuda or not REQUIRE_CUDA)
        and x.dtype == torch.bfloat16
        and x.dim() >= 2
        and x.shape[-1] == k
        and x.stride(-1) == 1
        and not x.requires_grad
        and 0 < rows_of(x) <= MAX_ROWS
        and not torch.compiler.is_compiling()
    )


def as_rows(x, k):
    """x[..., K] as [M, K] with contiguous, 16-byte aligned rows (a copy only when x is not)."""
    x2 = x.reshape(-1, k)
    if x2.stride(-1) != 1 or (x2.shape[0] > 1 and x2.stride(0) != k):
        x2 = x2.contiguous()
    if x2.data_ptr() % 16:
        x2 = x2.clone()
    return x2


def dense_call(x, entry):
    """BF16 x[..., K] @ W[lo:hi]^T on the coded weight, as a contiguous [..., hi - lo] tensor (the stock layout)."""
    pack = entry.pack
    lead = x.shape[:-1]
    x2 = as_rows(x, pack.k)
    m = x2.shape[0]
    out = torch.empty((m, pack.n), dtype=torch.bfloat16, device=x.device)
    if entry.kind == "full":
        EXT.gemv(x2, pack.buf, pack.n, pack.k, out, pack.mt, CFG.wk, CFG.pdl)
        _first("dense-full", m, entry)
        return out.view(*lead, pack.n)
    # the range kernel writes columns [lo, hi) of a full-width [M, N] output; the rest of `out` is never read
    RANGE_EXT.gemv_range(x2, pack.buf, pack.n, pack.k, out, pack.raw_tiles, entry.mt, CFG.wk, CFG.pdl,
                         entry.lo, entry.hi, True)
    _first("dense-range", m, entry)
    return out[:, entry.lo : entry.hi].contiguous().view(*lead, entry.hi - entry.lo)


def linear(x, weight, out=None):
    """Drop-in for attention.linear (ops/linear.py): pico for registered weights at 1..16 rows, stock otherwise."""
    if out is None and weight.dim() == 2 and weight.dtype == torch.bfloat16 and weight.stride(-1) == 1:
        entry = DENSE.get((weight.data_ptr(), weight.shape[0], weight.shape[1]))
        if entry is not None and weight.stride(0) == entry.pack.k and x_ok(x, entry.pack.k):
            if entry.kind == "full" or RANGE_EXT is not None:
                return dense_call(x, entry)
    return STOCK["linear"](x, weight, out)


def head_logits(weight, hidden_states):
    """FP32 logits on the coded head, or None if the call is not one pico takes."""
    pack = HEAD.get(weight.data_ptr()) if isinstance(weight, torch.Tensor) and weight.dim() == 2 else None
    if pack is None or tuple(weight.shape) != (pack.n, pack.k) or not x_ok(hidden_states, pack.k):
        return None
    lead = hidden_states.shape[:-1]
    x2 = as_rows(hidden_states, pack.k)
    out = torch.empty((x2.shape[0], pack.n), dtype=torch.float32, device=hidden_states.device)
    EXT.gemv(x2, pack.buf, pack.n, pack.k, out, pack.mt, CFG.wk, CFG.pdl)
    if "head" not in STATE["first"]:
        STATE["first"].add("head")
        logger.info("ailab_pico12: first head call (%d rows, [%d x %d], fp32 out)", x2.shape[0], pack.n, pack.k)
    return out.view(*lead, pack.n)


def _apply_head(self, lm_head, hidden_states, embedding_bias):
    """Inkling2LogitsProcessor._apply_head with the coded head where the stock path would run its low-M GEMV."""
    if HEAD and embedding_bias is None and self.head_dtype == torch.float32:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

        if isinstance(lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)):
            logits = head_logits(lm_head.weight, hidden_states)
            if logits is not None:
                return logits
    return STOCK["apply_head"](self, lm_head, hidden_states, embedding_bias)


# ---- load-time hook -------------------------------------------------------------------------------------------


def _mb(n):
    return f"{n / 1e6:.1f} MB"


def prepare(model):
    """Code the target's weights (after every load and reload). Any failure fails the load."""
    t0 = time.monotonic()
    load_exts()
    t_ext = time.monotonic() - t0
    cap = torch.cuda.get_device_capability() if REQUIRE_CUDA else (12, 1)
    if tuple(cap) != (12, 1):
        raise RuntimeError(f"ailab_pico12: built for sm_121a, this GPU is sm_{cap[0]}{cap[1]}")
    total = raw = 0
    parts = []
    if "dense" in CFG.levers:
        from .. import attention as attn_mod

        cls = attn_mod.Inkling2Attention
        DENSE.clear()  # a reload may move weights: drop every old key before registering again
        q = q_bytes = q_raw = wo = wo_bytes = wo_raw = n_ranges = 0
        raw_tiles = tiles = 0
        for name, mod in model.named_modules():
            if not isinstance(mod, cls):
                continue
            for lin in (mod.qkvr, mod.wo_ud):
                if getattr(lin, "bias", None) is not None:
                    raise RuntimeError(f"ailab_pico12: {name} has a bias")
            pack, nr = register_qkvr(mod.qkvr.weight, mod.split_sizes, mod.q_side_splits, f"{name}.qkvr")
            q, q_bytes, q_raw, n_ranges = q + 1, q_bytes + pack.nbytes, q_raw + pack.raw_bytes, n_ranges + nr
            raw_tiles, tiles = raw_tiles + pack.raw_tiles, tiles + pack.tiles
            pack = register_full(mod.wo_ud.weight, f"{name}.wo_ud")
            wo, wo_bytes, wo_raw = wo + 1, wo_bytes + pack.nbytes, wo_raw + pack.raw_bytes
            raw_tiles, tiles = raw_tiles + pack.raw_tiles, tiles + pack.tiles
        if q == 0:
            raise RuntimeError("ailab_pico12: dense is on but the model has no Inkling2Attention")
        logger.info("ailab_pico12: packed qkvr x%d (%d range entries for the full layers): %s coded, %s BF16 kept",
                    q, n_ranges, _mb(q_bytes), _mb(q_raw))
        logger.info("ailab_pico12: packed wo_ud x%d: %s coded, %s BF16 kept", wo, _mb(wo_bytes), _mb(wo_raw))
        total, raw = total + q_bytes + wo_bytes, raw + q_raw + wo_raw
        parts.append(f"dense qkvr x{q} (+{n_ranges} ranges) wo_ud x{wo}, raw tiles {raw_tiles}/{tiles}")
    if "lmhead" in CFG.levers:
        w = getattr(getattr(model, "lm_head", None), "weight", None)
        if not isinstance(w, torch.Tensor) or w.dim() != 2 or w.dtype != torch.bfloat16:
            raise RuntimeError(f"ailab_pico12: lm_head weight is {type(w).__name__}, not a BF16 matrix")
        pack = register_head(w)
        logger.info("ailab_pico12: packed lm_head [%dx%d]: %s coded, %s BF16 kept, raw tiles %d/%d",
                    pack.n, pack.k, _mb(pack.nbytes), _mb(pack.raw_bytes), pack.raw_tiles, pack.tiles)
        total, raw = total + pack.nbytes, raw + pack.raw_bytes
        parts.append(f"lm_head [{pack.n}x{pack.k}]")
    if REQUIRE_CUDA:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    STATE["prepared"] += 1
    logger.info("ailab_pico12 active: %s; %s extra beside %s of BF16 originals (kept); %s; ext load %.1f s, "
                "encode %.1f s; load #%d", "; ".join(parts), _mb(total), _mb(raw), describe(), t_ext,
                time.monotonic() - t0 - t_ext, STATE["prepared"])


def _root_hook(self):
    stock = STOCK.get("root_hook")
    if stock is not None:
        stock(self)
    try:
        prepare(self)
    except Exception as exc:
        raise RuntimeError(f"ailab_pico12: preparing the coded weights failed: {exc!r}") from exc


def install(model_module):
    """Called at the end of models/inkling2/nvidia/model.py (appended by make_pico12.py). No-op unless AILAB_PICO12
    names a lever. Patches attention.linear, Inkling2LogitsProcessor._apply_head and the root model's post-load hook;
    the extensions load and the weights are coded only when the weights finish loading."""
    if STATE["installed"]:
        return CFG.levers
    configure()
    STATE["installed"] = True
    if not CFG.levers:
        return ()
    from .. import attention as attn_mod

    if "dense" in CFG.levers and getattr(attn_mod.linear, "__module__", "") != __name__:
        STOCK["linear"] = attn_mod.linear
        attn_mod.linear = linear
    lp = model_module.Inkling2LogitsProcessor
    if "lmhead" in CFG.levers and "apply_head" not in STOCK:
        STOCK["apply_head"] = lp._apply_head
        lp._apply_head = _apply_head
    root = model_module.Inkling2ForConditionalGeneration
    if "root_hook" not in STOCK:
        STOCK["root_hook"] = getattr(root, "process_weights_after_loading", None)
        root.process_weights_after_loading = _root_hook
    logger.info("ailab_pico12 armed: %s (pico by Andy Shu, MIT; knapcio's inkling_pico12 packaging, MIT)", describe())
    return CFG.levers
