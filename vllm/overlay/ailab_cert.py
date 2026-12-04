# SPDX-License-Identifier: Apache-2.0
"""ailab_cert (ailab, 4 Dec 2026): certified greedy argmax of Inkling 2 Mini's target LM head in vLLM.

Idea, proof and kernels are knapcio's (inkling_cert overlay, MIT, github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark at
fecdf82be468): on a verify step where every request is greedy, only each row's argmax of the 201,024 logits matters.
A 6-bit copy of the head (358 MB) bounds every logit rigorously; pico's exact coded-head GEMV (Andy Shu, MIT) then
runs only on the 16-row vocab tiles that can hold the argmax, and every other logit is written as -inf. vLLM's stock
softcap (div, tanh, mul in FP32), vocab slice and greedy argmax then return the same token as the full head. The
extension (ailab_cert_ext.so) is knapcio's csrc/cert_ext.cu built unmodified (build_cert.py); the table format and
the screening maths follow his quant.py / cert_math.py. This module is ours: the wiring for vLLM's Inkling image
(vllm/vllm-openai@sha256:c2dc759f..., models/inkling2/nvidia) on top of ailab_pico12.

    AILAB_CERT_HEAD=1 | check      (unset / 0: install() does nothing)
      1      armed steps return pico's exact logits on the candidate tiles and -inf elsewhere
      check  armed steps serve pico's full head; the certified result is built beside it and every live row's
             token is compared (stock softcap, vocab slice, argmax); mismatches are counted (must stay 0)
    AILAB_CERT_SO_DIR     folder with ailab_cert_ext.so (default /opt/ailab-cert)
    AILAB_CERT_LOG_EVERY  cumulative counter line every N armed calls (default 2000; 0 = never)
    AILAB_CERT_DEAD       anchor (default) | off: option B's dead verify rows are screened as their request's last
                          live row, so they add no candidate tiles (their tokens are discarded by B's clamp; the
                          exact pass still runs on the real rows)

A step is armed only by the model runner (make_cert_runner.py adds begin()/end() around the target's
compute_sample_logits in sample()) and only when: it is a spec-decode verify step through the rejection sampler,
no batch sharding, every request has temperature 0, no request needs logits processing (penalties, logit bias, bad
words, min tokens, min_p / top-k / top-p, thinking-budget forcing, custom processors), no logprobs, no grammar, no
sampling masks, no watermark and the default rejection method. The head call then also needs: no embedding bias,
FP32 head, softcap 30, scale 1, no TP, the lm_head pico coded, and 1..16 rows. Everything else runs pico (or stock).

compute_logits runs eagerly in vLLM's V2 runner (outside the CUDA graph), so the arming is a host flag; the device
`on` word the kernels read is constant 1 on the certified path (0 only in the self-test's full-fallback check).
"""

import importlib.machinery
import importlib.util
import os
import sys
import time

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# ---- constants of the format and the bound (knapcio's cert_math.py / quant.py; cert_ext.cu reads exactly this) ----
K = 2304
GROUP = 192
NGROUPS = K // GROUP
STEP = 64
STEPS = K // STEP
QMAX = 31
TILE = 16
MAX_ROWS = 16
C_ACC = (K / 16 * 17 + 32) * 2.0 ** -23
CN = 2.0 * C_ACC
CAP = 30.0
E_SOFTCAP = 2.0 ** -14
TWO_E = 2.0 * E_SOFTCAP
DMAX = 16.0
EXT_NAME = "ailab_cert_ext"
REQUIRE_CUDA = True  # the CPU test turns this off


class Cfg:
    mode = "0"
    so_dir = "/opt/ailab-cert"
    log_every = 2000
    dead = "anchor"


CFG = Cfg()
EXT = None
CERT = None          # the Cert of the current head (rebuilt after every weight load)
STOCK = {}           # "apply_head", "root_hook" -> the callables we wrap (pico's)
STATE = {"installed": False, "prepared": 0, "armed": False, "stepL": None, "n": 0, "rows": 0, "calls": 0,
         "warned": set(), "disabled": None}


def parse_mode(raw):
    v = (raw or "").strip().lower()
    if v in ("", "0", "off", "none", "false", "no"):
        return "0"
    if v in ("1", "on", "true", "yes"):
        return "1"
    if v == "check":
        return "check"
    raise RuntimeError(f"ailab_cert: AILAB_CERT_HEAD={raw!r}: 1, check or 0")


def configure(env=None):
    env = os.environ if env is None else env
    CFG.mode = parse_mode(env.get("AILAB_CERT_HEAD", ""))
    CFG.so_dir = env.get("AILAB_CERT_SO_DIR", "").strip() or "/opt/ailab-cert"
    raw = env.get("AILAB_CERT_LOG_EVERY", "").strip()
    CFG.log_every = max(0, int(raw)) if raw else 2000
    dead = env.get("AILAB_CERT_DEAD", "").strip().lower() or "anchor"
    if dead not in ("anchor", "off"):
        raise RuntimeError(f"ailab_cert: AILAB_CERT_DEAD={dead!r}: anchor or off")
    CFG.dead = dead


def _warn_once(key, msg, *args):
    if key not in STATE["warned"]:
        STATE["warned"].add(key)
        logger.warning(msg, *args)


def load_ext():
    global EXT
    if EXT is not None:
        return EXT
    path = os.path.join(CFG.so_dir, EXT_NAME + ".so")
    if not os.path.isfile(path):
        raise RuntimeError(f"ailab_cert: {path} is missing")
    if EXT_NAME in sys.modules:
        EXT = sys.modules[EXT_NAME]
        return EXT
    loader = importlib.machinery.ExtensionFileLoader(EXT_NAME, path)
    spec = importlib.util.spec_from_file_location(EXT_NAME, path, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    for attr in ("screen", "exact"):
        if not hasattr(mod, attr):
            raise RuntimeError(f"ailab_cert: {path} has no {attr}()")
    sys.modules[EXT_NAME] = mod
    EXT = mod
    return EXT


# ---- the screening copy and its bound tables (format of knapcio's quant.py, MIT; reimplemented here) ------------


def round_up_f32(x64):
    """float64 (>= 0 or inf) -> the smallest fp32 >= x."""
    f = x64.float()
    bump = f.double() < x64
    return torch.where(bump, (f.view(torch.int32) + 1).view(torch.float32), f)


def round_up_f16(x64):
    """float64 (>= 0) -> the smallest fp16 >= x (inf above the fp16 range)."""
    h = x64.half()
    bump = h.double() < x64
    return torch.where(bump, (h.view(torch.int16) + 1).view(torch.float16), h)


def quantize_rows(w):
    """w [r, K] -> (q int8 [r, K] in [-31, 31], sc fp16 [r, NGROUPS] rounded up, D float64 [r, K])."""
    r = w.shape[0]
    w64 = w.double().view(r, NGROUPS, GROUP)
    amax = w64.abs().amax(-1)
    sc = round_up_f16(amax / QMAX)
    s64 = sc.double()
    safe = torch.where(s64 > 0, s64, torch.ones_like(s64))
    q = torch.round(w64 / safe[..., None]).clamp(-QMAX, QMAX)
    q = torch.where(s64[..., None] > 0, q, torch.zeros_like(q))
    d = q * s64[..., None]
    return q.view(r, K).to(torch.int8), sc, d.view(r, K)


def pack6(q):
    """q int8 [V, K] (V % 8 == 0) -> uint8 [V/8 * STEPS * 384]: per (8-row tile, 64-value step), lane l = 4 * row + t
    holds the row's values 16t .. 16t + 15 as u = q + 32: bytes [8l, 8l + 8) the low nibbles, [256 + 4l, + 4) the
    high two bits (nibble word h: slot j = value 2(4h + j), slot j + 4 = value 2(4h + j) + 1; high word: slot p =
    value 2p, slot p + 8 = value 2p + 1)."""
    V = q.shape[0]
    u = (q.to(torch.int32) + 32).view(V // 8, 8, STEPS, 4, 16)
    u = u.permute(0, 2, 1, 3, 4).reshape(V // 8, STEPS, 32, 16)
    lo = u & 0xF
    hi = (u >> 4) & 0x3
    nib = torch.zeros((V // 8, STEPS, 32, 2), dtype=torch.int64, device=q.device)
    for h in range(2):
        for j in range(4):
            p = 4 * h + j
            nib[..., h] |= lo[..., 2 * p].long() << (4 * j)
            nib[..., h] |= lo[..., 2 * p + 1].long() << (16 + 4 * j)
    hw = torch.zeros((V // 8, STEPS, 32), dtype=torch.int64, device=q.device)
    for p in range(8):
        hw |= hi[..., 2 * p].long() << (2 * p)
        hw |= hi[..., 2 * p + 1].long() << (16 + 2 * p)
    nib_b = torch.stack([(nib >> (8 * b)) & 0xFF for b in range(4)], -1).view(V // 8, STEPS, 256)
    hw_b = torch.stack([(hw >> (8 * b)) & 0xFF for b in range(4)], -1).view(V // 8, STEPS, 128)
    return torch.cat([nib_b, hw_b], -1).to(torch.uint8).reshape(-1)


def unpack6(packed, V):
    """Inverse of pack6 by the kernel's extraction rule (tests)."""
    b = packed.view(V // 8, STEPS, 384).long()
    nib = b[..., :256].view(V // 8, STEPS, 32, 2, 4)
    nibw = (nib << (8 * torch.arange(4, device=b.device))).sum(-1)
    hiw = (b[..., 256:].view(V // 8, STEPS, 32, 4) << (8 * torch.arange(4, device=b.device))).sum(-1)
    vals = torch.empty((V // 8, STEPS, 32, 16), dtype=torch.int64, device=b.device)
    for p in range(8):
        w = nibw[..., p // 4]
        lo = (w >> (4 * (p % 4))) & 0x000F000F
        h2 = ((hiw >> (2 * p)) & 0x00030003) << 4
        v = lo | h2
        vals[..., 2 * p] = v & 0xFFFF
        vals[..., 2 * p + 1] = v >> 16
    q = vals - 32
    return q.view(V // 8, STEPS, 8, 4, 16).permute(0, 2, 1, 3, 4).reshape(V, K).to(torch.int8)


@torch.inference_mode()
def build_tables(weight, chunk=4096):
    """weight bf16 [V, K] -> dict(q, sc, rt, nv, eps), on weight.device, `chunk` rows at a time (float64)."""
    V, k = weight.shape
    if k != K or V % TILE or chunk % 8:
        raise RuntimeError(f"ailab_cert: head [{V}, {k}] is not [16n, {K}] (chunk {chunk})")
    dev = weight.device
    packed = torch.empty((V // 8 * STEPS * 384,), dtype=torch.uint8, device=dev)
    sc = torch.empty((NGROUPS, V), dtype=torch.float16, device=dev)
    rt = torch.empty((NGROUPS, V), dtype=torch.float16, device=dev)
    nv = torch.empty((V,), dtype=torch.float32, device=dev)
    err = 0.0
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        w64 = weight[r0:r1].double()
        q, s, d = quantize_rows(weight[r0:r1])
        packed[r0 // 8 * STEPS * 384 : r1 // 8 * STEPS * 384] = pack6(q)
        sc[:, r0:r1] = s.t()
        res = (w64 - d).view(r1 - r0, NGROUPS, GROUP)
        rt[:, r0:r1] = round_up_f16(res.pow(2).sum(-1).sqrt() * (1.0 + 2.0 ** -40)).t()
        nv[r0:r1] = round_up_f32(torch.maximum(w64.norm(dim=1), d.norm(dim=1)) * (1.0 + 2.0 ** -40))
        err += float((res.reshape(r1 - r0, K).norm(dim=1) / w64.norm(dim=1).clamp_min(1e-30)).sum())
    if not (torch.isfinite(rt.float()).all() and torch.isfinite(nv).all() and torch.isfinite(sc.float()).all()):
        raise RuntimeError("ailab_cert: non-finite bound table (head weights out of the fp16 range?)")
    return dict(q=packed, sc=sc.contiguous(), rt=rt.contiguous(), nv=nv, eps=err / V)


# ---- per-call device work -------------------------------------------------------------------------------------


class Cert:
    """Buffers and launches for one head. run(): screen (k_screen, k_rowmax, k_select) on `xs`, then exact (pico's
    coded-head GEMV body) on the masked tiles of `x`. Fixed launches, no host sync, no allocation."""

    def __init__(self, ext, pack, tables, wk, device):
        self.ext, self.pack, self.wk = ext, pack, int(wk)
        self.V = int(pack.n)
        if pack.k != K or self.V % TILE or int(pack.mt) != 2:
            raise RuntimeError(f"ailab_cert: head pack [{pack.n}x{pack.k}] mt={pack.mt} is not [16n x {K}], mt 2")
        self.wptr = pack.wptr
        self.q, self.sc, self.rt, self.nv = tables["q"], tables["sc"], tables["rt"], tables["nv"]
        self.eps = float(tables["eps"])
        self.ncta = self.V // TILE
        f32, i32 = torch.float32, torch.int32
        self.lt = torch.empty((MAX_ROWS, self.ncta), dtype=f32, device=device)
        self.ht = torch.empty((MAX_ROWS, self.ncta), dtype=f32, device=device)
        self.tm = torch.empty((MAX_ROWS,), dtype=f32, device=device)
        self.hm = torch.empty((MAX_ROWS,), dtype=f32, device=device)
        self.on1 = torch.ones((1,), dtype=i32, device=device)
        self.on0 = torch.zeros((1,), dtype=i32, device=device)
        self.flags = torch.zeros((4,), dtype=i32, device=device)
        self.mask = torch.empty((self.ncta,), dtype=torch.uint8, device=device)
        # kernel stats: 0 candidate tiles on certified steps, 1 certified steps, 2 eligible but not certifiable,
        # 4 steps with on = 0; ours: 5 live rows checked, 6 token mismatches (check mode), 7 check steps
        self.stats = torch.zeros((8,), dtype=torch.int64, device=device)
        self._empty = torch.empty((0,), dtype=f32, device=device)

    @property
    def screen_bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.q, self.sc, self.rt, self.nv))

    def run(self, xs, x, out, v_real, on=None):
        on = self.on1 if on is None else on
        e = self._empty
        self.ext.screen(xs, self.q, self.sc, self.rt, self.nv, self.V, int(v_real), CN, self.lt, self.ht, self.tm,
                        self.hm, on, self.flags, self.mask, self.stats, CAP, TWO_E, DMAX, e, e)
        self.ext.exact(x, self.pack.buf, self.V, K, self.mask, out, self.wk, self.flags)
        return out


def _pico():
    mod = sys.modules.get(__name__.rsplit(".", 1)[0] + ".ailab_pico12")
    if mod is None:
        raise RuntimeError("ailab_cert: ailab_pico12 is not imported")
    return mod


def softcap_stock(logits):
    """vLLM's LogitsProcessor.forward softcap, op for op (FP32): x / cap, tanh, * cap."""
    return torch.tanh(logits / CAP) * CAP


# ---- arming (called from the model runner's sample()) ------------------------------------------------------------


def eligible(runner, input_batch, grammar_output):
    """Host-side check, no device sync. Returns None if the step may be certified, else a short reason."""
    n = input_batch.num_reqs
    if n == 0 or input_batch.num_draft_tokens <= 0:
        return "not a verify step"
    rs = runner.rejection_sampler
    sp = runner.sampler
    if rs is None or sp is None:
        return "no rejection sampler"
    if getattr(runner, "batch_sharder", None) is not None:
        return "batch-sharded sampling"
    if grammar_output is not None:
        return "grammar"
    if (rs.watermark_key is not None or rs.synthetic_conditional_rates is not None or rs.use_block_verification
            or rs.fly_window_size or rs.enable_adaptive_verification):
        return "non-default rejection sampling"
    if sp.return_sampling_mask or getattr(sp, "trace_replay_state", None) is not None:
        return "sampling mask or trace replay"
    idx = input_batch.idx_mapping_np[:n]
    if not np.all(sp.sampling_states.temperature.np[idx] == 0.0):
        return "a sampled request"
    if np.any(sp.needs_logits_processing[idx]):
        return "logits processing"
    if sp.get_logprobs_dims(idx) is not None:
        return "logprobs"
    return None


def begin(runner, input_batch, grammar_output, bstate=None):
    STATE["armed"] = False
    STATE["stepL"] = None
    if CERT is None or CFG.mode == "0" or STATE["disabled"]:
        return
    try:
        why = eligible(runner, input_batch, grammar_output)
    except AttributeError as exc:  # an image change moved a field: stop certifying, keep serving
        STATE["disabled"] = repr(exc)
        logger.warning("ailab_cert: disabled, the runner lacks a field the eligibility check reads: %r", exc)
        return
    if why is not None:
        return
    STATE["armed"] = True
    if (CFG.dead == "anchor" and bstate is not None and bstate.get("active") and bstate.get("id") == id(input_batch)
            and bstate.get("stepL") is not None):
        n = input_batch.num_reqs
        STATE["stepL"] = bstate["stepL"][:n]
        STATE["n"] = n


def end():
    STATE["armed"] = False
    STATE["stepL"] = None


def screen_rows(m, device):
    """(index [m] for the screen's rows, live mask [m] or None). Dead rows of option B take their request's last live
    row; live rows map to themselves. Identity when B is not active this step or the layout is not n x (K+1)."""
    step_l = STATE["stepL"]
    n = STATE["n"]
    if step_l is None or n <= 0 or m % n:
        return None, None
    r = m // n
    if r < 2:
        return None, None
    ar = torch.arange(r, dtype=torch.int32, device=device).unsqueeze(0)
    last = (step_l.to(torch.int32).clamp(1, r) - 1).unsqueeze(1)
    col = torch.minimum(ar, last)
    base = (torch.arange(n, dtype=torch.int32, device=device) * r).unsqueeze(1)
    idx = (base + col).reshape(-1).long()
    live = (ar < last + 1).reshape(-1)
    return idx, live


# ---- the head wrapper -------------------------------------------------------------------------------------------


def _log_counters():
    s = CERT.stats.tolist()
    cert_steps = s[1]
    tiles = (s[0] / cert_steps) if cert_steps else 0.0
    logger.info("ailab_cert counters (mode %s, cumulative): armed calls %d, certified %d, not certifiable %d, on=0 %d, "
                "mean candidate tiles %.1f of %d; check: steps %d, live rows %d, mismatches %d",
                CFG.mode, STATE["calls"], cert_steps, s[2], s[4], tiles, CERT.ncta, s[7], s[5], s[6])


def _apply_head(self, lm_head, hidden_states, embedding_bias):
    """Inkling2LogitsProcessor._apply_head: the certified head on armed calls it can take, pico (or stock) else."""
    if STATE["armed"] and CERT is not None:
        out = _certified(self, lm_head, hidden_states, embedding_bias)
        if out is not None:
            return out
    return STOCK["apply_head"](self, lm_head, hidden_states, embedding_bias)


def _certified(proc, lm_head, hidden_states, embedding_bias):
    if (embedding_bias is not None or proc.head_dtype != torch.float32 or proc.soft_cap != CAP
            or getattr(proc, "scale", 1.0) != 1.0 or getattr(lm_head, "tp_size", 1) != 1):
        _warn_once("proc", "ailab_cert: an armed call the certified head does not take (bias / dtype / softcap / "
                   "scale / TP); serving pico")
        return None
    w = lm_head.weight
    if not isinstance(w, torch.Tensor) or w.data_ptr() != CERT.wptr or tuple(w.shape) != (CERT.V, K):
        _warn_once("weight", "ailab_cert: armed call on a head that is not the certified one; serving pico")
        return None
    pico = _pico()
    if not pico.x_ok(hidden_states, K):
        return None
    v_real = int(proc.org_vocab_size)
    if not 0 < v_real <= CERT.V:
        return None
    lead = hidden_states.shape[:-1]
    x2 = pico.as_rows(hidden_states, K)
    m = x2.shape[0]
    idx, live = (None, None) if CFG.dead == "off" else screen_rows(m, x2.device)
    xs = x2 if idx is None else x2.index_select(0, idx)
    out = torch.empty((m, CERT.V), dtype=torch.float32, device=x2.device)
    STATE["calls"] += 1
    if CFG.mode == "1":
        CERT.run(xs, x2, out, v_real)
    else:  # check: serve pico's full head, compare the certified tokens of live rows
        c = torch.empty_like(out)
        CERT.run(xs, x2, c, v_real)
        pico.EXT.gemv(x2, CERT.pack.buf, CERT.V, K, out, CERT.pack.mt, pico.CFG.wk, pico.CFG.pdl)
        a = softcap_stock(c[:, :v_real]).argmax(-1)
        b = softcap_stock(out[:, :v_real]).argmax(-1)
        bad = a != b
        rows = torch.full((1,), m, dtype=torch.int64, device=x2.device)
        if live is not None:
            bad = bad & live
            rows = live.sum().view(1).to(torch.int64)
        cert_step = CERT.flags[2:3].to(torch.int64)
        CERT.stats[5:6].add_(rows * cert_step)
        CERT.stats[6:7].add_(bad.sum().view(1).to(torch.int64) * cert_step)
        CERT.stats[7:8].add_(cert_step)
    if CFG.log_every and STATE["calls"] % CFG.log_every == 0:
        _log_counters()
    return out.view(*lead, CERT.V)


# ---- load-time: tables + self-test --------------------------------------------------------------------------------


@torch.inference_mode()
def self_test(cert, weight, v_real, wk, pdl):
    """At load, on real head weights: (a) on = 0 gives pico's full head bit for bit; (b) on = 1 gives pico's bits on
    the computed tiles and -inf elsewhere; (c) the certified token equals the full head's (stock softcap, slice,
    argmax) on peaked, random and near-tie rows at 8 and 16 rows. Any failure fails the load."""
    pico = _pico()
    dev = weight.device
    g = torch.Generator(device=dev)
    g.manual_seed(20261204)
    stats0 = cert.stats.clone()
    checked = 0
    # real rows (knapcio): head rows of norm ~1, ||x|| ~ 223, top logit ~ 50, gap to the second ~ 14
    def unit(r):
        return r / r.norm(dim=1, keepdim=True).clamp_min(1e-6)

    for m in (8, 16):
        ids = torch.randint(0, v_real, (m,), generator=g, device=dev)
        peaked = unit(weight[ids].float()) * 55.0 + torch.randn((m, K), generator=g, device=dev) * 4.44
        rand = torch.randn((m, K), generator=g, device=dev) * 4.6
        a = torch.randint(0, v_real, (m,), generator=g, device=dev)
        b = torch.randint(0, v_real, (m,), generator=g, device=dev)
        tie = unit(weight[a].float() + weight[b].float()) * 70.0 + torch.randn((m, K), generator=g, device=dev) * 4.3
        for name, xf in (("peaked", peaked), ("random", rand), ("near-tie", tie)):
            x = xf.to(torch.bfloat16).contiguous()
            full = torch.empty((m, cert.V), dtype=torch.float32, device=dev)
            pico.EXT.gemv(x, cert.pack.buf, cert.V, K, full, cert.pack.mt, wk, pdl)
            off = torch.empty_like(full)
            cert.run(x, x, off, v_real, on=cert.on0)
            if not torch.equal(off, full):
                raise RuntimeError(f"ailab_cert self-test: on=0 differs from pico's full head ({name}, {m} rows)")
            c = torch.empty_like(full)
            cert.run(x, x, c, v_real)
            cols = cert.mask.bool().repeat_interleave(TILE)
            if not torch.equal(c[:, cols], full[:, cols]):
                raise RuntimeError(f"ailab_cert self-test: computed tiles differ from pico ({name}, {m} rows)")
            if not torch.isneginf(c[:, ~cols]).all():
                raise RuntimeError(f"ailab_cert self-test: an uncomputed logit is not -inf ({name}, {m} rows)")
            ta = softcap_stock(c[:, :v_real]).argmax(-1)
            tb = softcap_stock(full[:, :v_real]).argmax(-1)
            if not torch.equal(ta, tb):
                raise RuntimeError(f"ailab_cert self-test: certified token differs ({name}, {m} rows)")
            checked += m
    s = (cert.stats - stats0).tolist()
    cert.stats.copy_(stats0)
    return checked, s


def prepare(model):
    """After pico coded the head (every load and reload): tables, buffers, self-test. Any failure fails the load."""
    global CERT
    t0 = time.monotonic()
    ext = load_ext()
    pico = _pico()
    w = getattr(getattr(model, "lm_head", None), "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 2 or w.dtype != torch.bfloat16:
        raise RuntimeError(f"ailab_cert: lm_head weight is {type(w).__name__}, not a BF16 matrix")
    pack = pico.HEAD.get(w.data_ptr())
    if pack is None:
        raise RuntimeError("ailab_cert: pico did not code the lm_head (AILAB_PICO12 needs lmhead)")
    proc = getattr(model, "logits_processor", None)
    v_real = int(getattr(proc, "org_vocab_size", 0))
    if getattr(proc, "soft_cap", None) != CAP or not 0 < v_real <= w.shape[0]:
        raise RuntimeError(f"ailab_cert: logits processor softcap {getattr(proc, 'soft_cap', None)} / vocab {v_real} "
                           f"not the certified 30.0 / <= {w.shape[0]}")
    tables = build_tables(w)
    CERT = None
    cert = Cert(ext, pack, tables, pico.CFG.wk, w.device)
    checked, s = self_test(cert, w, v_real, pico.CFG.wk, pico.CFG.pdl)
    CERT = cert
    if REQUIRE_CUDA:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    STATE["prepared"] += 1
    logger.info("ailab_cert active (mode %s, dead rows %s): 6-bit screen %.1f MB, mean rel. error %.4f; head [%dx%d], "
                "real vocab %d; self-test %d rows OK (certified %d, not certifiable %d, mean tiles %.1f); %.1f s; "
                "load #%d (knapcio's inkling_cert, MIT; pico by Andy Shu, MIT)", CFG.mode, CFG.dead,
                cert.screen_bytes / 1e6, cert.eps, cert.V, K, v_real, checked, s[1], s[2],
                (s[0] / s[1]) if s[1] else 0.0, time.monotonic() - t0, STATE["prepared"])


def _root_hook(self):
    inner = STOCK.get("root_hook")
    if inner is not None:
        inner(self)  # pico's hook: the stock post-load hook, then pico codes the weights
    try:
        prepare(self)
    except Exception as exc:
        raise RuntimeError(f"ailab_cert: preparing the certified head failed: {exc!r}") from exc


def install(model_module):
    """Called at the end of models/inkling2/nvidia/model.py, after ailab_pico12.install() (make_cert_model.py).
    No-op unless AILAB_CERT_HEAD is 1 or check. Wraps pico's _apply_head and post-load hook."""
    if STATE["installed"]:
        return CFG.mode
    configure()
    STATE["installed"] = True
    if CFG.mode == "0":
        return CFG.mode
    pico = _pico()
    if "lmhead" not in tuple(pico.CFG.levers):
        raise RuntimeError("ailab_cert: AILAB_CERT_HEAD needs AILAB_PICO12 with lmhead")
    lp = model_module.Inkling2LogitsProcessor
    if "apply_head" not in STOCK:
        STOCK["apply_head"] = lp._apply_head
        lp._apply_head = _apply_head
    root = model_module.Inkling2ForConditionalGeneration
    if "root_hook" not in STOCK:
        STOCK["root_hook"] = getattr(root, "process_weights_after_loading", None)
        root.process_weights_after_loading = _root_hook
    logger.info("ailab_cert armed: mode %s, dead rows %s, log every %d (knapcio's inkling_cert, MIT; pico by Andy "
                "Shu, MIT)", CFG.mode, CFG.dead, CFG.log_every)
    return CFG.mode
