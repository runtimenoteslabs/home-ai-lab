"""Qwen 4 port (5 Dec 2026) of make_b_policy_runner.py (our Inkling recipe, home-ai-lab vllm/overlay): build
v1/worker/gpu/model_runner.py with adaptive verify width from the qwen4 image's file (sha 52284254...). Changes from the
Inkling builder: the stock hash, and K comes from AILAB_B_K (default 4: this image's QSA ring allows at most 4 speculative
tokens) instead of a fixed 7. The image's own enable_adaptive_verification is refused for Qwen 4 (PleShortConvAttentionBackend
cannot take trimmed query lengths); this policy never changes query lengths, it marks rows as MoE padding.
Enabled by AILAB_B=1; off otherwise (then the file behaves as stock).
Per step, for a batch where every request is a decode with K drafts (K + 1 scheduled tokens):
  hook a (end of prepare_inputs): each request's live-row count L (1..K+1, from hook c of the previous step) is gathered
          by request slot into a per-step buffer, and its verify rows L..K are OR-ed into is_padding, so the MoE
          routes them to no expert (VLLM_MOE_SKIP_PADDING, default on) and reads no expert weights for them.
          Other batches (prefill in the batch, fewer drafts) are left as they are: no rows marked, no clamp.
  hook b (sample_tokens, right after sample()): num_sampled is clamped to the step's L in place and num_rejected raised
          by the same amount (post_update, AsyncOutput and the drafter read these tensors). Exact by causality: rows
          0..L-1 never attend to later rows, and the standard rejection sampler decides left to right. Asserts that the
          step's InputBatch is the one hook a marked (vLLM's single execute_model_state slot already forces
          execute_model(s) -> sample_tokens(s) -> execute_model(s+1)).
  hook c (sample_tokens, right after propose()): from the new drafts, q_i = the drafted token's probability under the
          DFlash2 walk's realized top-16 scores (softmax at the request's temperature; the argmax's for T=0),
          survival s_i = prod_{j<=i} q_j, L = 1 + #leading positions with s_i >= theta (theta = AILAB_B_THETA0 for
          T=0, default 0.4; AILAB_B_THETA1 for T>0, default 0.1). Stored by request slot.
All on the GPU, no host syncs, except AILAB_B_LOG=<path>: every AILAB_B_LOG_EVERY (2048) cut request-steps one sync appends
{"steps","rows_live_mean","tok_per_step"} to that file.
usage: make_b_policy_runner.py <stock model_runner.py> <out model_runner.py>"""
import hashlib, sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
STOCK = "522842542a8246ef2eff9cd8fbf7b90de2a17fc8a05babb6c7fec1a93dd4249d"
got = hashlib.sha256(s.encode()).hexdigest()
assert got == STOCK, f"stock model_runner.py differs: {got}"

hook_a_old = ("        if self.pcp_manager is not None:\n"
              "            input_batch = self.pcp_manager.partition_batch(input_batch, batch_desc)\n"
              "        return input_batch\n")
hook_a_new = ("        if _AILAB_B:  # ailab B: mark this step's dead verify rows\n"
              "            _ailab_b_mark(self, input_batch, batch_req_state)\n") + hook_a_old
hook_b_old = ("        sampler_output, num_sampled, num_rejected = self.sample(\n"
              "            hidden_states, input_batch, grammar_output\n"
              "        )\n")
hook_b_new = hook_b_old + ("        if _AILAB_B and input_batch.num_draft_tokens > 0:  # ailab B: commit at most L\n"
                           "            _ailab_b_clamp(input_batch, num_sampled, num_rejected)\n")
hook_c_old = ("                    mm_inputs=mm_inputs,\n"
              "                )\n"
              "            if self.pcp_manager is not None:\n"
              "                self.pcp_manager.sync_drafts(\n")
hook_c_new = ("                    mm_inputs=mm_inputs,\n"
              "                )\n"
              "            if _AILAB_B:  # ailab B: next step's live-row count per request\n"
              "                _ailab_b_policy(self, input_batch, draft_tokens)\n"
              "            if self.pcp_manager is not None:\n"
              "                self.pcp_manager.sync_drafts(\n")
for old, new in ((hook_a_old, hook_a_new), (hook_b_old, hook_b_new), (hook_c_old, hook_c_new)):
    assert s.count(old) == 1, "hook anchor not found exactly once: " + old[:70]
    s = s.replace(old, new)

s += '''

# ---- ailab B: adaptive verify width (26 Nov 2026), off unless AILAB_B=1 -------------------------------------------
import json as _ailab_json
import os as _ailab_os

_AILAB_B = _ailab_os.environ.get("AILAB_B", "") == "1"
_AILAB_B_K = int(_ailab_os.environ.get("AILAB_B_K", "4"))
_AILAB_B_TH0 = float(_ailab_os.environ.get("AILAB_B_THETA0", "0.4"))
_AILAB_B_TH1 = float(_ailab_os.environ.get("AILAB_B_THETA1", "0.1"))
_AILAB_B_LOG = _ailab_os.environ.get("AILAB_B_LOG", "")
_AILAB_B_LOG_EVERY = int(_ailab_os.environ.get("AILAB_B_LOG_EVERY", "2048"))
_AILAB_BS = {"init": False, "id": None, "active": False, "steps": 0, "cut": None, "tok": None}
if _AILAB_B:
    assert envs.VLLM_MOE_SKIP_PADDING, "option B needs VLLM_MOE_SKIP_PADDING (dead rows are marked as padding)"


def _ailab_b_init(runner):
    st = _AILAB_BS
    if st["init"]:
        return
    dev = runner.device
    n = runner.max_num_reqs
    st["policyL"] = torch.full((n,), _AILAB_B_K + 1, dtype=torch.int32, device=dev)
    st["stepL"] = torch.full((n,), _AILAB_B_K + 1, dtype=torch.int32, device=dev)
    st["ar"] = torch.arange(_AILAB_B_K + 1, dtype=torch.int32, device=dev)
    st["init"] = True
    logger.info("ailab B: adaptive verify width on (K=%d, theta T=0 %.3f, T>0 %.3f)", _AILAB_B_K, _AILAB_B_TH0, _AILAB_B_TH1)


def _ailab_b_mark(runner, input_batch, batch_req_state):
    _ailab_b_init(runner)
    st = _AILAB_BS
    st["id"] = id(input_batch)
    st["active"] = False
    n = input_batch.num_reqs
    nd = batch_req_state.num_draft_tokens_np
    ns = batch_req_state.num_scheduled_tokens
    if n == 0 or nd is None or len(ns) != n or len(nd) != n:
        return
    if not ((ns == _AILAB_B_K + 1).all() and (nd == _AILAB_B_K).all()):
        return
    if input_batch.is_padding.shape[0] < n * (_AILAB_B_K + 1):
        return
    step_l = st["stepL"][:n]
    step_l.copy_(st["policyL"].index_select(0, input_batch.idx_mapping[:n]))
    rows = input_batch.is_padding[: n * (_AILAB_B_K + 1)].view(n, _AILAB_B_K + 1)
    rows.logical_or_(st["ar"].unsqueeze(0) >= step_l.unsqueeze(1))
    st["active"] = True


def _ailab_b_clamp(input_batch, num_sampled, num_rejected):
    st = _AILAB_BS
    assert st["id"] == id(input_batch), "ailab B: sample_tokens got a different InputBatch than the one marked"
    if not st["active"]:
        return
    n = input_batch.num_reqs
    ns = num_sampled[:n]
    step_l = st["stepL"][:n].to(ns.dtype)
    old = ns.clone()
    ns.copy_(torch.minimum(ns, step_l))
    num_rejected[:n].add_(old - ns)
    if _AILAB_B_LOG:
        c = step_l.sum()
        t = ns.sum()
        st["cut"] = c if st["cut"] is None else st["cut"] + c
        st["tok"] = t if st["tok"] is None else st["tok"] + t
        st["steps"] += n
        if st["steps"] >= _AILAB_B_LOG_EVERY:
            rec = {"steps": st["steps"], "rows_live_mean": round(int(st["cut"].item()) / st["steps"], 4),
                   "tok_per_step": round(int(st["tok"].item()) / st["steps"], 4)}
            with open(_AILAB_B_LOG, "a") as f:
                f.write(_ailab_json.dumps(rec) + "\\n")
            st.update(steps=0, cut=None, tok=None)


def _ailab_b_policy(runner, input_batch, draft_tokens):
    st = _AILAB_BS
    n = input_batch.num_reqs
    if n == 0 or draft_tokens is None:
        return
    _ailab_b_init(runner)
    idx = input_batch.idx_mapping[:n].long()
    cs = runner.speculator.candidate_sampler
    scores = cs.scores[:n].float()                          # [n, K, top_k], by batch row (walk program_id)
    temp = runner.sampler.sampling_states.temperature.gpu[idx].float()
    t = torch.where(temp > 0, temp, torch.ones_like(temp)).view(-1, 1, 1)
    probs = torch.softmax(scores / t, dim=-1)
    qmax = probs.max(dim=-1).values                         # [n, K]
    dl = runner.speculator.draft_logits
    if dl is not None:                                      # probabilistic drafting: the drafted token's q
        rows = idx if dl.row_mapping is None else dl.row_mapping[idx].long()
        hit = cs.cached_candidate_ids[rows] == draft_tokens[:n].long().unsqueeze(-1)
        q = torch.where(hit.any(-1), (probs * hit).sum(-1), qmax)
    else:
        q = qmax
    surv = torch.cumprod(q, dim=-1)
    theta = torch.where(temp > 0, torch.full_like(temp, _AILAB_B_TH1), torch.full_like(temp, _AILAB_B_TH0)).view(-1, 1)
    keep = (surv >= theta).to(torch.int32).cumprod(dim=-1).sum(dim=-1)
    st["policyL"].index_copy_(0, idx, (keep + 1).to(torch.int32))
# ---- end ailab B --------------------------------------------------------------------------------------------------
'''
open(dst, "w").write(s)
print("built", dst, hashlib.sha256(s.encode()).hexdigest())
