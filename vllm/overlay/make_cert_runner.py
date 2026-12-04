#!/usr/bin/env python3
"""make_cert_runner (ailab, 4 Dec 2026): build the cert overlay's model_runner.py from our option-B runner.

Input: ~/ailab/vllm/overlay/ailab-bpolicy/model_runner.py (b775fde6..., make_b_policy_runner.py's output); any other
file is refused. Two edits:
  1. in GPUModelRunner.sample(), the target's `logits = self.model_state.compute_sample_logits(...)` is wrapped in
     ailab_cert.begin(...) / end(): begin() arms the certified head for this one call when the step qualifies (all
     greedy, no logits processing / logprobs / grammar ...) and hands it option B's live-row counts;
  2. a lazy accessor for ops/ailab_cert.py, imported only when AILAB_CERT_HEAD is 1 or check.
With AILAB_CERT_HEAD unset nothing is imported and the runner behaves exactly like the option-B one.

  python3 -I make_cert_runner.py ~/ailab/vllm/overlay/ailab-bpolicy/model_runner.py model_runner.py
"""
import hashlib
import sys

BPOL_SHA = "b775fde6735f1ceb058b26b42495d3effd2929362d204965a4b07d1ef9b70f62"
OLD = (
    "            sample_hidden_states = hidden_states[input_batch.logits_indices]\n"
    "            logits = self.model_state.compute_sample_logits(sample_hidden_states)\n"
)
NEW = (
    "            sample_hidden_states = hidden_states[input_batch.logits_indices]\n"
    "            _ailab_c = _ailab_cert_get()  # ailab cert: arm the certified greedy head for this call\n"
    "            if _ailab_c is not None:\n"
    "                _ailab_c.begin(self, input_batch, grammar_output, _AILAB_BS if _AILAB_B else None)\n"
    "            try:\n"
    "                logits = self.model_state.compute_sample_logits(sample_hidden_states)\n"
    "            finally:\n"
    "                if _ailab_c is not None:\n"
    "                    _ailab_c.end()\n"
)
B_END = "# ---- end ailab B ----"
TAIL = '''

# ---- ailab cert: certified greedy LM head (4 Dec 2026), off unless AILAB_CERT_HEAD is 1 or check ------------------
_AILAB_CERT_ON = _ailab_os.environ.get("AILAB_CERT_HEAD", "").strip().lower() not in ("", "0", "off", "none", "false", "no")
_AILAB_CERT_MOD = []


def _ailab_cert_get():
    if not _AILAB_CERT_ON:
        return None
    if not _AILAB_CERT_MOD:
        import importlib

        _AILAB_CERT_MOD.append(importlib.import_module("vllm.models.inkling2.nvidia.ops.ailab_cert"))
    return _AILAB_CERT_MOD[0]
# ---- end ailab cert ------------------------------------------------------------------------------------------------
'''


def main():
    src, dst = sys.argv[1], sys.argv[2]
    data = open(src, "rb").read()
    got = hashlib.sha256(data).hexdigest()
    if got != BPOL_SHA:
        sys.exit(f"make_cert_runner: {src} sha256 {got} is not the option-B runner ({BPOL_SHA})")
    text = data.decode()
    if text.count(OLD) != 1:
        sys.exit(f"make_cert_runner: the compute_sample_logits call occurs {text.count(OLD)} times, expected 1")
    if B_END not in text or "_ailab_os" not in text:
        sys.exit("make_cert_runner: the option-B section (and its _ailab_os import) is missing")
    text = text.replace(OLD, NEW)
    if not text.endswith("\n"):
        text += "\n"
    out = (text + TAIL).encode()
    open(dst, "wb").write(out)
    print(f"in  {src} sha256 {got}")
    print(f"out {dst} sha256 {hashlib.sha256(out).hexdigest()}")


if __name__ == "__main__":
    main()
