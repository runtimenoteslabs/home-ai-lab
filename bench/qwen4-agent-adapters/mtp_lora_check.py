#!/usr/bin/env python3
"""mtp_lora_check: is MTP speculative decoding lossless and active for LoRA requests on this server?
(8 Dec 2026.)

For each model name: greedy-generate N tokens (MTP active on the server), then score prompt+generation
with prompt_logprobs on the same model. Speculative decoding is lossless only if every generated token
is the model's own top-1 at its position (near-ties within TIE nats are reported, not failed).
Also reads the server's spec-decode counters before/after each model's requests, so we can see whether
drafting actually ran for adapter requests.
Usage: VLLM_API_KEY=... python3 -I mtp_lora_check.py http://127.0.0.1:8001 qwen4-35b-a3b rdsm-rl harness-hub
"""
import json
import os
import re
import sys
import urllib.request

BASE = sys.argv[1].rstrip("/")
MODELS = sys.argv[2:]
KEY = os.environ["VLLM_API_KEY"]
N = 160
TIE = 0.02
TOKENIZE_MODEL = "qwen4-35b-a3b"   # /tokenize does not accept LoRA names; adapters share the base tokenizer
PROMPTS = [
    "Implement a token-bucket rate limiter class in Python with allow(cost=1). Explain briefly, then give the code.",
    "List three causes of flaky unit tests and one fix for each.",
]


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def spec_counters():
    req = urllib.request.Request(BASE + "/metrics", headers={"Authorization": "Bearer " + KEY})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            text = r.read().decode()
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    out = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        m = re.match(r"(vllm:spec_decode_[a-z_]+?)(?:_total)?(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    return out


def check(model, prompt):
    ids = post("/tokenize", {"model": TOKENIZE_MODEL, "messages": [{"role": "user", "content": prompt}],
                             "add_generation_prompt": True})["tokens"]
    gen = post("/v1/completions", {"model": model, "prompt": ids, "max_tokens": N, "temperature": 0,
                                   "logprobs": 1, "return_tokens_as_token_ids": True})
    toks = gen["choices"][0]["logprobs"]["tokens"]
    gids = [int(t.split(":", 1)[1]) for t in toks]
    score = post("/v1/completions", {"model": model, "prompt": ids + gids, "max_tokens": 1, "temperature": 0,
                                     "prompt_logprobs": 2})
    plp = score["choices"][0].get("prompt_logprobs") or score.get("prompt_logprobs")
    mism, ties, margins = 0, 0, []
    for pos, tid in enumerate(gids):
        d = plp[len(ids) + pos] or {}
        mine = d.get(str(tid)) or d.get(tid)
        if mine is None:
            mism += 1
            continue
        if mine.get("rank") != 1:
            best = max(v["logprob"] for v in d.values())
            if best - mine["logprob"] <= TIE:
                ties += 1
            else:
                mism += 1
                margins.append(round(best - mine["logprob"], 3))
    return len(gids), mism, ties, margins


def main():
    ok = True
    for model in MODELS:
        before = spec_counters()
        res = [check(model, p) for p in PROMPTS]
        after = spec_counters()
        delta = {k: after.get(k, 0) - before.get(k, 0) for k in after if isinstance(after.get(k), float)}
        n = sum(r[0] for r in res)
        mism = sum(r[1] for r in res)
        ties = sum(r[2] for r in res)
        margins = sorted(m for r in res for m in r[3])
        drafted = {k: v for k, v in delta.items() if v}
        print(f"{model:16} generated {n} tokens: {mism} not the model's own greedy choice, {ties} near-ties; "
              f"mismatch margins (nats) {margins}; spec-decode counter deltas {drafted}")
        ok &= (mism == 0)
    print("MTP+LoRA lossless: " + ("YES" if ok else "NO"))


if __name__ == "__main__":
    main()
