#!/usr/bin/env python3
"""prefill32k: prefill speed and time to first token for a ~32K-token prompt.
One warm-up run (reported separately; a new length can compile kernels), then --runs measured runs; median reported.
Each prompt starts with a fresh nonce, so no prefix-cache reuse. Request: /v1/completions, max_tokens 1, T=0, so the
wall time is queueing + prefill (target and drafter) + the first token.
  python3 prefill32k.py --base-url http://IP:8001 --model inkling-2-mini [--tokens 32768] [--runs 3] [--out file.json]"""
import argparse, json, os, random, statistics, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--base-url", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--tokens", type=int, default=32768)
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--key-file", default=os.path.expanduser("~/ailab/vllm/env"))
ap.add_argument("--out", default="")
ap.add_argument("--no-warmup", action="store_true", help="skip the warm-up run (when the server is already warm)")
a = ap.parse_args()
KEY = next(l.split("=", 1)[1].strip() for l in open(a.key_file) if l.startswith("VLLM_API_KEY="))


def post(path, body, timeout=600):
    req = urllib.request.Request(a.base_url.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


SUBJ = ["The engineer", "A small team", "The old library", "Every morning the market", "The river", "Our test rig",
        "The committee", "A quiet village", "The new compiler", "The ferry", "The night shift", "The museum"]
VERB = ["recorded", "measured", "rebuilt", "described", "compared", "ignored", "replaced", "documented", "questioned",
        "moved", "tested", "repaired"]
OBJ = ["the cooling loop", "three loose cables", "a forgotten ledger", "the harbour lights", "the weekly schedule",
       "a cracked window", "the long report", "the spare parts", "an unusual sound", "the station clock",
       "the garden wall", "the backup drive"]
TAIL = ["before noon.", "after the storm.", "without any fuss.", "for the second time.", "while it rained.",
        "with great care.", "in under an hour.", "as the sun set.", "despite the noise.", "near the north gate."]
rng = random.Random(42)
BODY = " ".join(f"{rng.choice(SUBJ)} {rng.choice(VERB)} {rng.choice(OBJ)} {rng.choice(TAIL)}" for _ in range(6000))


def count(text):
    return post("/tokenize", {"model": a.model, "prompt": text})["count"]


def build(nonce):
    head = f"Reference {nonce}. Read the notes below, then answer with one word.\n\n"
    words = BODY.split(" ")
    n = int(len(words) * a.tokens / count(head + BODY))
    for _ in range(6):
        c = count(head + " ".join(words[:n]))
        if abs(c - a.tokens) <= a.tokens * 0.002:
            break
        n = int(n * a.tokens / c)
    return head + " ".join(words[:n]) + "\n\nOne word:", c


results = []
for i in range(a.runs + 1):
    if a.no_warmup and i == 0:
        continue
    prompt, ntok = build(f"{random.randrange(10**12):012d}")
    t0 = time.perf_counter()
    out = post("/v1/completions", {"model": a.model, "prompt": prompt, "max_tokens": 1, "temperature": 0})
    wall = time.perf_counter() - t0
    pt = out["usage"]["prompt_tokens"]
    rec = {"run": "warm-up" if i == 0 else i, "prompt_tokens": pt, "ttft_s": round(wall, 3), "prefill_tok_s": round(pt / wall, 1)}
    results.append(rec)
    print(rec, flush=True)
meas = [r for r in results if r["run"] != "warm-up"]
summary = {"prompt_tokens_med": statistics.median(r["prompt_tokens"] for r in meas),
           "ttft_med_s": round(statistics.median(r["ttft_s"] for r in meas), 3),
           "prefill_med_tok_s": round(statistics.median(r["prefill_tok_s"] for r in meas), 1)}
print("median of", a.runs, summary)
if a.out:
    json.dump({"runs": results, "summary": summary}, open(a.out, "w"), indent=1)
