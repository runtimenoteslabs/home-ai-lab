#!/usr/bin/env python3
"""spark-method: sparkDash's decode and prefill benchmark method as a plain client, read (not run) from
MiaAI-Lab/sparkDash at 86f972e (server/collectors/DecodeBench.js, PrefillBench.js, LlmStreaming.js,
src/shared/llmPrompts.js). sparkDash itself runs as a privileged container; this script needs only the API, and its
results compare with numbers published from sparkDash.
Decode (per type: prose, code; per concurrency: 1, 8):
  streaming /v1/chat/completions, one user message, max_tokens = min_tokens = 400, ignore_eos, stop [],
  temperature 0.7, top_p 1, chat_template_kwargs {enable_thinking, thinking: true, thinking_mode: "enabled"},
  optional top_k (sparkDash sends top_k only to TensorFold).
  Warm-up: one 32-token request of the same type (code: the warmup_noop task).
  Per stream: tFirst/tLast = first/last SSE delta carrying content or reasoning text; completion_tokens from usage;
  decode tok/s = (completion_tokens - 1) / (tLast - tFirst).
  Concurrency N: aggregate = sum(completion_tokens - 1) / (max tLast - min tFirst).
  Prompts: prose = the hash-map prompt ("Request ID: decode-i" prefix when N > 1); code = distinct tasks, one per stream.
Prefill: chat streaming request of a unique-salt padded prompt at ~32,768 prompt tokens, max_tokens 8;
  TTFT = first delta; prefill tok/s = usage.prompt_tokens / TTFT; two warm-ups (4k, 16k), then 3 samples, median.
  python3 spark-method.py --base-url http://IP:8001 --model inkling-2-mini [--repeats 3] [--top-k 20] [--out f.json]"""
import argparse, json, os, random, statistics, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--base-url", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--top-k", type=int, default=None)
ap.add_argument("--no-prefill", action="store_true")
ap.add_argument("--key-file", default=os.path.expanduser("~/ailab/vllm/env"))
ap.add_argument("--out", default="")
a = ap.parse_args()
KEY = next(l.split("=", 1)[1].strip() for l in open(a.key_file) if l.startswith("VLLM_API_KEY="))
URL = a.base_url.rstrip("/")

PROSE = ("Write a detailed step-by-step explanation of how a hash map works, "
         "including collision handling, resizing, and time complexity. Be thorough.")
TAIL = ("Output only Python source. No comments, no docstrings, no markdown fences. "
        "Then add tests and the helpers this needs. Keep writing code.")
TASKS = [
    ("binary_search", "def binary_search(nums, target) -> int: index of target in a sorted list, or -1."),
    ("merge_sort", "def merge_sort(nums) -> list: stable sort of a list of ints, returning a new list."),
    ("lru_cache", "class LRUCache: get(key) and put(key, value) with a fixed capacity, evicting the least recently used."),
    ("token_bucket", "class TokenBucket: allow(n) consumes n tokens refilled at a fixed rate, else returns False."),
    ("ring_buffer", "class RingBuffer: push and pop over a fixed-capacity array, raising on overflow and underflow."),
    ("dijkstra", "def dijkstra(graph, src) -> dict: shortest path weights from src on a non-negative weighted graph."),
    ("edit_distance", "def edit_distance(a, b) -> int: Levenshtein distance between two strings."),
    ("semver_cmp", "def semver_cmp(a, b) -> int: compare dotted numeric versions, negative if a < b."),
]
code_task = lambda name, spec: f"{name}\n{spec}\n{TAIL}"
WARM_CODE = code_task("warmup_noop", "def warmup_noop(x): return x unchanged.")


def prompts(kind, n):
    if kind == "code":
        return [code_task(*TASKS[i % len(TASKS)]) for i in range(n)]
    return [PROSE] if n == 1 else [f"Request ID: decode-{i + 1}\n{PROSE}" for i in range(n)]


def body(prompt, max_tokens, force=True):
    b = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
         "temperature": 0.7, "top_p": 1, "stream": True, "stream_options": {"include_usage": True},
         "chat_template_kwargs": {"enable_thinking": True, "thinking": True, "thinking_mode": "enabled"}}
    if a.top_k is not None:
        b["top_k"] = a.top_k
    if force:
        b.update(min_tokens=max_tokens, ignore_eos=True, stop=[])
    return b


def stream(b):
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(b).encode(),
                                 headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    t0 = time.perf_counter(); tf = tl = None; ct = pt = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            j = json.loads(data)
            if j.get("usage"):
                ct = j["usage"].get("completion_tokens"); pt = j["usage"].get("prompt_tokens")
            for ch in j.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning") or d.get("reasoning_content"):
                    now = time.perf_counter()
                    if tf is None:
                        tf = now
                    tl = now
    return {"t0": t0, "tFirst": tf, "tLast": tl, "completion_tokens": ct, "prompt_tokens": pt}


def wave(kind, n):
    ps = prompts(kind, n); out = [None] * n
    def run(i):
        out[i] = stream(body(ps[i], 400))
    th = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in th: t.start()
    for t in th: t.join()
    per = [(r["completion_tokens"] - 1) / (r["tLast"] - r["tFirst"]) for r in out]
    agg = sum(r["completion_tokens"] - 1 for r in out) / (max(r["tLast"] for r in out) - min(r["tFirst"] for r in out))
    return {"per_stream": [round(x, 2) for x in per], "aggregate": round(agg, 2),
            "completion_tokens": [r["completion_tokens"] for r in out]}


res = {"top_k": a.top_k, "decode": {}, "prefill": None}
for kind in ("prose", "code"):
    stream(body(WARM_CODE if kind == "code" else PROSE, 32, force=False))       # warm-up, as sparkDash
    for n in (1, 8):
        runs = [wave(kind, n) for _ in range(a.repeats)]
        key = f"{kind}_c{n}"
        metric = [r["per_stream"][0] if n == 1 else r["aggregate"] for r in runs]
        res["decode"][key] = {"runs": runs, "median": round(statistics.median(metric), 2)}
        print(f"{key}: {'decode' if n == 1 else 'aggregate'} tok/s runs {metric} -> median {res['decode'][key]['median']}",
              flush=True)

if not a.no_prefill:
    def tok_count(text):
        req = urllib.request.Request(URL + "/tokenize", data=json.dumps({"model": a.model, "prompt": text}).encode(),
                                     headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=120))["count"]
    rng = random.Random(7)
    words = ("engine queue latency buffer kernel tensor cache shard batch token stream window router expert "
             "matrix vector packet ledger signal").split()
    filler = " ".join(rng.choice(words) for _ in range(40000))

    def padded(target):
        head = f"Context salt {random.randrange(10**12):012d}. Read the notes, then reply with one word.\n\n"
        w = filler.split(" ")
        n = int(len(w) * target / tok_count(head + filler))
        for _ in range(5):
            c = tok_count(head + " ".join(w[:n]))
            if abs(c - target) <= target * 0.003:
                break
            n = int(n * target / c)
        return head + " ".join(w[:n])

    for warm in (4096, 16384):
        stream(body(padded(warm), 8, force=False))
    samples = []
    for _ in range(3):
        r = stream(body(padded(32768), 8, force=False))
        ttft = r["tFirst"] - r["t0"]
        samples.append({"prompt_tokens": r["prompt_tokens"], "ttft_s": round(ttft, 3), "prefill_tok_s": round(r["prompt_tokens"] / ttft, 1)})
    med = sorted(samples, key=lambda s: s["prefill_tok_s"])[1]
    res["prefill"] = {"samples": samples, "median_sample": med}
    print(f"prefill 32K: samples {[s['prefill_tok_s'] for s in samples]} tok/s -> median {med['prefill_tok_s']} "
          f"(TTFT {med['ttft_s']} s, {med['prompt_tokens']} prompt tokens)", flush=True)
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
