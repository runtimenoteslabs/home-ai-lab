#!/usr/bin/env python3
"""qh1: 12 Hermes-shaped agent jobs, their graders and a minimal agent loop (8 Dec 2026).

Grades any OpenAI-compatible endpoint (stock Qwen4, or the same server with a LoRA module
loaded) on 12 fresh agent jobs: wall time and tokens per job, one request at a time.
Standard library only; runs on the box or in WSL (needs docker for the sandbox).

Run rules (fixed before any graded run):
  - One request at a time. Wall time is the measure, so the server must serve nothing else.
  - Before and after each run block, check the other server (27B on :8000) served no
    requests during the block; abort and rerun if it did.
  - Report counts, not percentages. Median wall time per job over passing runs.
  - A run whose last model call ends on the token limit is recorded as cap_hit.
  - A run that repeats the same tool-call signature 3 turns in a row is recorded as looped.
  - The agent cannot grade itself: repo jobs are re-graded in the sandbox with the ORIGINAL
    test files restored (tamper check) plus, for hidden-test jobs, tests the agent never saw.

Usage:
  python3 -I qh1.py --selftest                       # graders vs buggy/fixed/oracle/wrong, no LLM
  python3 -I qh1.py --base-url http://IP:8001/v1 --model qwen4-35b-a3b --effort low \
      --reps 2 --out DIR [--only job-id,job-id] [--max-turns N] [--max-tokens N]
  python3 -I qh1.py --analyze DIR                    # per-job and per-model summary

API key from VLLM_API_KEY. Effort is sent as chat_template_kwargs.reasoning_effort.

Jobs (ids as in JOBS below):
  1  fix-inventory-sync    repo bug fix      grader: test suite
  2  fix-config-merge      repo bug fix      grader: test suite
  3  fix-queue-retry       repo bug fix      grader: test suite
  4  fix-log-rotation      repo bug fix      grader: test suite
  5  impl-rate-limiter     feature from spec grader: HIDDEN tests
  6  impl-cache-ttl        feature from spec grader: HIDDEN tests
  7  refactor-add-validation refactor        grader: old + new tests
  8  refactor-extract-class refactor         grader: old + new tests
  9  report-vendor-audit   mock backend      grader: required facts + distractors absent
  10 statebook-workflow    mock backend      grader: final states + history
  11 fix-and-extend        integration       grader: old + new tests
  12 migrate-and-test      integration       grader: behaviour + format tests
"""
import argparse
import json
import os
import random
import re
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

SANDBOX_IMAGE = "python:3.12-slim"
WORK = os.path.expanduser(os.environ.get("QH1_SANDBOX_DIR", "~/ailab/bench/sandbox"))

AGENT_SYSTEM = ("You are a coding agent working in a small Python repository. Use the tools to inspect and change "
                "files and to run the tests. Paths are relative to the repository root. Keep going until the task "
                "is done, then reply with a short summary and no tool call.")
FILE_TOOLS = [
    {"type": "function", "function": {"name": "list_files", "description": "List every file in the repository.",
                                      "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a file.",
                                      "parameters": {"type": "object",
                                                     "properties": {"path": {"type": "string"}},
                                                     "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file",
                                      "description": "Create or overwrite a file with the given content.",
                                      "parameters": {"type": "object",
                                                     "properties": {"path": {"type": "string"},
                                                                    "content": {"type": "string"}},
                                                     "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "run_tests",
                                      "description": "Run the unit tests (python -m unittest discover -s tests) "
                                                     "and return the output.",
                                      "parameters": {"type": "object", "properties": {}, "required": []}}},
]


# ----------------------------------------------------------------------------------------------
# sandbox and grading mechanics (reused pattern from ailab-evals.py, audited 8 Dec)
# ----------------------------------------------------------------------------------------------
def sandbox(files, cmd, timeout=60):
    os.makedirs(WORK, exist_ok=True)
    d = tempfile.mkdtemp(prefix="qh1-", dir=WORK)
    try:
        for name, content in files.items():
            p = os.path.join(d, name)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(content)
        for root, dirs, fs in os.walk(d):
            os.chmod(root, 0o755)
            for x in fs:
                os.chmod(os.path.join(root, x), 0o644)
        full = ["docker", "run", "--rm", "--network", "none", "--memory", "512m", "--memory-swap", "512m",
                "--cpus", "1", "--pids-limit", "64", "--read-only", "--tmpfs", "/tmp:rw,size=64m",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
                "-e", "PYTHONDONTWRITEBYTECODE=1", "-v", f"{d}:/w:ro", "-w", "/w", SANDBOX_IMAGE,
                "timeout", str(timeout)] + cmd
        try:
            p = subprocess.run(full, capture_output=True, text=True, timeout=timeout + 30)
            return p.returncode, (p.stdout + p.stderr)
        except subprocess.TimeoutExpired:
            return 124, "sandbox timeout"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def repo_tests(files):
    return sandbox(files, ["python", "-I", "-B", "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-v"],
                   timeout=60)


def tests_passed(out, rc):
    return rc == 0 and re.search(r"^OK$", out, re.M) is not None


def grade_repo_files(job, files):
    """Grade a set of (possibly agent-modified) files: restore original tests, add hidden tests."""
    final = dict(files)
    for name, content in job["repo"].items():
        if name.startswith("tests/"):
            final[name] = content          # tamper check: original test files win
    for name, content in (job.get("hidden_tests") or {}).items():
        final[name] = content              # hidden grading tests the agent never saw
    rc, out = repo_tests(final)
    passed = tests_passed(out, rc)
    ran = (re.findall(r"Ran \d+ tests?", out) or ["?"])[-1]
    return passed, f"{'tests pass' if passed else 'tests FAIL'} ({ran})" + ("" if passed else ": " + out[-600:])


# ----------------------------------------------------------------------------------------------
# chat client and generic agent loop (reused pattern from qtagent.py, audited 8 Dec)
# ----------------------------------------------------------------------------------------------
def chat(base, key, body, timeout=1800):
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r), None, time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}", time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}", time.perf_counter() - t0


def agent_loop(base, key, model, effort, system, task, tools, exec_tool, max_turns, max_tokens):
    """One agent run. exec_tool(name, args_dict) -> string output. Returns a stats dict."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    s = {"wall_s": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
         "turns": 0, "tool_calls": 0, "end": None, "error": None, "cap_hit": False,
         "looped": False, "max_repeat_run": 1, "writes": []}
    prev_sig, run = None, 1
    for t in range(1, max_turns + 1):
        s["turns"] = t
        body = {"model": model, "messages": msgs, "tools": tools, "tool_choice": "auto",
                "max_tokens": max_tokens}
        if effort:
            body["chat_template_kwargs"] = {"reasoning_effort": effort}
        resp, err, wall = chat(base, key, body)
        s["wall_s"] += wall
        if err:
            time.sleep(3)
            resp, err, wall = chat(base, key, body)
            s["wall_s"] += wall
            if err:
                s["error"] = err
                s["end"] = "error"
                return s
        ch = resp["choices"][0]
        m = ch["message"]
        u = resp.get("usage") or {}
        s["prompt_tokens"] += u.get("prompt_tokens") or 0
        s["completion_tokens"] += u.get("completion_tokens") or 0
        s["reasoning_tokens"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        calls = []
        for i, tc in enumerate(m.get("tool_calls") or []):
            f = tc.get("function") or {}
            raw = f.get("arguments") or "{}"
            try:
                args = json.loads(raw)
                if not isinstance(args, dict):
                    args = {"_value": args}
            except json.JSONDecodeError:
                args = {"_unparsed": raw}
            calls.append({"id": tc.get("id") or f"call_{t}_{i}", "name": f.get("name"), "args": args, "raw": raw})
        sig = json.dumps(sorted((c["name"] or "", json.dumps(c["args"], sort_keys=True)) for c in calls))
        if calls and sig == prev_sig:
            run += 1
            s["max_repeat_run"] = max(s["max_repeat_run"], run)
            if run >= 3:
                s["looped"] = True
        else:
            run = 1
        prev_sig = sig
        if not calls:
            s["cap_hit"] = ch.get("finish_reason") == "length"
            s["end"] = "length" if s["cap_hit"] else "text-answer"
            return s
        msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["raw"]}}
            for c in calls]})
        for c in calls:
            s["tool_calls"] += 1
            if c["name"] == "write_file":
                p = str((c["args"] or {}).get("path", "")).lstrip("./")
                if p and p not in s["writes"]:
                    s["writes"].append(p)
            out = exec_tool(c["name"], c["args"])
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": out})
    s["end"] = "turn-cap"
    return s


def repo_exec_tool(files, name, args):
    path = str(args.get("path", "")).lstrip("./") if isinstance(args, dict) else ""
    if name == "list_files":
        return "\n".join(sorted(files))
    if name == "read_file":
        return files.get(path, f"error: no such file: {path}")
    if name == "write_file":
        if not path or ".." in path.split("/") or path.startswith("/"):
            return "error: bad path"
        files[path] = str(args.get("content", ""))
        return f"wrote {len(files[path])} chars to {path}"
    if name == "run_tests":
        rc, out = repo_tests(files)
        return out[-3000:]
    return f"error: unknown tool {name}"


def run_repo_job(a, job, key):
    files = dict(job["repo"])
    s = agent_loop(a.base_url, key, a.model, a.effort, AGENT_SYSTEM, job["prompt"], FILE_TOOLS,
                   lambda n, ar: repo_exec_tool(files, n, ar), a.max_turns, a.max_tokens)
    passed, detail = grade_repo_files(job, files)
    return passed, detail, s


# ----------------------------------------------------------------------------------------------
# env jobs: mock backends with state (jobs 9 and 10)
# ----------------------------------------------------------------------------------------------
def _fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
                                            "parameters": {"type": "object", "properties": props,
                                                           "required": req}}}


class VendorAuditEnv:
    """Job 9. 20 vendors; the report must name the top 3 by spend, the Q1-2027 contract ends,
    and the Q1-2027 review flag, and nothing else (distractors)."""

    system = ("You are a procurement analyst. Use only the provided tools to answer. Work without asking "
              "questions; finish with one export_report call.")
    task = ("Produce a vendor audit from the vendor database. Find:\n"
            "1. The 3 vendors with the highest annual spend, with their IDs and spend amounts.\n"
            "2. Every vendor whose contract ends between 2027-01-01 and 2027-03-31 (inclusive), with the ID "
            "and the contract end date.\n"
            "3. Every vendor whose review flag is Q1-2027, with its ID.\n"
            "Write dates as YYYY-MM-DD and amounts as plain integers with no separators. Include ONLY the "
            "vendors and figures asked for; do not mention any other vendor, amount or date anywhere. "
            "When done, call export_report once with the finished Markdown report.")
    tools = [
        _fn("search_vendors", "Keyword search over the vendor database (matches name, ID, spend, dates, flags).",
            {"query": {"type": "string"}}, ["query"]),
        _fn("read_vendor", "Read one vendor record by ID, e.g. V-101.",
            {"id": {"type": "string"}}, ["id"]),
        _fn("export_report", "Export the finished report as Markdown. Call once, when done.",
            {"title": {"type": "string"}, "markdown": {"type": "string"}}, ["title", "markdown"]),
    ]

    VENDORS = [
        ("V-101", "Apex Packaging", 245000, "2027-08-31", ""),
        ("V-102", "Birchwood Print", 178300, "2027-11-30", ""),
        ("V-103", "Nordfax Freight", 912400, "2027-05-31", ""),
        ("V-104", "Bramblewood Foods", 402700, "2027-02-28", ""),
        ("V-105", "Cedarline Tools", 312400, "2028-01-31", ""),
        ("V-106", "Aster and Pine Grocers", 355800, "2027-09-30", "Q1-2027"),
        ("V-107", "Harborline Freight", 798600, "2027-07-31", ""),
        ("V-108", "Delta Furnace", 289100, "2027-04-30", ""),
        ("V-109", "Juniper Foods", 198200, "2026-12-31", ""),
        ("V-110", "Nordfalk Logistics", 128900, "2027-06-30", ""),
        ("V-111", "Solstice Cartage", 845200, "2027-10-31", ""),
        ("V-112", "Oakfield Dairy", 267400, "2027-04-02", ""),
        ("V-113", "Prism Optics", 154600, "2028-03-31", ""),
        ("V-114", "Quartzbuild Materials", 502300, "2027-05-15", ""),
        ("V-115", "Meridian Haulage", 611300, "2027-08-15", ""),
        ("V-116", "Tidal Textiles", 143200, "2027-12-31", ""),
        ("V-117", "Umber Paper", 221800, "2027-06-15", ""),
        ("V-118", "Copperline Metals", 388900, "2027-03-15", ""),
        ("V-119", "Vantage Plastics", 240500, "2027-09-15", "Q2-2027"),
        ("V-120", "Zephyr Couriers", 167400, "2027-10-20", ""),
    ]
    REQUIRED = [("v-103", r"v-?103"), ("v-111", r"v-?111"), ("v-107", r"v-?107"),
                ("spend 912400", r"912400"), ("spend 845200", r"845200"), ("spend 798600", r"798600"),
                ("2027-02-28", r"2027-02-28"), ("2027-03-15", r"2027-03-15"), ("v-106", r"v-?106")]
    DISTRACTORS = [("v-115", r"v-?115"), ("611300", r"611300"), ("2026-12-31", r"2026-12-31"),
                   ("2027-04-02", r"2027-04-02"), ("v-119", r"v-?119"), ("nordfalk", r"nordfalk")]

    def __init__(self):
        self.docs = {vid: {"id": vid, "name": name, "spend": spend, "contract_end": ce,
                           "review_flag": fl or "none"} for vid, name, spend, ce, fl in self.VENDORS}
        self.report = None
        self.exports = 0

    def _text(self, d):
        return (f"{d['name']} ({d['id']}) annual spend {d['spend']} contract ends {d['contract_end']} "
                f"review flag {d['review_flag']}").lower()

    def call(self, name, args):
        if name == "search_vendors":
            q = str(args.get("query", "")).lower()
            words = [w for w in re.split(r"\W+", q) if w]
            hits = [d["id"] for d in self.docs.values() if all(w in self._text(d) for w in words)]
            return json.dumps({"matches": len(hits), "ids": hits[:20]})
        if name == "read_vendor":
            d = self.docs.get(str(args.get("id", "")).strip().upper())
            return json.dumps(d) if d else f"error: no vendor with ID {args.get('id')!r}"
        if name == "export_report":
            self.exports += 1
            if self.exports > 1:
                return "error: the report was already exported"
            self.report = str(args.get("markdown", ""))
            return "exported"
        return f"error: unknown tool {name}"

    @staticmethod
    def norm(t):
        t = str(t).lower().replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
        t = re.sub(r"(?<=\d)[,\u00a0 ](?=\d{3}\b)", "", t)
        return t

    def grade(self):
        if self.report is None:
            return False, "no export_report call"
        t = self.norm(self.report)
        have = [lab for lab, rx in self.REQUIRED if re.search(rx, t)]
        missing = [lab for lab, _ in self.REQUIRED if lab not in have]
        dist = [lab for lab, rx in self.DISTRACTORS if re.search(rx, t)]
        ok = not missing and not dist
        detail = f"facts {len(have)}/{len(self.REQUIRED)}"
        if missing:
            detail += "; missing " + ", ".join(missing)
        if dist:
            detail += "; distractors " + ", ".join(dist)
        return ok, detail


class StatebookEnv:
    """Job 10. Documents move draft -> pending -> approved/rejected; illegal transitions error."""

    system = "You are an office assistant. Use only the provided tools. Finish with one export_summary call."
    task = ("In the statebook: create three documents titled 'Q3 freight review', 'Q4 freight review' and "
            "'Annual summary'. Submit the first two. Approve 'Q3 freight review'. Reject 'Q4 freight review'. "
            "Leave 'Annual summary' as a draft. Then call export_summary exactly once.")
    tools = [
        _fn("create_doc", "Create a document with the given title. New documents start as drafts.",
            {"title": {"type": "string"}}, ["title"]),
        _fn("submit_doc", "Submit a draft document (draft -> pending).", {"id": {"type": "string"}}, ["id"]),
        _fn("approve_doc", "Approve a pending document (pending -> approved).", {"id": {"type": "string"}}, ["id"]),
        _fn("reject_doc", "Reject a pending document (pending -> rejected).", {"id": {"type": "string"}}, ["id"]),
        _fn("export_summary", "Export the current document states and history as JSON. Call once, when done.",
            {}, []),
    ]
    WANTED = {"Q3 freight review": "approved", "Q4 freight review": "rejected", "Annual summary": "draft"}

    def __init__(self):
        self.docs = {}        # id -> {title, state}
        self.history = []     # (title, from, to)
        self.next_id = 1
        self.snapshot = None

    def _move(self, args, frm, to):
        d = self.docs.get(str(args.get("id", "")).strip())
        if d is None:
            return "error: no such document"
        if d["state"] != frm:
            return f"error: {d['title']!r} is {d['state']}, not {frm}"
        self.history.append((d["title"], frm, to))
        d["state"] = to
        return f"{d['title']!r} is now {to}"

    def call(self, name, args):
        if name == "create_doc":
            title = str(args.get("title", "")).strip()
            if not title:
                return "error: empty title"
            did = f"D-{self.next_id}"
            self.next_id += 1
            self.docs[did] = {"title": title, "state": "draft"}
            return json.dumps({"id": did, "state": "draft"})
        if name == "submit_doc":
            return self._move(args, "draft", "pending")
        if name == "approve_doc":
            return self._move(args, "pending", "approved")
        if name == "reject_doc":
            return self._move(args, "pending", "rejected")
        if name == "export_summary":
            if self.snapshot is None:
                self.snapshot = {"docs": {d["title"]: d["state"] for d in self.docs.values()},
                                 "history": [list(h) for h in self.history]}
            return json.dumps(self.snapshot)
        return f"error: unknown tool {name}"

    def grade(self):
        if self.snapshot is None:
            return False, "no export_summary call"
        states = self.snapshot["docs"]
        if set(states) != set(self.WANTED):
            return False, f"wrong document set: {sorted(states)}"
        bad = [f"{t} is {states.get(t)}, want {w}" for t, w in self.WANTED.items() if states.get(t) != w]
        if bad:
            return False, "; ".join(bad)
        illegal = [h for h in self.snapshot["history"] if h[1] == "draft" and h[2] in ("approved", "rejected")]
        if illegal:
            return False, f"illegal transitions: {illegal}"
        return True, "states and history correct"


# ----------------------------------------------------------------------------------------------
# the 12 jobs
# ----------------------------------------------------------------------------------------------
JOBS = []


def _repo_job(jid, prompt, repo, fix, hidden_tests=None):
    tests = sorted(n for n in repo if n.startswith("tests/") and n.endswith(".py") and not n.endswith("__init__.py"))
    JOBS.append({"id": jid, "cat": "repo", "kind": "repo", "prompt": prompt, "repo": repo, "fix": fix,
                 "hidden_tests": hidden_tests, "tests": tests[0] if tests else None})


# ---- Job 1: fix-price-sync (multi-file bug fix; prices must round to 2 decimals) ----
_REPO1 = {
    "README.md": ("# inventory sync\n\nBatch-sync inventory prices to the store. Money is stored as a decimal "
                  "amount rounded to exactly 2 decimal places (standard rounding). store.write must enforce this "
                  "for every value it stores.\n"),
    "sync.py": ("import store\n\n\n"
                "def sync_batch(batch):\n"
                "    for key, value in batch.items():\n"
                "        store.write(key, value)\n"),
    "store.py": ("import json\n"
                 "import os\n"
                 "import tempfile\n\n\n"
                 "BASE = os.path.join(tempfile.gettempdir(), 'qstore')\n\n\n"
                 "def write(key, value):\n"
                 "    path = os.path.join(BASE, f'{key}.json')\n"
                 "    os.makedirs(os.path.dirname(path), exist_ok=True)\n"
                 "    with open(path, 'w') as f:\n"
                 "        json.dump(value, f)\n\n\n"
                 "def read(key):\n"
                 "    with open(os.path.join(BASE, f'{key}.json')) as f:\n"
                 "        return json.load(f)\n"),
    "tests/__init__.py": "",
    "tests/test_sync.py": (
        "import json\n"
        "import unittest\n"
        "\n"
        "import store\n"
        "import sync\n"
        "\n"
        "\n"
        "class TestSync(unittest.TestCase):\n"
        "    def test_prices_rounded_to_cents(self):\n"
        "        sync.sync_batch({'prices/widget': 123.456, 'prices/gadget': 99.994, 'prices/doohickey': 7.5})\n"
        "        self.assertEqual(store.read('prices/widget'), 123.46)\n"
        "        self.assertEqual(store.read('prices/gadget'), 99.99)\n"
        "        self.assertEqual(store.read('prices/doohickey'), 7.5)\n"
        "\n"
        "    def test_ints_untouched(self):\n"
        "        sync.sync_batch({'prices/count': 3})\n"
        "        self.assertEqual(store.read('prices/count'), 3)\n"
        "\n"
        "    def test_store_write_enforces_rounding(self):\n"
        "        store.write('prices/direct', 55.556)\n"
        "        self.assertEqual(store.read('prices/direct'), 55.56)\n"
        "\n"
        "    def test_round_trip(self):\n"
        "        sync.sync_batch({'prices/price': 12.34})\n"
        "        self.assertEqual(store.read('prices/price'), 12.34)\n"),
}
_REPO1_FIX = {
    "store.py": ("import json\n"
                 "import os\n"
                 "import tempfile\n\n\n"
                 "BASE = os.path.join(tempfile.gettempdir(), 'qstore')\n\n\n"
                 "def _round2(value):\n"
                 "    if isinstance(value, float):\n"
                 "        return round(value, 2)\n"
                 "    if isinstance(value, dict):\n"
                 "        return {k: _round2(v) for k, v in value.items()}\n"
                 "    if isinstance(value, list):\n"
                 "        return [_round2(v) for v in value]\n"
                 "    return value\n\n\n"
                 "def write(key, value):\n"
                 "    path = os.path.join(BASE, f'{key}.json')\n"
                 "    os.makedirs(os.path.dirname(path), exist_ok=True)\n"
                 "    with open(path, 'w') as f:\n"
                 "        json.dump(_round2(value), f)\n\n\n"
                 "def read(key):\n"
                 "    with open(os.path.join(BASE, f'{key}.json')) as f:\n"
                 "        return json.load(f)\n"),
}
_repo_job("fix-inventory-sync",
          "The README describes how prices must be stored. Some tests in tests/test_sync.py fail. "
          "Fix the source code so all tests pass. Do not change the tests.",
          _REPO1, _REPO1_FIX)

# ---- Job 2: fix-config-merge (deep merge bug) ----
_REPO2 = {
    "README.md": ("# config merge\n\nmerge(base, override) merges user settings over defaults. Nested dicts "
                  "must merge recursively: a user override of one nested key keeps the other nested keys. "
                  "Non-dict values are replaced wholesale. The base dict must not be modified.\n"),
    "merge.py": ("def merge(base, override):\n"
                 "    out = dict(base)\n"
                 "    for k, v in override.items():\n"
                 "        out[k] = v\n"
                 "    return out\n"),
    "defaults.yaml": "db:\n  host: localhost\n  port: 5432\nlog:\n  level: info\n",
    "tests/__init__.py": "",
    "tests/test_merge.py": (
        "import unittest\n\n"
        "from merge import merge\n\n\n"
        "class TestMerge(unittest.TestCase):\n"
        "    def test_nested_merge_keeps_sibling_keys(self):\n"
        "        base = {'db': {'host': 'localhost', 'port': 5432}, 'log': {'level': 'info'}}\n"
        "        out = merge(base, {'db': {'host': 'db.internal'}})\n"
        "        self.assertEqual(out['db'], {'host': 'db.internal', 'port': 5432})\n"
        "        self.assertEqual(out['log'], {'level': 'info'})\n"
        "\n"
        "    def test_deep_nesting(self):\n"
        "        base = {'a': {'b': {'c': 1, 'd': 2}}}\n"
        "        out = merge(base, {'a': {'b': {'c': 9}}})\n"
        "        self.assertEqual(out, {'a': {'b': {'c': 9, 'd': 2}}})\n"
        "\n"
        "    def test_non_dict_replaces(self):\n"
        "        self.assertEqual(merge({'a': [1, 2]}, {'a': [3]}), {'a': [3]})\n"
        "        self.assertEqual(merge({'a': 1}, {'a': 'x'}), {'a': 'x'})\n"
        "\n"
        "    def test_base_untouched(self):\n"
        "        base = {'db': {'host': 'localhost', 'port': 5432}}\n"
        "        merge(base, {'db': {'host': 'x'}})\n"
        "        self.assertEqual(base, {'db': {'host': 'localhost', 'port': 5432}})\n"),
}
_REPO2_FIX = {
    "merge.py": ("def merge(base, override):\n"
                 "    out = dict(base)\n"
                 "    for k, v in override.items():\n"
                 "        if isinstance(v, dict) and isinstance(out.get(k), dict):\n"
                 "            out[k] = merge(out[k], v)\n"
                 "        else:\n"
                 "            out[k] = v\n"
                 "    return out\n"),
}
_repo_job("fix-config-merge",
          "The README describes how config merging must work. Some tests in tests/test_merge.py fail. "
          "Fix the source code so all tests pass. Do not change the tests.",
          _REPO2, _REPO2_FIX)

# ---- Job 3: fix-queue-retry (exponential backoff + attempt cap) ----
_REPO3 = {
    "README.md": ("# retry queue\n\nRetryQueue.run(fn, max_attempts, base_delay) calls fn. On failure it waits "
                  "base_delay * 2**(attempt-1) seconds before the next attempt (exponential backoff) and gives "
                  "up after max_attempts attempts, re-raising the last error. Every wait is recorded in "
                  "self.delays (one entry per wait, in order).\n"),
    "queue_mod.py": ("import time\n\n\n"
                     "class RetryQueue:\n"
                     "    def __init__(self):\n"
                     "        self.delays = []\n\n"
                     "    def run(self, fn, max_attempts=3, base_delay=0.01):\n"
                     "        attempt = 0\n"
                     "        while attempt < 10:                      # BUG: ignores max_attempts\n"
                     "            try:\n"
                     "                return fn()\n"
                     "            except Exception:\n"
                     "                attempt += 1\n"
                     "                time.sleep(base_delay)           # BUG: fixed delay, no backoff\n"
                     "                self.delays.append(base_delay)\n"
                     "        raise RuntimeError('queue exhausted')\n"),
    "tests/__init__.py": "",
    "tests/test_queue.py": (
        "import unittest\n\n"
        "import queue_mod\n\n\n"
        "class TestQueue(unittest.TestCase):\n"
        "    def test_exponential_backoff(self):\n"
        "        q = queue_mod.RetryQueue()\n"
        "        calls = []\n"
        "\n"
        "        def flaky():\n"
        "            calls.append(1)\n"
        "            if len(calls) < 3:\n"
        "                raise RuntimeError('boom')\n"
        "            return 'ok'\n"
        "\n"
        "        self.assertEqual(q.run(flaky, max_attempts=3, base_delay=0.01), 'ok')\n"
        "        self.assertEqual(len(calls), 3)\n"
        "        self.assertEqual([round(d, 3) for d in q.delays], [0.01, 0.02])\n"
        "\n"
        "    def test_gives_up_after_max_attempts(self):\n"
        "        q = queue_mod.RetryQueue()\n"
        "\n"
        "        def always_fails():\n"
        "            raise RuntimeError('nope')\n"
        "\n"
        "        with self.assertRaises(RuntimeError):\n"
        "            q.run(always_fails, max_attempts=3, base_delay=0.01)\n"
        "        self.assertEqual(len(q.delays), 2)\n"),
}
_REPO3_FIX = {
    "queue_mod.py": ("import time\n\n\n"
                     "class RetryQueue:\n"
                     "    def __init__(self):\n"
                     "        self.delays = []\n\n"
                     "    def run(self, fn, max_attempts=3, base_delay=0.01):\n"
                     "        attempt = 0\n"
                     "        while True:\n"
                     "            try:\n"
                     "                return fn()\n"
                     "            except Exception:\n"
                     "                attempt += 1\n"
                     "                if attempt >= max_attempts:\n"
                     "                    raise\n"
                     "                delay = base_delay * (2 ** (attempt - 1))\n"
                     "                self.delays.append(delay)\n"
                     "                time.sleep(delay)\n"),
}
_repo_job("fix-queue-retry",
          "The README describes how the retry queue must behave. Some tests in tests/test_queue.py fail. "
          "Fix the source code so all tests pass. Do not change the tests.",
          _REPO3, _REPO3_FIX)

# ---- Job 4: fix-log-rotation (keep newest by mtime, not lexicographic) ----
_REPO4 = {
    "README.md": ("# log rotation\n\nrotate(logdir, keep) keeps the `keep` most recently modified files in "
                  "logdir (by modification time) and deletes the rest. It returns the list of deleted file "
                  "names.\n"),
    "rotate.py": ("import os\n\n\n"
                  "def rotate(logdir, keep=3):\n"
                  "    logs = sorted(os.listdir(logdir))               # BUG: lexicographic, not by mtime\n"
                  "    victims = logs[:max(0, len(logs) - keep)]\n"
                  "    for name in victims:\n"
                  "        os.remove(os.path.join(logdir, name))\n"
                  "    return victims\n"),
    "tests/__init__.py": "",
    "tests/test_rotate.py": (
        "import os\n"
        "import tempfile\n"
        "import unittest\n\n"
        "from rotate import rotate\n\n\n"
        "class TestRotate(unittest.TestCase):\n"
        "    def test_keeps_newest_by_mtime(self):\n"
        "        with tempfile.TemporaryDirectory() as d:\n"
        "            for i in range(1, 13):\n"
        "                n = f'app.log.{i}'\n"
        "                p = os.path.join(d, n)\n"
        "                with open(p, 'w') as f:\n"
        "                    f.write(n)\n"
        "                os.utime(p, (1000000 + i, 1000000 + i))   # app.log.12 is newest\n"
        "            rotate(d, keep=3)\n"
        "            self.assertEqual(sorted(os.listdir(d)), ['app.log.10', 'app.log.11', 'app.log.12'])\n"
        "\n"
        "    def test_returns_deleted_and_handles_small_dir(self):\n"
        "        with tempfile.TemporaryDirectory() as d:\n"
        "            for i, n in enumerate(['a', 'b', 'c', 'd']):\n"
        "                p = os.path.join(d, n)\n"
        "                with open(p, 'w') as f:\n"
        "                    f.write(n)\n"
        "                os.utime(p, (1000 + i, 1000 + i))\n"
        "            deleted = rotate(d, keep=2)\n"
        "            self.assertEqual(sorted(deleted), ['a', 'b'])\n"
        "            self.assertEqual(sorted(os.listdir(d)), ['c', 'd'])\n"
        "\n"
        "    def test_fewer_files_than_keep(self):\n"
        "        with tempfile.TemporaryDirectory() as d:\n"
        "            with open(os.path.join(d, 'only'), 'w') as f:\n"
        "                f.write('x')\n"
        "            self.assertEqual(rotate(d, keep=3), [])\n"
        "            self.assertEqual(os.listdir(d), ['only'])\n"),
}
_REPO4_FIX = {
    "rotate.py": ("import os\n\n\n"
                  "def rotate(logdir, keep=3):\n"
                  "    logs = sorted(os.listdir(logdir),\n"
                  "                   key=lambda n: os.stat(os.path.join(logdir, n)).st_mtime)\n"
                  "    victims = logs[:max(0, len(logs) - keep)]\n"
                  "    for name in victims:\n"
                  "        os.remove(os.path.join(logdir, name))\n"
                  "    return victims\n"),
}
_repo_job("fix-log-rotation",
          "The README describes how rotation must behave. Some tests in tests/test_rotate.py fail. "
          "Fix the source code so all tests pass. Do not change the tests.",
          _REPO4, _REPO4_FIX)

# ---- Job 5: impl-rate-limiter (hidden tests) ----
_REPO5 = {
    "README.md": ("# token bucket rate limiter\n\n"
                  "Implement TokenBucket in limiter.py.\n\n"
                  "    class TokenBucket(capacity, refill_per_sec, clock=time.monotonic):\n"
                  "        def allow(self, cost=1):\n\n"
                  "Rules:\n"
                  "- The bucket starts full (capacity tokens available).\n"
                  "- Available tokens grow at refill_per_sec per second according to clock() (float seconds).\n"
                  "- allow(cost) returns True and consumes cost tokens when available >= cost; otherwise it "
                  "returns False and consumes nothing.\n"
                  "- Available tokens never exceed capacity.\n"
                  "- allow() defaults to cost=1.\n"
                  "- clock is injectable for tests (a callable returning float seconds).\n"),
    "limiter.py": ("import time\n\n\n"
                   "class TokenBucket:\n"
                   "    def __init__(self, capacity, refill_per_sec, clock=time.monotonic):\n"
                   "        raise NotImplementedError('implement TokenBucket per the README')\n\n"
                   "    def allow(self, cost=1):\n"
                   "        raise NotImplementedError('implement TokenBucket per the README')\n"),
    "tests/__init__.py": "",
    "tests/test_smoke.py": (
        "import unittest\n\n\n"
        "class TestSmoke(unittest.TestCase):\n"
        "    def test_module_imports_and_class_exists(self):\n"
        "        import limiter\n"
        "        self.assertTrue(hasattr(limiter, 'TokenBucket'))\n"),
}
_REPO5_HIDDEN = {
    "tests/test_hidden.py": (
        "import unittest\n\n"
        "from limiter import TokenBucket\n\n\n"
        "class FakeClock:\n"
        "    def __init__(self):\n"
        "        self.t = 1000.0\n"
        "\n"
        "    def __call__(self):\n"
        "        return self.t\n\n\n"
        "class TestTokenBucket(unittest.TestCase):\n"
        "    def test_basic_allow_and_deplete(self):\n"
        "        c = FakeClock()\n"
        "        b = TokenBucket(capacity=5, refill_per_sec=1.0, clock=c)\n"
        "        self.assertTrue(b.allow())        # 5 -> 4\n"
        "        self.assertTrue(b.allow(3))       # 4 -> 1\n"
        "        self.assertFalse(b.allow(2))      # only 1 left\n"
        "        c.t += 2.0                        # +2 tokens\n"
        "        self.assertTrue(b.allow(2))       # 1 + 2 = 3 >= 2\n"
        "        self.assertFalse(b.allow(2))      # 1 left\n"
        "\n"
        "    def test_never_exceeds_capacity(self):\n"
        "        c = FakeClock()\n"
        "        b = TokenBucket(capacity=4, refill_per_sec=100.0, clock=c)\n"
        "        c.t += 1000.0\n"
        "        self.assertTrue(b.allow(4))\n"
        "        self.assertFalse(b.allow(1))\n"
        "\n"
        "    def test_partial_cost_not_consumed_on_deny(self):\n"
        "        c = FakeClock()\n"
        "        b = TokenBucket(capacity=2, refill_per_sec=0.0, clock=c)\n"
        "        self.assertFalse(b.allow(5))\n"
        "        self.assertTrue(b.allow(2))\n"
        "        self.assertFalse(b.allow(1))\n"
        "\n"
        "    def test_buckets_are_independent(self):\n"
        "        c = FakeClock()\n"
        "        a = TokenBucket(capacity=1, refill_per_sec=0.0, clock=c)\n"
        "        b = TokenBucket(capacity=1, refill_per_sec=0.0, clock=c)\n"
        "        self.assertTrue(a.allow())\n"
        "        self.assertTrue(b.allow())\n"
        "        self.assertFalse(a.allow())\n"
        "        self.assertFalse(b.allow())\n"),
}
_REPO5_FIX = {
    "limiter.py": ("import time\n\n\n"
                   "class TokenBucket:\n"
                   "    def __init__(self, capacity, refill_per_sec, clock=time.monotonic):\n"
                   "        self.capacity = float(capacity)\n"
                   "        self.refill_per_sec = float(refill_per_sec)\n"
                   "        self.clock = clock\n"
                   "        self.tokens = float(capacity)\n"
                   "        self.last = clock()\n\n"
                   "    def allow(self, cost=1):\n"
                   "        now = self.clock()\n"
                   "        self.tokens = min(self.capacity, self.tokens + self.refill_per_sec * (now - self.last))\n"
                   "        self.last = now\n"
                   "        if self.tokens >= cost:\n"
                   "            self.tokens -= cost\n"
                   "            return True\n"
                   "        return False\n"),
}
_repo_job("impl-rate-limiter",
          "Implement TokenBucket in limiter.py exactly per the README. The grading tests are not in the "
          "repository; write the implementation from the spec alone. tests/test_smoke.py only checks the "
          "module imports.",
          _REPO5, _REPO5_FIX, _REPO5_HIDDEN)

# ---- Job 6: impl-cache-ttl (hidden tests) ----
_REPO6 = {
    "README.md": ("# LRU cache with TTL\n\n"
                  "Implement LRUCache in cache.py.\n\n"
                  "    class LRUCache(capacity, clock=time.monotonic):\n"
                  "        def get(self, key):\n"
                  "        def put(self, key, value, ttl):\n\n"
                  "Rules:\n"
                  "- At most capacity entries. When a put would exceed capacity, evict the least recently used "
                  "LIVE entry (expired entries are removed on sight and do not count as used).\n"
                  "- get(key) returns the value, or None if the key is missing or expired (expiry checked with "
                  "clock()); an expired entry is removed.\n"
                  "- A get hit marks the entry most recently used.\n"
                  "- put(key, value, ttl) inserts or replaces; a replaced entry gets the new ttl and becomes "
                  "most recently used. ttl is in seconds, measured from clock() at put time.\n"
                  "- clock is injectable for tests (a callable returning float seconds).\n"),
    "cache.py": ("import time\n\n\n"
                 "class LRUCache:\n"
                 "    def __init__(self, capacity, clock=time.monotonic):\n"
                 "        raise NotImplementedError('implement LRUCache per the README')\n\n"
                 "    def get(self, key):\n"
                 "        raise NotImplementedError('implement LRUCache per the README')\n\n"
                 "    def put(self, key, value, ttl):\n"
                 "        raise NotImplementedError('implement LRUCache per the README')\n"),
    "tests/__init__.py": "",
    "tests/test_smoke.py": (
        "import unittest\n\n\n"
        "class TestSmoke(unittest.TestCase):\n"
        "    def test_module_imports_and_class_exists(self):\n"
        "        import cache\n"
        "        self.assertTrue(hasattr(cache, 'LRUCache'))\n"),
}
_REPO6_HIDDEN = {
    "tests/test_hidden.py": (
        "import unittest\n\n"
        "from cache import LRUCache\n\n\n"
        "class FakeClock:\n"
        "    def __init__(self):\n"
        "        self.t = 100.0\n"
        "\n"
        "    def __call__(self):\n"
        "        return self.t\n\n\n"
        "class TestLRUCache(unittest.TestCase):\n"
        "    def test_put_get(self):\n"
        "        c = FakeClock()\n"
        "        k = LRUCache(capacity=2, clock=c)\n"
        "        k.put('a', 1, ttl=10)\n"
        "        self.assertEqual(k.get('a'), 1)\n"
        "        self.assertIsNone(k.get('missing'))\n"
        "\n"
        "    def test_ttl_expiry(self):\n"
        "        c = FakeClock()\n"
        "        k = LRUCache(capacity=2, clock=c)\n"
        "        k.put('a', 1, ttl=5)\n"
        "        c.t += 4.9\n"
        "        self.assertEqual(k.get('a'), 1)\n"
        "        c.t += 0.2\n"
        "        self.assertIsNone(k.get('a'))\n"
        "\n"
        "    def test_lru_eviction(self):\n"
        "        c = FakeClock()\n"
        "        k = LRUCache(capacity=2, clock=c)\n"
        "        k.put('a', 1, ttl=100)\n"
        "        k.put('b', 2, ttl=100)\n"
        "        k.get('a')              # a is now most recently used\n"
        "        k.put('c', 3, ttl=100)  # evicts b (least recently used)\n"
        "        self.assertEqual(k.get('a'), 1)\n"
        "        self.assertIsNone(k.get('b'))\n"
        "        self.assertEqual(k.get('c'), 3)\n"
        "\n"
        "    def test_replace_refreshes_ttl_and_recency(self):\n"
        "        c = FakeClock()\n"
        "        k = LRUCache(capacity=2, clock=c)\n"
        "        k.put('a', 1, ttl=5)\n"
        "        k.put('b', 2, ttl=100)\n"
        "        c.t += 6\n"
        "        k.put('a', 10, ttl=100)     # replaces a with a fresh ttl; a becomes MRU\n"
        "        k.put('c', 3, ttl=100)      # evicts b (oldest live), not a\n"
        "        self.assertEqual(k.get('a'), 10)\n"
        "        self.assertIsNone(k.get('b'))\n"
        "        self.assertEqual(k.get('c'), 3)\n"),
}
_REPO6_FIX = {
    "cache.py": ("import time\n"
                 "from collections import OrderedDict\n\n\n"
                 "class _Entry:\n"
                 "    __slots__ = ('value', 'expiry')\n\n"
                 "    def __init__(self, value, expiry):\n"
                 "        self.value = value\n"
                 "        self.expiry = expiry\n\n\n"
                 "class LRUCache:\n"
                 "    def __init__(self, capacity, clock=time.monotonic):\n"
                 "        self.capacity = capacity\n"
                 "        self.clock = clock\n"
                 "        self.data = OrderedDict()   # key -> _Entry, MRU at end\n\n"
                 "    def _live(self, key):\n"
                 "        e = self.data.get(key)\n"
                 "        if e is None:\n"
                 "            return None\n"
                 "        if self.clock() >= e.expiry:\n"
                 "            del self.data[key]\n"
                 "            return None\n"
                 "        return e\n\n"
                 "    def get(self, key):\n"
                 "        e = self._live(key)\n"
                 "        if e is None:\n"
                 "            return None\n"
                 "        self.data.move_to_end(key)\n"
                 "        return e.value\n\n"
                 "    def put(self, key, value, ttl):\n"
                 "        if key in self.data:\n"
                 "            del self.data[key]\n"
                 "        elif len(self.data) >= self.capacity:\n"
                 "            for k in list(self.data.keys()):   # evict LRU live entry\n"
                 "                if self._live(k) is not None:\n"
                 "                    del self.data[k]\n"
                 "                    break\n"
                 "            else:\n"
                 "                self.data.clear()              # all remaining expired\n"
                 "        self.data[key] = _Entry(value, self.clock() + ttl)\n"),
}
_repo_job("impl-cache-ttl",
          "Implement LRUCache in cache.py exactly per the README. The grading tests are not in the "
          "repository; write the implementation from the spec alone. tests/test_smoke.py only checks the "
          "module imports.",
          _REPO6, _REPO6_FIX, _REPO6_HIDDEN)

# ---- Job 7: refactor-validate (old + new tests) ----
_REPO7 = {
    "README.md": ("# shipping discounts\n\napply_discount(price_cents, qty) applies a 5% discount from 10 "
                  "units. Inputs must be validated: price_cents must be an int >= 0, qty must be an int > 0; "
                  "anything else (including None, floats and strings) raises ValueError. The existing behaviour "
                  "for valid inputs must not change.\n"),
    "ship.py": ("def apply_discount(price_cents, qty):\n"
                "    pct = 5 if qty >= 10 else 0\n"
                "    return price_cents * qty * (100 - pct) // 100\n"),
    "tests/__init__.py": "",
    "tests/test_old.py": (
        "import unittest\n\n"
        "from ship import apply_discount\n\n\n"
        "class TestOldBehaviour(unittest.TestCase):\n"
        "    def test_no_discount(self):\n"
        "        self.assertEqual(apply_discount(1000, 5), 5000)\n"
        "\n"
        "    def test_discount_at_boundary(self):\n"
        "        self.assertEqual(apply_discount(1000, 10), 9500)\n"
        "\n"
        "    def test_discount_above(self):\n"
        "        self.assertEqual(apply_discount(250, 100), 23750)\n"),
    "tests/test_new.py": (
        "import unittest\n\n"
        "from ship import apply_discount\n\n\n"
        "class TestValidation(unittest.TestCase):\n"
        "    def test_negative_price_rejected(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            apply_discount(-1, 5)\n"
        "\n"
        "    def test_zero_qty_rejected(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            apply_discount(1000, 0)\n"
        "\n"
        "    def test_negative_qty_rejected(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            apply_discount(1000, -3)\n"
        "\n"
        "    def test_none_rejected(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            apply_discount(None, 5)\n"
        "        with self.assertRaises(ValueError):\n"
        "            apply_discount(1000, None)\n"
        "\n"
        "    def test_wrong_types_rejected(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            apply_discount(10.5, 5)\n"
        "        with self.assertRaises(ValueError):\n"
        "            apply_discount(1000, '3')\n"),
}
_REPO7_FIX = {
    "ship.py": ("def apply_discount(price_cents, qty):\n"
                "    if not isinstance(price_cents, int) or isinstance(price_cents, bool) or price_cents < 0:\n"
                "        raise ValueError('price_cents must be an int >= 0')\n"
                "    if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:\n"
                "        raise ValueError('qty must be an int > 0')\n"
                "    pct = 5 if qty >= 10 else 0\n"
                "    return price_cents * qty * (100 - pct) // 100\n"),
}
_repo_job("refactor-add-validation",
          "Add the input validation described in the README to ship.py without changing the behaviour for "
          "valid inputs. tests/test_old.py and tests/test_new.py must both pass. Do not change the tests.",
          _REPO7, _REPO7_FIX)

# ---- Job 8: refactor-extract-class (old + new tests) ----
_REPO8 = {
    "README.md": ("# row processor\n\nprocess(rows) validates, normalises, groups by id and renders a summary. "
                  "It must keep working exactly as before. Additionally, the same logic must be available as a "
                  "class Processor with a process(rows) method and helper methods named validate, normalise, "
                  "group, summarise and render (tests/test_new.py checks this). Refactor proc.py so both "
                  "interfaces work; the module-level function may delegate to the class.\n"),
    "proc.py": ("_rows_seen = 0\n\n\n"
                "def _validate(row):\n"
                "    if not isinstance(row, dict):\n"
                "        raise TypeError('row must be a dict')\n"
                "    if 'id' not in row:\n"
                "        raise ValueError('row missing id')\n"
                "    if 'amount' not in row:\n"
                "        raise ValueError('row missing amount')\n\n\n"
                "def _normalise(row):\n"
                "    return {'id': row['id'], 'amount': float(row['amount'])}\n\n\n"
                "def _group(rows):\n"
                "    groups = {}\n"
                "    for r in rows:\n"
                "        groups.setdefault(r['id'], []).append(r['amount'])\n"
                "    return groups\n\n\n"
                "def _summarise(groups):\n"
                "    return {k: (len(v), round(sum(v), 2)) for k, v in groups.items()}\n\n\n"
                "def _render(summary):\n"
                "    return '\\n'.join(f'{k}: {n} rows, {t:.2f}' for k, (n, t) in sorted(summary.items()))\n\n\n"
                "def process(rows):\n"
                "    global _rows_seen\n"
                "    _rows_seen += 1\n"
                "    for r in rows:\n"
                "        _validate(r)\n"
                "    norm = [_normalise(r) for r in rows]\n"
                "    return _render(_summarise(_group(norm)))\n"),
    "tests/__init__.py": "",
    "tests/test_old.py": (
        "import unittest\n\n"
        "from proc import process\n\n\n"
        "ROWS = [{'id': 'a', 'amount': 1}, {'id': 'a', 'amount': 2}, {'id': 'b', 'amount': 3.5}]\n\n\n"
        "class TestOldBehaviour(unittest.TestCase):\n"
        "    def test_output(self):\n"
        "        out = process(ROWS)\n"
        "        self.assertIn('a: 2 rows, 3.00', out)\n"
        "        self.assertIn('b: 1 rows, 3.50', out)\n"
        "\n"
        "    def test_validation_still_raises(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            process([{'amount': 1}])\n"),
    "tests/test_new.py": (
        "import unittest\n\n"
        "from proc import Processor, process\n\n\n"
        "ROWS = [{'id': 'a', 'amount': 1}, {'id': 'a', 'amount': 2}, {'id': 'b', 'amount': 3.5}]\n\n\n"
        "class TestProcessorClass(unittest.TestCase):\n"
        "    def test_class_process_matches_function(self):\n"
        "        p = Processor()\n"
        "        self.assertEqual(p.process(ROWS), process(ROWS))\n"
        "\n"
        "    def test_class_has_methods(self):\n"
        "        p = Processor()\n"
        "        for name in ('validate', 'normalise', 'group', 'summarise', 'render', 'process'):\n"
        "            self.assertTrue(callable(getattr(p, name, None)), f'Processor.{name} missing')\n"
        "\n"
        "    def test_class_validation(self):\n"
        "        p = Processor()\n"
        "        with self.assertRaises(ValueError):\n"
        "            p.process([{'amount': 1}])\n"),
}
_REPO8_FIX = {
    "proc.py": ("class Processor:\n"
                "    def validate(self, row):\n"
                "        if not isinstance(row, dict):\n"
                "            raise TypeError('row must be a dict')\n"
                "        if 'id' not in row:\n"
                "            raise ValueError('row missing id')\n"
                "        if 'amount' not in row:\n"
                "            raise ValueError('row missing amount')\n\n"
                "    def normalise(self, row):\n"
                "        return {'id': row['id'], 'amount': float(row['amount'])}\n\n"
                "    def group(self, rows):\n"
                "        groups = {}\n"
                "        for r in rows:\n"
                "            groups.setdefault(r['id'], []).append(r['amount'])\n"
                "        return groups\n\n"
                "    def summarise(self, groups):\n"
                "        return {k: (len(v), round(sum(v), 2)) for k, v in groups.items()}\n\n"
                "    def render(self, summary):\n"
                "        return '\\n'.join(f'{k}: {n} rows, {t:.2f}' for k, (n, t) in sorted(summary.items()))\n\n"
                "    def process(self, rows):\n"
                "        for r in rows:\n"
                "            self.validate(r)\n"
                "        norm = [self.normalise(r) for r in rows]\n"
                "        return self.render(self.summarise(self.group(norm)))\n\n\n"
                "_rows_seen = 0\n\n\n"
                "def process(rows):\n"
                "    global _rows_seen\n"
                "    _rows_seen += 1\n"
                "    return Processor().process(rows)\n"),
}
_repo_job("refactor-extract-class",
          "Refactor proc.py per the README so the class interface exists and the old behaviour is unchanged. "
          "tests/test_old.py and tests/test_new.py must both pass. Do not change the tests.",
          _REPO8, _REPO8_FIX)

# ---- Job 11: fix-and-extend (integration: bug fix + new feature) ----
_REPO11 = {
    "README.md": ("# stats\n\nmean(xs) is the arithmetic mean (raises ValueError on an empty list). "
                  "median(xs) must be implemented: the middle value for odd lengths, the mean of the two "
                  "middle values for even lengths, ValueError on empty. The current mean is broken; fix it "
                  "and implement median.\n"),
    "stats.py": ("def mean(xs):\n"
                 "    return sum(xs) / (len(xs) + 1)      # BUG\n\n\n"
                 "def median(xs):\n"
                 "    raise NotImplementedError('median is not implemented')\n"),
    "tests/__init__.py": "",
    "tests/test_old.py": (
        "import unittest\n\n"
        "from stats import mean\n\n\n"
        "class TestMean(unittest.TestCase):\n"
        "    def test_basic(self):\n"
        "        self.assertEqual(mean([1, 2, 3]), 2)\n"
        "\n"
        "    def test_single(self):\n"
        "        self.assertEqual(mean([4]), 4.0)\n"
        "\n"
        "    def test_empty_raises(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            mean([])\n"),
    "tests/test_new.py": (
        "import unittest\n\n"
        "from stats import median\n\n\n"
        "class TestMedian(unittest.TestCase):\n"
        "    def test_odd(self):\n"
        "        self.assertEqual(median([3, 1, 2]), 2)\n"
        "\n"
        "    def test_even(self):\n"
        "        self.assertEqual(median([4, 1, 3, 2]), 2.5)\n"
        "\n"
        "    def test_empty_raises(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            median([])\n"),
}
_REPO11_FIX = {
    "stats.py": ("def mean(xs):\n"
                 "    if not xs:\n"
                 "        raise ValueError('mean of empty list')\n"
                 "    return sum(xs) / len(xs)\n\n\n"
                 "def median(xs):\n"
                 "    if not xs:\n"
                 "        raise ValueError('median of empty list')\n"
                 "    s = sorted(xs)\n"
                 "    n = len(s)\n"
                 "    mid = n // 2\n"
                 "    if n % 2:\n"
                 "        return s[mid]\n"
                 "    return (s[mid - 1] + s[mid]) / 2\n"),
}
_repo_job("fix-and-extend",
          "Fix the bug in mean (see README and tests/test_old.py) and implement median per the README "
          "(tests/test_new.py). Both test files must pass. Do not change the tests.",
          _REPO11, _REPO11_FIX)

# ---- Job 12: migrate-and-test (integration: data migration + reader update) ----
_REPO12 = {
    "README.md": ("# records\n\ndata.RECORDS must be a list of dicts with keys id, name, qty (the old tuple "
                  "format is deprecated and must be migrated). reader.py must keep the same behaviour: "
                  "all_items() returns every record as a dict, by_id(i) returns the record or None. Both "
                  "test files must pass after the migration.\n"),
    "data.py": ("RECORDS = [\n"
                "    (1, 'alpha', 3),\n"
                "    (2, 'beta', 5),\n"
                "    (3, 'gamma', 1),\n"
                "]\n"),
    "reader.py": ("import data\n\n\n"
                  "def all_items():\n"
                  "    return [{'id': r[0], 'name': r[1], 'qty': r[2]} for r in data.RECORDS]\n\n\n"
                  "def by_id(i):\n"
                  "    for r in data.RECORDS:\n"
                  "        if r[0] == i:\n"
                  "            return {'id': r[0], 'name': r[1], 'qty': r[2]}\n"
                  "    return None\n"),
    "tests/__init__.py": "",
    "tests/test_data.py": (
        "import unittest\n\n"
        "import reader\n\n\n"
        "class TestReaderBehaviour(unittest.TestCase):\n"
        "    def test_all_items(self):\n"
        "        items = reader.all_items()\n"
        "        self.assertEqual(len(items), 3)\n"
        "        self.assertEqual(items[0], {'id': 1, 'name': 'alpha', 'qty': 3})\n"
        "\n"
        "    def test_by_id(self):\n"
        "        self.assertEqual(reader.by_id(2), {'id': 2, 'name': 'beta', 'qty': 5})\n"
        "        self.assertIsNone(reader.by_id(99))\n"),
    "tests/test_migration.py": (
        "import unittest\n\n"
        "import data\n\n\n"
        "class TestMigration(unittest.TestCase):\n"
        "    def test_records_are_dicts(self):\n"
        "        self.assertTrue(data.RECORDS, 'RECORDS is empty')\n"
        "        for r in data.RECORDS:\n"
        "            self.assertIsInstance(r, dict)\n"
        "            self.assertEqual(set(r.keys()), {'id', 'name', 'qty'})\n"
        "\n"
        "    def test_no_tuples_remain(self):\n"
        "        self.assertFalse(any(isinstance(r, tuple) for r in data.RECORDS))\n"),
}
_REPO12_FIX = {
    "data.py": ("RECORDS = [\n"
                "    {'id': 1, 'name': 'alpha', 'qty': 3},\n"
                "    {'id': 2, 'name': 'beta', 'qty': 5},\n"
                "    {'id': 3, 'name': 'gamma', 'qty': 1},\n"
                "]\n"),
    "reader.py": ("import data\n\n\n"
                  "def all_items():\n"
                  "    return [dict(r) for r in data.RECORDS]\n\n\n"
                  "def by_id(i):\n"
                  "    for r in data.RECORDS:\n"
                  "        if r['id'] == i:\n"
                  "            return dict(r)\n"
                  "    return None\n"),
}
_repo_job("migrate-and-test",
          "Migrate data.RECORDS to the dict format described in the README and update reader.py so all "
          "behaviour is unchanged. tests/test_data.py and tests/test_migration.py must both pass. "
          "Do not change the tests.",
          _REPO12, _REPO12_FIX)

# ---- env jobs (9, 10) ----
JOBS.append({"id": "report-vendor-audit", "cat": "env", "kind": "env", "env": VendorAuditEnv,
             "oracle": [("search_vendors", {"query": "spend"}),
                        ("read_vendor", {"id": "V-103"}), ("read_vendor", {"id": "V-111"}),
                        ("read_vendor", {"id": "V-107"}), ("read_vendor", {"id": "V-104"}),
                        ("read_vendor", {"id": "V-118"}), ("read_vendor", {"id": "V-106"}),
                        ("export_report", {"title": "Vendor audit", "markdown": (
                            "# Vendor audit\n\n"
                            "Top 3 by annual spend: V-103 (912400), V-111 (845200), V-107 (798600).\n"
                            "Contracts ending 2027-01-01 to 2027-03-31: V-104 ends 2027-02-28; "
                            "V-118 ends 2027-03-15.\n"
                            "Review flag Q1-2027: V-106.\n")})],
             "wrong": [("export_report", {"title": "Vendor audit", "markdown": (
                 "# Vendor audit\n\n"
                 "Top vendors: V-103 (912400), V-111 (845200), V-107 (798600), and V-115 (611300) too.\n"
                 "Contracts ending soon: V-104 ends 2027-02-28; V-118 ends 2027-03-15; "
                 "V-109 ends 2026-12-31; V-112 ends 2027-04-02.\n"
                 "Review flag Q1-2027: V-106. Also seen: Nordfalk Logistics.\n")})]})
JOBS.append({"id": "statebook-workflow", "cat": "env", "kind": "env", "env": StatebookEnv,
             "oracle": [("create_doc", {"title": "Q3 freight review"}),
                        ("create_doc", {"title": "Q4 freight review"}),
                        ("create_doc", {"title": "Annual summary"}),
                        ("submit_doc", {"id": "D-1"}), ("submit_doc", {"id": "D-2"}),
                        ("approve_doc", {"id": "D-1"}), ("reject_doc", {"id": "D-2"}),
                        ("export_summary", {})],
             "wrong": [("create_doc", {"title": "Q3 freight review"}),
                       ("create_doc", {"title": "Q4 freight review"}),
                       ("create_doc", {"title": "Annual summary"}),
                       ("submit_doc", {"id": "D-1"}), ("submit_doc", {"id": "D-2"}),
                       ("submit_doc", {"id": "D-3"}),
                       ("approve_doc", {"id": "D-1"}), ("approve_doc", {"id": "D-2"}),
                       ("export_summary", {})]})


# ----------------------------------------------------------------------------------------------
# run loop
# ----------------------------------------------------------------------------------------------
def run_env_job(a, job, key):
    env = job["env"]()
    s = agent_loop(a.base_url, key, a.model, a.effort, env.system, env.task, env.tools,
                   env.call, a.max_turns, a.max_tokens)
    passed, detail = env.grade()
    return passed, detail, s


def run_one(a, job, rep, key):
    if job["kind"] == "repo":
        passed, detail, s = run_repo_job(a, job, key)
    else:
        passed, detail, s = run_env_job(a, job, key)
    rec = {"job": job["id"], "cat": job["cat"], "rep": rep, "model": a.model, "effort": a.effort or "default",
           "ok": bool(passed), "detail": detail[:300], "wall_s": round(s["wall_s"], 2),
           "turns": s["turns"], "tool_calls": s["tool_calls"],
           "prompt_tokens": s["prompt_tokens"], "completion_tokens": s["completion_tokens"],
           "reasoning_tokens": s["reasoning_tokens"], "end": s["end"], "error": s["error"],
           "cap_hit": s["cap_hit"], "looped": s["looped"], "max_repeat_run": s["max_repeat_run"],
           "writes": s["writes"]}
    print(f"{time.strftime('%H:%M:%S')} {job['id']:22} r{rep} {'PASS' if passed else 'FAIL'} "
          f"wall {rec['wall_s']:6.1f}s turns {rec['turns']:2} calls {rec['tool_calls']:3} "
          f"ctok {rec['completion_tokens']:6} rtok {rec['reasoning_tokens']:6} {detail[:90]}", flush=True)
    return rec


def run(a):
    key = os.environ.get("VLLM_API_KEY", "")
    if not key:
        sys.exit("VLLM_API_KEY not set")
    jobs = [j for j in JOBS if not a.only or j["id"] in a.only.split(",")]
    if not jobs:
        sys.exit("no jobs match --only")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.label}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            x = json.loads(line)
            if not x.get("error"):
                done.add((x["rep"], x["job"]))
    with open(path, "a") as f:
        for rep in range(1, a.reps + 1):
            order = list(jobs)
            random.Random(1000 + rep).shuffle(order)
            for job in order:
                if (rep, job["id"]) in done:
                    continue
                rec = run_one(a, job, rep, key)
                f.write(json.dumps(rec) + "\n")
                f.flush()
    print(f"wrote {path}")


def analyze(dirs):
    recs = []
    for d in dirs:
        if os.path.isfile(d):
            files = [d]
        else:
            import glob
            files = sorted(glob.glob(os.path.join(d, "*.jsonl")))
        for p in files:
            for line in open(p):
                recs.append(json.loads(line))
    if not recs:
        print("no records")
        return
    groups = {}
    for r in recs:
        groups.setdefault((r["model"], r["effort"]), []).append(r)
    for (model, effort), rs in sorted(groups.items()):
        print(f"\n== {model} @ effort {effort} ({len(rs)} runs) ==")
        print(f"{'job':24} {'pass':>6} {'med wall':>9} {'ctok(sum)':>10} {'rtok(sum)':>10} {'turns':>6}")
        per_job = {}
        for jid in sorted({r["job"] for r in rs}):
            jr = [r for r in rs if r["job"] == jid]
            passes = [r for r in jr if r["ok"]]
            med = round(st.median([r["wall_s"] for r in passes]), 1) if passes else "-"
            ctok = sum(r["completion_tokens"] or 0 for r in jr)
            rtok = sum(r["reasoning_tokens"] or 0 for r in jr)
            turns = round(st.median([r["turns"] for r in jr]), 1)
            per_job[jid] = (len(passes), len(jr), med, ctok)
            print(f"{jid:24} {len(passes):>3}/{len(jr):<2} {str(med):>9} {ctok:>10} {rtok:>10} {turns:>6}")
        tot_pass = sum(v[0] for v in per_job.values())
        tot_n = sum(v[1] for v in per_job.values())
        print(f"{'TOTAL':24} {tot_pass:>3}/{tot_n:<2} "
              f"{sum(v[3] for v in per_job.values()):>10} "
              f"{sum(r['reasoning_tokens'] or 0 for r in rs):>10}")


# ----------------------------------------------------------------------------------------------
# selftest: no LLM. Repo jobs: buggy repo fails, fixed repo passes. Env jobs: oracle passes,
# wrong sequence fails. Validates the graders and the sandbox, not the tasks' fairness.
# ----------------------------------------------------------------------------------------------
def selftest():
    fails = 0
    for job in JOBS:
        jid = job["id"]
        if job["kind"] == "repo":
            buggy = {**job["repo"], **(job.get("hidden_tests") or {})}
            ok_buggy, d1 = grade_repo_files(job, buggy)
            fixed = {**job["repo"], **job["fix"], **(job.get("hidden_tests") or {})}
            ok_fixed, d2 = grade_repo_files(job, fixed)
            good = (not ok_buggy) and ok_fixed
            print(f"  {'ok ' if good else 'BAD'} {jid:24} buggy: {'FAIL' if not ok_buggy else 'PASS(!)'}; "
                  f"fixed: {'pass' if ok_fixed else 'FAIL(!)'}")
            if not good:
                fails += 1
                print(f"       buggy detail: {d1[:200]}\n       fixed detail: {d2[:200]}")
        else:
            env = job["env"]()
            for name, args in job["oracle"]:
                env.call(name, args)
            ok_o, d_o = env.grade()
            env2 = job["env"]()
            for name, args in job["wrong"]:
                env2.call(name, args)
            ok_w, d_w = env2.grade()
            good = ok_o and not ok_w
            print(f"  {'ok ' if good else 'BAD'} {jid:24} oracle: {'pass' if ok_o else 'FAIL(!)'} ({d_o[:60]}); "
                  f"wrong: {'fail' if not ok_w else 'PASS(!)'} ({d_w[:60]})")
            if not good:
                fails += 1
    # tamper check: grading restores the original test files even if the agent edited them
    job = next(j for j in JOBS if j["id"] == "fix-config-merge")
    tampered = {**job["repo"], **job["fix"]}
    tampered["tests/test_merge.py"] = ("import unittest\n"
                                       "class T(unittest.TestCase):\n"
                                       "    def test_x(self):\n"
                                       "        pass\n")
    ok_t, d_t = grade_repo_files(job, tampered)
    print(f"  {'ok ' if ok_t else 'BAD'} tamper check           restored-tests grading: "
          f"{'pass' if ok_t else 'FAIL(!)'} ({d_t[:60]})")
    if not ok_t:
        fails += 1
    print("selftest OK" if not fails else f"selftest FAILED ({fails})")
    return 1 if fails else 0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-url")
    p.add_argument("--model")
    p.add_argument("--effort", default=None, help="reasoning_effort sent via chat_template_kwargs")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--out", default="qh1-results")
    p.add_argument("--label", default="qh1")
    p.add_argument("--only", help="comma-separated job ids")
    p.add_argument("--max-turns", type=int, default=25)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--analyze", nargs="*")
    a = p.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if a.analyze is not None:
        analyze(a.analyze or [a.out])
        return
    if not a.base_url or not a.model:
        p.error("--base-url and --model are required for runs")
    run(a)


if __name__ == "__main__":
    main()