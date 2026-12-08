#!/usr/bin/env python3
"""qh2: Hermes-prompt agent benchmark for Qwen4-35B-A3B with and without LoRA adapters (8 Dec 2026).

The 12 jobs, repos, task text and graders are qh1.py's, imported (not copied), so they are
identical by construction.

What qh2 adds on top of qh1's minimal agent loop:
  - Hermes prompt mode: the system prompt and the 25 tool schemas captured from one real request
    of the installed Hermes Agent v0.21.5 (prepared by --prepare-hermes). Hermes's file and
    terminal tools are emulated on the job's repo (terminal and execute_code run in the
    network-less sandbox; file changes sync back). Every other Hermes tool answers
    "not available in this environment". Env jobs get Hermes's tools plus their own tools,
    and their own system text moves to the top of the user message.
  - Requests are shaped like Hermes's: top-level reasoning_effort, no max_tokens, no tool_choice,
    reasoning not echoed back in history (Hermes strips it for this provider), 60-turn cap
    (Hermes config agent.max_turns). Non-streaming (Hermes streams; the server does the same work).
  - Grading isolation: only the original tests/ files plus the hidden tests are graded; files the
    agent wrote under tests/ are dropped first (qh1 graded them too).
  - Every turn recorded (finish_reason, content, tool calls, usage, timestamps) and the full
    message list saved per run; each run's end is classified automatically.
  - Interleaved arms: per rep, jobs in a seeded order; per job, all arms back to back in a rotating
    order. Same seed per (job, rep, turn) for every arm. Futility stop fixed in advance.
  - Turn-1 probe mode, and an analysis mode that prints the pre-registered verdict plus validity.

Run rules (fixed before any graded run):
  - The test server listens on 127.0.0.1 only; the harness runs on the box. A run is invalid if
    the server's access log shows any client other than 127.0.0.1, or its stats show more than one
    running request, inside the run's window. Invalid runs are redone (--redo) before analysis.
  - Verdict (the user's rule): an adapter wins if it is faster on at least 9 of 12 jobs (median
    wall time of passing runs), fails no job that stock passes, and uses at least 15% fewer total
    output tokens. "Stock passes job J" = stock passed every compared rep of J; "the adapter fails
    J" = it failed at least one rep. Tokens over matched (job, rep) pairs.
  - Secondary (labelled as such, does not decide): total failed runs vs stock, Fisher exact p.

Usage:
  python3 -I qh2.py --selftest
  python3 -I qh2.py --smoke                                   # mock server, no GPU
  python3 -I qh2.py --prepare-hermes CAPTURE.jsonl OUT.json
  python3 -I qh2.py --block --base-url http://127.0.0.1:8001/v1 --hermes hermes_prompt.json \
      --arms stock-high:qwen4-35b-a3b:high:10,rdsm-rl-low:rdsm-rl:low:10,... --out DIR \
      [--futility harness-hub-xhigh:stock-high:2] [--only ids] [--redo FILE]
  python3 -I qh2.py --probe 200 --probe-job impl-rate-limiter --base-url ... --hermes ... --arms ... \
      --out DIR [--probe-caps harness-hub-xhigh:1800]
  python3 -I qh2.py --analyze DIR --stock stock-high [--server-log LOG]
"""
import argparse
import calendar
import datetime as dt
import difflib
import fnmatch
import gzip
import hashlib
import json
import math
import os
import posixpath
import random
import re
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import threading
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qh1  # noqa: E402  (jobs, graders, sandbox and chat client; unchanged)

QH1_SHA256 = "fb0b0dce8976b2cbbef88cce19b5af8980f3322807a32229353fc74c8d8d58c9"
REPO_ROOT = "/workspace/repo"
SCRATCH_ROOT = "/workspace/scratch"   # Hermes's scratch dir after substitution; TMPDIR points here
MAX_TURNS = 60
TOOL_OUT_CAP = 30000
FILE_TOOL_NAMES = {"read_file", "write_file", "patch", "search_files", "terminal", "execute_code"}
CLARIFY_UNAVAILABLE = "Clarify tool is not available in this execution context."
# Hermes v0.21.5 empty-reply recovery (agent/turn_empty_response.py, agent/conversation_loop.py), copied:
EMPTY_TOOL_RESPONSE_NUDGE = ("You just executed tool calls but returned an empty response. Please process the tool "
                             "results above and continue with the task.")
EMPTY_RETRY_BUDGET = 3          # empty_response_guard.DEFAULT_EMPTY_RETRY_BUDGET (no pricing for a custom provider)
THINKING_PREFILL_MAX = 2
_THINK_BLOCK_RX = re.compile(r"<(think|thinking|reasoning)>.*?(</\1>|$)", re.S | re.I)


def sha256_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ----------------------------------------------------------------------------------------------
# grading: isolated from files the agent wrote under tests/
# ----------------------------------------------------------------------------------------------
def grade_isolated(job, files):
    final = {k: v for k, v in files.items() if not k.startswith("tests/")}
    for name, content in job["repo"].items():
        if name.startswith("tests/"):
            final[name] = content
    for name, content in (job.get("hidden_tests") or {}).items():
        final[name] = content
    rc, out = qh1.repo_tests(final)
    passed = qh1.tests_passed(out, rc)
    ran = (re.findall(r"Ran \d+ tests?", out) or ["?"])[-1]
    return passed, f"{'tests pass' if passed else 'tests FAIL'} ({ran})" + ("" if passed else ": " + out[-600:])


# ----------------------------------------------------------------------------------------------
# read-write sandbox for the emulated terminal / execute_code
# ----------------------------------------------------------------------------------------------
def _materialize(files, d):
    for name, content in files.items():
        p = os.path.join(d, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)


def _open_perms(d):
    for root, dirs, fs in os.walk(d):
        os.chmod(root, 0o777)
        for x in fs:
            os.chmod(os.path.join(root, x), 0o666)


def _collect(d):
    out = {}
    for root, dirs, fs in os.walk(d):
        dirs[:] = [x for x in dirs if x not in ("__pycache__", ".pytest_cache")]
        for x in fs:
            if x.endswith((".pyc", ".pyo")):
                continue
            p = os.path.join(root, x)
            try:
                with open(p, "r", encoding="utf-8") as f:
                    out[os.path.relpath(p, d)] = f.read()
            except (UnicodeDecodeError, OSError):
                pass
    return out


def sandbox_rw(files, argv, timeout, aux_files=None, scratch=None):
    """Run argv in the sandbox with the repo mounted read-write at REPO_ROOT, the run's scratch dir at
    SCRATCH_ROOT and an aux dir at /hq. Returns (rc, output, repo_after, aux_after, scratch_after)."""
    os.makedirs(qh1.WORK, exist_ok=True)
    d = tempfile.mkdtemp(prefix="qh2-", dir=qh1.WORK)
    aux = tempfile.mkdtemp(prefix="qh2aux-", dir=qh1.WORK)
    scr = tempfile.mkdtemp(prefix="qh2scr-", dir=qh1.WORK)
    try:
        _materialize(files, d)
        _materialize(aux_files or {}, aux)
        _materialize(scratch or {}, scr)
        _open_perms(d)
        _open_perms(aux)
        _open_perms(scr)
        full = ["docker", "run", "--rm", "--network", "none", "--memory", "512m", "--memory-swap", "512m",
                "--cpus", "1", "--pids-limit", "64", "--read-only", "--tmpfs", "/tmp:rw,size=64m",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
                "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HOME=/tmp", "-e", f"TMPDIR={SCRATCH_ROOT}",
                "-v", f"{d}:{REPO_ROOT}:rw", "-v", f"{scr}:{SCRATCH_ROOT}:rw", "-v", f"{aux}:/hq:rw",
                "-w", REPO_ROOT, qh1.SANDBOX_IMAGE,
                "timeout", str(timeout)] + argv
        try:
            p = subprocess.run(full, capture_output=True, text=True, timeout=timeout + 30)
            rc, out = p.returncode, p.stdout + p.stderr
        except subprocess.TimeoutExpired:
            rc, out = 124, "sandbox timeout"
        return rc, out, _collect(d), _collect(aux), _collect(scr)
    finally:
        shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(aux, ignore_errors=True)
        shutil.rmtree(scr, ignore_errors=True)


def _truncate(text, cap=TOOL_OUT_CAP):
    if len(text) <= cap:
        return text
    head, tail = text[: cap // 3], text[-(2 * cap) // 3:]
    return f"{head}\n... [output truncated: {len(text) - cap} characters omitted] ...\n{tail}"


def _lint(path, content):
    if path.endswith(".py"):
        try:
            compile(content, path, "exec")
        except SyntaxError as e:
            return {"status": "error", "output": f"{path}:{e.lineno}: SyntaxError: {e.msg}"}
    elif path.endswith(".json"):
        try:
            json.loads(content)
        except ValueError as e:
            return {"status": "error", "output": f"{path}: invalid JSON: {e}"}
    return None


HERMES_TOOLS_SHIM = r'''
"""Minimal stand-in for Hermes's execute_code helpers, operating on the job repo."""
import fnmatch, json, os, re, subprocess
ROOT = "/workspace/repo"
def _p(path):
    path = str(path or ".")
    return path if os.path.isabs(path) else os.path.join(os.getcwd(), path)
def terminal(command, timeout=180, workdir=None, **kw):
    p = subprocess.run(command, shell=True, cwd=_p(workdir) if workdir else None, capture_output=True,
                       text=True, timeout=min(int(timeout or 180), 600))
    return {"output": p.stdout + p.stderr, "exit_code": p.returncode, "error": None}
def read_file(path, offset=1, limit=2000, **kw):
    try:
        lines = open(_p(path), encoding="utf-8").read().splitlines()
    except OSError as e:
        return {"error": f"File not found: {path}", "not_found": True}
    sel = lines[int(offset) - 1:int(offset) - 1 + int(limit)]
    return {"content": "\n".join(f"{i}|{l}" for i, l in enumerate(sel, int(offset))), "total_lines": len(lines)}
def write_file(path, content, **kw):
    q = _p(path); os.makedirs(os.path.dirname(q), exist_ok=True)
    open(q, "w", encoding="utf-8").write(content)
    return {"bytes_written": len(content.encode()), "verified": True}
def patch(path, old_string, new_string, replace_all=False, **kw):
    q = _p(path)
    try:
        c = open(q, encoding="utf-8").read()
    except OSError:
        return {"success": False, "error": f"File not found: {path}"}
    n = c.count(old_string)
    if n == 0:
        return {"success": False, "error": f"Could not find a match for old_string in {path}"}
    if n > 1 and not replace_all:
        return {"success": False, "error": f"Found {n} matches for old_string in {path}"}
    open(q, "w", encoding="utf-8").write(c.replace(old_string, new_string) if replace_all else c.replace(old_string, new_string, 1))
    return {"success": True, "files_modified": [q]}
def search_files(pattern, target="content", path=".", file_glob=None, limit=50, **kw):
    base = _p(path); out = []
    for root, dirs, fs in os.walk(base):
        for x in fs:
            f = os.path.join(root, x)
            if target == "files":
                if fnmatch.fnmatch(x, pattern):
                    out.append(f)
                continue
            if file_glob and not fnmatch.fnmatch(x, file_glob):
                continue
            try:
                for i, line in enumerate(open(f, encoding="utf-8").read().splitlines(), 1):
                    if re.search(pattern, line):
                        out.append({"path": f, "line_number": i, "content": line})
            except (OSError, UnicodeDecodeError):
                pass
    key = "files" if target == "files" else "matches"
    return {"total_count": len(out), key: out[:int(limit)]}
def __getattr__(name):
    def _unavailable(*a, **k):
        return {"error": f"{name} is not available in this environment."}
    return _unavailable
'''


# ----------------------------------------------------------------------------------------------
# emulated Hermes tools on a job repo
# ----------------------------------------------------------------------------------------------
class RepoTools:
    """Hermes file/terminal tools emulated on the job repo (graded) and the run's scratch dir (not graded)."""

    def __init__(self, files):
        self.stores = {"repo": files, "scratch": {}}   # files is mutated in place and graded afterwards
        self.roots = {"repo": REPO_ROOT, "scratch": SCRATCH_ROOT}
        self.known = {}             # (store, rel) -> content at the last full read/write by a file tool
        self.cwd = REPO_ROOT        # session cwd (absolute)
        self.writes = []            # repo paths changed by any tool

    @property
    def files(self):
        return self.stores["repo"]

    def _abs(self, store, rel):
        return self.roots[store] + ("/" + rel if rel else "")

    def _resolve(self, path, cwd=None):
        """Map an agent path to (store, rel); None if it is outside the repo and the scratch dir."""
        p = str(path if path not in (None, "") else ".").strip()
        if p.startswith("~"):
            return None
        if not p.startswith("/"):
            p = posixpath.join(cwd or self.cwd, p)
        p = posixpath.normpath(p)
        for store, root in self.roots.items():
            if p == root:
                return store, ""
            if p.startswith(root + "/"):
                return store, p[len(root) + 1:]
        return None

    def _is_dir(self, store, rel):
        return rel == "" or any(f.startswith(rel + "/") for f in self.stores[store])

    def _wrote(self, store, rel):
        if store == "repo" and rel not in self.writes:
            self.writes.append(rel)

    def _sync(self, store, new):
        cur = self.stores[store]
        for rel, content in new.items():
            if cur.get(rel) != content:
                cur[rel] = content
                self._wrote(store, rel)
        for rel in [r for r in cur if r not in new]:
            del cur[rel]
            self._wrote(store, rel)

    def call(self, name, args):
        args = args if isinstance(args, dict) else {}
        fn = getattr(self, "t_" + name, None)
        if fn is None:
            return {"error": f"{name} is not available in this environment."}
        try:
            return fn(args)
        except Exception as e:  # noqa: BLE001 - tool errors go back to the model, like Hermes
            return {"error": f"{type(e).__name__}: {e}"}

    def t_read_file(self, a):
        path = a.get("path")
        loc = self._resolve(path)
        base = {"content": "", "total_lines": 0, "file_size": 0, "truncated": False, "is_binary": False,
                "is_image": False}
        if loc is None or loc[1] not in self.stores[loc[0]]:
            if loc is not None and self._is_dir(*loc):
                return {**base, "error": f"{self._abs(*loc)} is a directory; use search_files to list it."}
            names = sorted(self.files)
            similar = difflib.get_close_matches(str(path), names, n=3, cutoff=0.5)
            return {**base, "error": f"File not found: {path}", "not_found": True,
                    "similar_files": [self._abs("repo", x) for x in similar]}
        store, rel = loc
        content = self.stores[store][rel]
        lines = content.splitlines()
        off = max(1, int(a.get("offset") or 1))
        lim = max(1, min(2000, int(a.get("limit") or 2000)))
        sel = lines[off - 1: off - 1 + lim]
        res = {**base, "content": "\n".join(f"{i}|{line}" for i, line in enumerate(sel, off)),
               "total_lines": len(lines), "file_size": len(content.encode("utf-8")), "not_found": False}
        if off - 1 + lim < len(lines):
            res["truncated"] = True
            res["hint"] = f"Use offset={off + lim} to continue reading."
        elif off == 1:
            self.known[loc] = content
        return res

    def t_write_file(self, a):
        path = a.get("path")
        loc = self._resolve(path)
        if loc is None or loc[1] == "":
            return {"error": f"write_file: {path} is outside the working and scratch directories of this task."}
        store, rel = loc
        content = a.get("content")
        content = content if isinstance(content, str) else json.dumps(content)
        cur = self.stores[store]
        if rel in cur and self.known.get(loc) != cur[rel]:
            return {"error": (f"Refusing to overwrite {path}: this task has no current full read/write of the file. "
                              "The file was NOT modified. Reload the current contents with read_file "
                              "(every page, for a file that needs offset/limit), merge the requested "
                              "change, then call write_file again. For small edits, prefer patch so "
                              "existing unrelated changes are preserved."),
                    "stale_write_blocked": True, "path": path, "resolved_path": self._abs(store, rel)}
        d = posixpath.dirname(rel)
        dirs_created = bool(d) and not self._is_dir(store, d)
        cur[rel] = content
        self.known[loc] = content
        self._wrote(store, rel)
        res = {"bytes_written": len(content.encode("utf-8")), "dirs_created": dirs_created, "verified": True}
        lint = _lint(rel, content)
        if lint:
            res["lint"] = lint
        res["resolved_path"] = self._abs(store, rel)
        res["files_modified"] = [self._abs(store, rel)]
        return res

    def t_patch(self, a):
        path = a.get("path")
        loc = self._resolve(path)
        old, new = a.get("old_string"), a.get("new_string")
        if loc is None or loc[1] not in self.stores[loc[0]]:
            return {"success": False, "error": f"File not found: {path}"}
        store, rel = loc
        if not isinstance(old, str) or not isinstance(new, str) or old == "":
            return {"success": False, "error": "old_string and new_string must be strings; old_string must not be empty"}
        if old == new:
            return {"success": False, "error": "new_string must differ from old_string"}
        c = self.stores[store][rel]
        n = c.count(old)
        if n == 0:
            # fuzzy fallback: match line by line ignoring leading/trailing whitespace
            ol = old.strip("\n").split("\n")
            cl = c.split("\n")
            hits = [i for i in range(len(cl) - len(ol) + 1)
                    if [x.strip() for x in cl[i:i + len(ol)]] == [x.strip() for x in ol]]
            if not hits:
                return {"success": False, "error": f"Could not find a match for old_string in {path}"}
            if len(hits) > 1 and not a.get("replace_all"):
                return {"success": False, "error": (f"Found {len(hits)} matches for old_string in {path}. "
                                                    "Include more context to make it unique, or set replace_all=true.")}
            for i in reversed(hits if a.get("replace_all") else hits[:1]):
                cl[i:i + len(ol)] = new.split("\n")
            newc = "\n".join(cl)
        else:
            if n > 1 and not a.get("replace_all"):
                return {"success": False, "error": (f"Found {n} matches for old_string in {path}. "
                                                    "Include more context to make it unique, or set replace_all=true.")}
            newc = c.replace(old, new) if a.get("replace_all") else c.replace(old, new, 1)
        diff = "".join(difflib.unified_diff(c.splitlines(True), newc.splitlines(True), f"a/{rel}", f"b/{rel}"))
        self.stores[store][rel] = newc
        self.known[loc] = newc
        self._wrote(store, rel)
        res = {"success": True, "diff": diff, "files_modified": [self._abs(store, rel)]}
        lint = _lint(rel, newc)
        if lint:
            res["lint"] = lint
        return res

    def t_search_files(self, a):
        pattern = str(a.get("pattern") or "")
        target = a.get("target") or "content"
        loc = self._resolve(a.get("path") or ".")
        if loc is None:
            return {"total_count": 0, "error": f"Path not found: {a.get('path')}"}
        store, rel = loc
        limit = max(1, int(a.get("limit") or 50))
        offset = max(0, int(a.get("offset") or 0))
        cur = self.stores[store]
        cand = sorted(f for f in cur if rel == "" or f == rel or f.startswith(rel + "/"))
        ab = lambda f: self._abs(store, f)  # noqa: E731
        if target == "files":
            hits = [f for f in cand if fnmatch.fnmatch(posixpath.basename(f), pattern) or fnmatch.fnmatch(f, pattern)]
            res = {"total_count": len(hits), "files": [ab(f) for f in hits[offset:offset + limit]]}
            if len(hits) > offset + limit:
                res["truncated"] = True
            return res
        try:
            rx = re.compile(pattern)
        except re.error as e:
            return {"total_count": 0, "error": f"Invalid regex pattern: {e}"}
        if a.get("file_glob"):
            cand = [f for f in cand if fnmatch.fnmatch(posixpath.basename(f), a["file_glob"])]
        matches, counts = [], {}
        for f in cand:
            for i, line in enumerate(cur[f].splitlines(), 1):
                if rx.search(line):
                    matches.append({"path": ab(f), "line_number": i, "content": line})
                    counts[ab(f)] = counts.get(ab(f), 0) + 1
        mode = a.get("output_mode") or "content"
        if mode == "files_only":
            fl = list(counts)
            return {"total_count": len(fl), "files": fl[offset:offset + limit]}
        if mode == "count":
            return {"total_count": sum(counts.values()), "counts": counts}
        res = {"total_count": len(matches), "matches": matches[offset:offset + limit]}
        if len(matches) > offset + limit:
            res["truncated"] = True
        return res

    def _run(self, argv, timeout, aux_files=None):
        rc, out, new_repo, aux, new_scr = sandbox_rw(self.files, argv, timeout, aux_files=aux_files,
                                                     scratch=self.stores["scratch"])
        self._sync("repo", new_repo)
        self._sync("scratch", new_scr)
        return rc, out, aux

    def t_terminal(self, a):
        cmd = a.get("command")
        if not isinstance(cmd, str) or not cmd.strip():
            return {"output": "", "exit_code": -1, "error": "Invalid command: expected a non-empty string", "status": "error"}
        if a.get("background"):
            return {"output": "", "exit_code": -1, "status": "error",
                    "error": "Background processes are not available in this environment; run the command in the foreground."}
        timeout = max(1, min(600, int(a.get("timeout") or 180)))
        wd = self.cwd
        if a.get("workdir"):
            loc = self._resolve(a["workdir"])
            wd = self._abs(*loc) if loc else self.cwd
        script = ('umask 000; cd "$1" 2>/dev/null || cd ' + REPO_ROOT + '; eval "$2"; __rc=$?; pwd > /hq/.cwd; exit $__rc')
        rc, out, aux = self._run(["bash", "-c", script, "_", wd, cmd], timeout)
        cwd_abs = (aux.get(".cwd") or wd).strip()
        if not a.get("workdir") and self._resolve(cwd_abs) is not None:
            self.cwd = cwd_abs
        return {"output": _truncate(out), "exit_code": rc, "error": None, "cwd": cwd_abs}

    def t_execute_code(self, a):
        code = a.get("code")
        if not isinstance(code, str) or not code.strip():
            return {"status": "error", "error": "code must be a non-empty string"}
        runner = ("import os, sys\nos.umask(0)\nsys.path.insert(0, '/hq')\nos.chdir(%r)\n"
                  "exec(compile(open('/hq/run_code.py').read(), '<execute_code>', 'exec'), {'__name__': '__main__'})\n"
                  % self.cwd)
        rc, out, _ = self._run(["python", "-I", "/hq/runner.py"], 300,
                               aux_files={"hermes_tools.py": HERMES_TOOLS_SHIM, "run_code.py": code,
                                          "runner.py": runner})
        return {"status": "success" if rc == 0 else "error", "output": _truncate(out), "exit_code": rc}

    def t_clarify(self, a):
        return {"error": CLARIFY_UNAVAILABLE}


class EnvToolsHermes:
    """Env jobs in Hermes mode: env tools go to the mock backend; Hermes's own tools are unavailable."""

    def __init__(self, env):
        self.env = env
        self.names = {t["function"]["name"] for t in env.tools}

    def call(self, name, args):
        if name in self.names:
            return self.env.call(name, args if isinstance(args, dict) else {})
        if name == "clarify":
            return {"error": CLARIFY_UNAVAILABLE}
        return {"error": f"{name} is not available in this environment."}


# ----------------------------------------------------------------------------------------------
# agent loop with per-turn records
# ----------------------------------------------------------------------------------------------
def seed_for(key, turn):
    return zlib.crc32(f"{key}|{turn}".encode()) & 0x7FFFFFFF


def agent_loop(base, key, model, effort, system, user, tools, exec_tool, max_turns, seed_key,
               max_tokens=None, effort_style="top-level"):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    s = {"wall_s": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
         "turns": 0, "tool_calls": 0, "end": None, "error": None, "cap_hit": False,
         "looped": False, "max_repeat_run": 1, "turn_log": [], "t_start": time.time(), "t_end": None}
    prev_sig, run = None, 1
    s["empty_recoveries"] = []
    s["backoff_s"] = 0.0
    post_tool_nudged, prefill_retries, empty_retries, zero_out_streak = False, 0, 0, 0
    for t in range(1, max_turns + 1):
        s["turns"] = t
        body = {"model": model, "messages": msgs, "tools": tools, "seed": seed_for(seed_key, t)}
        if effort:
            if effort_style == "template":
                body["chat_template_kwargs"] = {"reasoning_effort": effort}
            else:
                body["reasoning_effort"] = effort
        if max_tokens:
            body["max_tokens"] = max_tokens
        t0 = time.time()
        resp, err, wall = qh1.chat(base, key, body)
        s["wall_s"] += wall
        if err:
            time.sleep(3)
            resp, err, wall2 = qh1.chat(base, key, body)
            s["wall_s"] += wall2
            wall += wall2
            if err:
                s["error"] = err
                s["end"] = "error"
                s["turn_log"].append({"t": t, "t0": round(t0, 3), "wall": round(wall, 3), "error": err[:300]})
                break
        ch = resp["choices"][0]
        m = ch.get("message") or {}
        u = resp.get("usage") or {}
        rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        s["prompt_tokens"] += u.get("prompt_tokens") or 0
        s["completion_tokens"] += u.get("completion_tokens") or 0
        s["reasoning_tokens"] += rt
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
        content = m.get("content") or ""
        reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
        s["turn_log"].append({"t": t, "t0": round(t0, 3), "wall": round(wall, 3), "finish": ch.get("finish_reason"),
                              "ptok": u.get("prompt_tokens"), "ctok": u.get("completion_tokens"), "rtok": rt,
                              "content": content[:2000], "reasoning_chars": len(reasoning),
                              "calls": [{"name": c["name"], "args": c["raw"][:500]} for c in calls]})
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
            visible = _THINK_BLOCK_RX.sub("", content).strip()
            if not visible and ch.get("finish_reason") != "length":
                # Hermes's ladder for a reply with no visible text (for this provider: no streaming,
                # no fallback provider). Each step is recorded; the job only ends when it is exhausted.
                prior_was_tool = any(x.get("role") == "tool" for x in msgs[-5:])
                inline_think = bool(re.search(r"<think>|<thinking>|<reasoning>", content, re.I))
                has_reasoning = bool(reasoning) or inline_think
                zero_out_streak = zero_out_streak + 1 if not (u.get("completion_tokens") or 0) else 0
                step = None
                if prior_was_tool and not post_tool_nudged and not inline_think:
                    post_tool_nudged = True
                    msgs.append({"role": "assistant", "content": "(empty)"})
                    msgs.append({"role": "user", "content": EMPTY_TOOL_RESPONSE_NUDGE})
                    step = "post-tool-nudge"
                elif has_reasoning and prefill_retries < THINKING_PREFILL_MAX:
                    prefill_retries += 1      # Hermes appends a thinking-only row, then drops it from the
                    step = "thinking-prefill"  # wire copy (drop_thinking_only_and_merge_users): a resend
                elif empty_retries < EMPTY_RETRY_BUDGET and zero_out_streak < 2:
                    empty_retries += 1
                    wait = min(60.0, 5.0 * 2 ** (empty_retries - 1))   # jittered_backoff(n, 5, 60), jitter not modelled
                    s["backoff_s"] += wait
                    s["wall_s"] += wait
                    step = f"empty-retry-{empty_retries}"
                s["turn_log"][-1]["recovery"] = step or "exhausted"
                s["empty_recoveries"].append(step or "exhausted")
                if step:
                    continue
                s["end"] = "empty-final"
                msgs.append({"role": "assistant", "content": "(empty)"})
                break
            s["cap_hit"] = ch.get("finish_reason") == "length"
            s["end"] = "length" if s["cap_hit"] else "text-answer"
            msgs.append({"role": "assistant", "content": content})
            break
        post_tool_nudged, prefill_retries, empty_retries, zero_out_streak = False, 0, 0, 0
        msgs.append({"role": "assistant", "content": content, "tool_calls": [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["raw"]}}
            for c in calls]})
        for c in calls:
            s["tool_calls"] += 1
            out = exec_tool(c["name"], c["args"])
            msgs.append({"role": "tool", "tool_call_id": c["id"],
                         "content": out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)})
    else:
        s["end"] = "turn-cap"
    s["t_end"] = time.time()
    s["messages"] = msgs
    return s


def markup_rx(tool_names):
    names = "|".join(sorted(re.escape(n) for n in tool_names if n))
    return re.compile(r"<tool_call>|</tool_call>|<function=|<parameter=|<\|tool_call|"
                      r"\"name\"\s*:\s*\"(" + names + r")\"", re.I)


def classify(s, kind, env_finished, rx):
    if s["error"]:
        return "error"
    if s["end"] == "turn-cap":
        return "turn-cap"
    if s["cap_hit"]:
        return "cap"
    if s["end"] == "empty-final":
        return "empty-final"
    last = (s["turn_log"][-1].get("content") if s["turn_log"] else "") or ""
    if rx.search(last):
        return "markup-leak"
    if kind == "repo" and not s.get("writes"):
        return "no-engagement"
    if kind == "env" and not env_finished:
        return "no-engagement"
    return "done"


# ----------------------------------------------------------------------------------------------
# Hermes prompt
# ----------------------------------------------------------------------------------------------
def prepare_hermes(capture_path, out_path):
    req = json.loads(open(capture_path).readline())
    body = req["body"]
    system = body["messages"][0]["content"]
    m_cwd = re.search(r"^Current working directory: (.+)$", system, re.M)
    m_scr = re.search(r"^Scratch directory: (\S+)", system, re.M)
    m_prof = re.search(r"live under (\S+)/profiles/<name>/", system)
    assert m_cwd and m_scr and m_prof, "capture lacks the expected environment lines"
    subs = [(m_cwd.group(1), REPO_ROOT), (m_scr.group(1), "/workspace/scratch"),
            (m_prof.group(1) + "/profiles", "~/.hermes/profiles")]
    for old, new in subs:
        assert system.count(old) == 1, f"substitution target not unique: {old}"
        system = system.replace(old, new)
    assert all(old not in system for old, _ in subs), "capture path left in the prompt"
    out = {"captured_from": "one request from an installed Hermes Agent (fresh HERMES_HOME with a copy of "
                            "config.yaml, no memories)",
           "request_fields": sorted(k for k in body if k not in ("messages", "tools")),
           "reasoning_effort_sent_by_hermes": body.get("reasoning_effort"),
           "substitutions": [[o, n] for o, n in subs],
           "system": system, "tools": body["tools"]}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {out_path}: system {len(system)} chars, {len(body['tools'])} tools")


def load_hermes(path):
    h = json.load(open(path))
    h["sha256"] = sha256_file(path)
    h["tool_names"] = [t["function"]["name"] for t in h["tools"]]
    return h


# ----------------------------------------------------------------------------------------------
# one run
# ----------------------------------------------------------------------------------------------
def run_one(base, key, arm, job, rep, hermes):
    seed_key = f"{job['id']}|{rep}"
    if job["kind"] == "repo":
        files = dict(job["repo"])
        tools_obj = RepoTools(files)
        system, user, tools = hermes["system"], job["prompt"], hermes["tools"]
        s = agent_loop(base, key, arm["model"], arm["effort"], system, user, tools, tools_obj.call, MAX_TURNS, seed_key)
        s["writes"] = list(tools_obj.writes)
        passed, detail = grade_isolated(job, files)
        env_finished = None
        names = hermes["tool_names"]
    else:
        env = job["env"]()
        tools_obj = EnvToolsHermes(env)
        system = hermes["system"]
        user = env.system + "\n\n" + env.task
        tools = hermes["tools"] + env.tools
        s = agent_loop(base, key, arm["model"], arm["effort"], system, user, tools, tools_obj.call, MAX_TURNS, seed_key)
        s["writes"] = []
        passed, detail = env.grade()
        env_finished = (getattr(env, "report", None) is not None) or (getattr(env, "snapshot", None) is not None)
        names = hermes["tool_names"] + [t["function"]["name"] for t in env.tools]
    end_class = classify(s, job["kind"], env_finished, markup_rx(names))
    rec = {"label": arm["label"], "model": arm["model"], "effort": arm["effort"], "job": job["id"], "cat": job["cat"],
           "rep": rep, "ok": bool(passed), "detail": detail[:300], "wall_s": round(s["wall_s"], 2),
           "turns": s["turns"], "tool_calls": s["tool_calls"], "prompt_tokens": s["prompt_tokens"],
           "completion_tokens": s["completion_tokens"], "reasoning_tokens": s["reasoning_tokens"],
           "end": s["end"], "end_class": end_class, "error": s["error"], "cap_hit": s["cap_hit"],
           "looped": s["looped"], "max_repeat_run": s["max_repeat_run"], "writes": s["writes"],
           "empty_recoveries": s["empty_recoveries"], "backoff_s": s["backoff_s"],
           "t_start": round(s["t_start"], 3), "t_end": round(s["t_end"], 3), "hermes_sha256": hermes["sha256"],
           "turn_log": s["turn_log"]}
    transcript = {"label": arm["label"], "job": job["id"], "rep": rep, "messages": s["messages"]}
    return rec, transcript


def parse_arms(spec):
    arms = []
    for part in spec.split(","):
        label, model, effort, reps = part.split(":")
        arms.append({"label": label, "model": model, "effort": effort or None, "reps": int(reps)})
    return arms


def load_records(out):
    recs = []
    for name in sorted(os.listdir(out)):
        if name.endswith(".jsonl") and name not in ("probe.jsonl",):
            with open(os.path.join(out, name)) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        recs.append(json.loads(line))
    return recs


def write_rec(out, rec, transcript):
    with open(os.path.join(out, f"{rec['label']}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    with gzip.open(os.path.join(out, "transcripts.jsonl.gz"), "at", encoding="utf-8") as g:
        g.write(json.dumps(transcript, ensure_ascii=False) + "\n")


def print_rec(rec):
    print(f"{time.strftime('%H:%M:%S')} {rec['label']:18} {rec['job']:24} r{rec['rep']:<2} "
          f"{'PASS' if rec['ok'] else 'FAIL'} wall {rec['wall_s']:7.1f}s turns {rec['turns']:2} calls "
          f"{rec['tool_calls']:3} ctok {rec['completion_tokens']:6} rtok {rec['reasoning_tokens']:6} "
          f"{rec['end_class']:13} {rec['detail'][:60]}", flush=True)


def block(a):
    key = os.environ.get("VLLM_API_KEY", "")
    if not key:
        sys.exit("VLLM_API_KEY not set")
    assert sha256_file(os.path.join(HERE, "qh1.py")) == QH1_SHA256, "qh1.py differs from the version qh2 was tested with"
    hermes = load_hermes(a.hermes)
    arms = parse_arms(a.arms)
    jobs = [j for j in qh1.JOBS if not a.only or j["id"] in a.only.split(",")]
    os.makedirs(a.out, exist_ok=True)
    if a.redo:
        keys = json.load(open(a.redo))
        by_label = {x["label"]: x for x in arms}
        for label, jid, rep in keys:
            job = next(j for j in qh1.JOBS if j["id"] == jid)
            rec, tr = run_one(a.base_url, key, by_label[label], job, rep, hermes)
            rec["redo"] = True
            write_rec(a.out, rec, tr)
            print_rec(rec)
        return
    done = {(r["label"], r["job"], r["rep"]) for r in load_records(a.out) if not r.get("error")}
    fut_path = os.path.join(a.out, "futility.json")
    stopped = set()
    if os.path.exists(fut_path):
        fj = json.load(open(fut_path))
        if fj.get("stopped"):
            stopped.add(fj["arm"])
    fut = a.futility.split(":") if a.futility else None
    for rep in range(1, max(x["reps"] for x in arms) + 1):
        order = list(jobs)
        random.Random(1000 + rep).shuffle(order)
        for ji, job in enumerate(order):
            active = [x for x in arms if rep <= x["reps"] and x["label"] not in stopped]
            if not active:
                continue
            k = (rep + ji) % len(active)
            for arm in active[k:] + active[:k]:
                if (arm["label"], job["id"], rep) in done:
                    continue
                rec, tr = run_one(a.base_url, key, arm, job, rep, hermes)
                write_rec(a.out, rec, tr)
                print_rec(rec)
        if fut and rep == int(fut[2]) and not os.path.exists(fut_path):
            arm_l, ref_l = fut[0], fut[1]
            recs = latest(load_records(a.out))
            pairs = [(j, r) for (lab, j, r) in recs if lab == arm_l and r <= rep and (ref_l, j, r) in recs]
            arm_c = sum(recs[(arm_l, j, r)]["completion_tokens"] for j, r in pairs)
            ref_c = sum(recs[(ref_l, j, r)]["completion_tokens"] for j, r in pairs)
            stop = arm_c > ref_c
            json.dump({"arm": arm_l, "ref": ref_l, "after_rep": rep, "pairs": len(pairs), "arm_ctok": arm_c,
                       "ref_ctok": ref_c, "rule": "stop if arm output tokens exceed ref on the same pairs",
                       "stopped": stop, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, open(fut_path, "w"), indent=1)
            print(f"FUTILITY {arm_l}: {arm_c} vs {ref_l} {ref_c} over {len(pairs)} pairs -> "
                  f"{'STOP' if stop else 'continue'}", flush=True)
            if stop:
                stopped.add(arm_l)
    print("BLOCK DONE", flush=True)


def probe(a):
    key = os.environ.get("VLLM_API_KEY", "")
    if not key:
        sys.exit("VLLM_API_KEY not set")
    hermes = load_hermes(a.hermes)
    arms = parse_arms(a.arms)
    job = next(j for j in qh1.JOBS if j["id"] == a.probe_job)
    caps = {}
    for part in (a.probe_caps or "").split(","):
        if part:
            lab, sec = part.split(":")
            caps[lab] = float(sec)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "probe.jsonl")
    done, spent = set(), {x["label"]: 0.0 for x in arms}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done.add((r["label"], r["i"]))
            spent[r["label"]] += r.get("wall") or 0
    if job["kind"] == "repo":
        user, tools = job["prompt"], hermes["tools"]
    else:
        env = job["env"]()
        user, tools = env.system + "\n\n" + env.task, hermes["tools"] + env.tools
    with open(path, "a") as f:
        for i in range(1, a.probe + 1):
            k = i % len(arms)
            for arm in arms[k:] + arms[:k]:
                if (arm["label"], i) in done or spent[arm["label"]] > caps.get(arm["label"], 1e18):
                    continue
                body = {"model": arm["model"], "messages": [{"role": "system", "content": hermes["system"]},
                                                            {"role": "user", "content": user}],
                        "tools": tools, "seed": seed_for(f"probe|{job['id']}", i)}
                if arm["effort"]:
                    body["reasoning_effort"] = arm["effort"]
                t0 = time.time()
                resp, err, wall = qh1.chat(a.base_url, key, body)
                spent[arm["label"]] += wall
                rec = {"label": arm["label"], "i": i, "t0": round(t0, 3), "wall": round(wall, 3), "error": err}
                if not err:
                    ch = resp["choices"][0]
                    m = ch.get("message") or {}
                    u = resp.get("usage") or {}
                    rec.update({"finish": ch.get("finish_reason"), "content": (m.get("content") or "")[:2000],
                                "reasoning_chars": len(m.get("reasoning_content") or m.get("reasoning") or ""),
                                "calls": [(tc.get("function") or {}).get("name") for tc in m.get("tool_calls") or []],
                                "ptok": u.get("prompt_tokens"), "ctok": u.get("completion_tokens"),
                                "rtok": (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0})
                f.write(json.dumps(rec) + "\n")
                f.flush()
            if i % 20 == 0:
                print(f"{time.strftime('%H:%M:%S')} probe {i}/{a.probe} spent " +
                      ", ".join(f"{k2} {v:.0f}s" for k2, v in spent.items()), flush=True)
    print("PROBE DONE", flush=True)


# ----------------------------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------------------------
def latest(recs):
    out = {}
    for r in recs:
        out[(r["label"], r["job"], r["rep"])] = r     # file order: a redo appends after the original
    return out


def _iso_epoch(s):
    d = dt.datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")
    frac = float("0." + s[20:26]) if len(s) > 20 and s[19] == "." else 0.0
    return calendar.timegm(d.timetuple()) + frac


def parse_server_log(path):
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    access, ticks = [], []
    for line in open(path, errors="replace"):
        line = ansi.sub("", line)
        m = re.match(r"^(\d{4}-\d\d-\d\dT\S+)\s", line)
        if not m:
            continue
        ts = _iso_epoch(m.group(1))
        ma = re.search(r"HTTP response client=([0-9a-fA-F.:]+?):\d+ method=(\S+) uri=\"([^\"]+)\"", line)
        if ma:
            access.append((ts, ma.group(1), ma.group(2), ma.group(3)))
        mt = re.search(r"Reqs Running: (\d+), Waiting: (\d+)", line)
        if mt:
            ticks.append((ts, int(mt.group(1)), int(mt.group(2))))
    return access, ticks


def validity(recs, access, ticks):
    bad = {}
    for k, r in recs.items():
        t0, t1 = r["t_start"] - 1, r["t_end"] + 1
        foreign = [x for x in access if t0 <= x[0] <= t1 and x[1] != "127.0.0.1"]
        busy = [x for x in ticks if t0 <= x[0] <= t1 and (x[1] >= 2 or x[2] >= 1)]
        if foreign or busy:
            bad[k] = {"foreign": len(foreign), "busy_ticks": len(busy)}
    return bad


def fisher_two_sided(a, b, c, d):
    """2x2 table [[a, b], [c, d]]; two-sided Fisher exact p."""
    n = a + b + c + d
    r1, c1 = a + b, a + c

    def p(x):
        return math.comb(r1, x) * math.comb(n - r1, c1 - x) / math.comb(n, c1)
    p0 = p(a)
    lo, hi = max(0, c1 - (n - r1)), min(r1, c1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= p0 * (1 + 1e-9)))


def analyze(a):
    recs = latest(load_records(a.analyze))
    lines = []
    out = lines.append
    out(f"# Benchmark analysis ({time.strftime('%Y-%m-%d %H:%M')})\n")
    out(f"Records (latest per arm/job/rep): {len(recs)}")
    if a.server_log:
        access, ticks = parse_server_log(a.server_log)
        bad = validity(recs, access, ticks)
        clients = sorted({x[1] for x in access})
        out(f"Server log: {len(access)} access lines, clients {clients}, {len(ticks)} stats ticks, "
            f"max running {max([t[1] for t in ticks] or [0])}")
        out(f"Invalid runs (foreign client or >1 running inside the run window): {len(bad)}")
        for k, v in sorted(bad.items()):
            out(f"  - {k}: {v}")
        if bad:
            with open(os.path.join(a.analyze, "invalid.json"), "w") as f:
                json.dump([list(k) for k in sorted(bad)], f)
    errors = [k for k, r in recs.items() if r.get("error")]
    out(f"Runs ending in a transport error: {len(errors)} {errors[:10]}")
    labels = sorted({k[0] for k in recs})
    jobs = sorted({k[1] for k in recs})
    stock = a.stock
    fut = os.path.join(a.analyze, "futility.json")
    if os.path.exists(fut):
        out(f"Futility check: {json.load(open(fut))}")
    out("")
    for lab in labels:
        rs = [r for k, r in recs.items() if k[0] == lab]
        out(f"## {lab} ({len(rs)} runs, model {rs[0]['model']}, effort {rs[0]['effort']})\n")
        out("| job | pass | median wall (passing) | ctok sum | rtok sum | median turns | end classes |")
        out("|---|---|---|---|---|---|---|")
        for j in jobs:
            jr = [r for r in rs if r["job"] == j]
            if not jr:
                continue
            ps = [r for r in jr if r["ok"]]
            med = f"{st.median([r['wall_s'] for r in ps]):.1f}" if ps else "-"
            ec = {}
            for r in jr:
                ec[r["end_class"]] = ec.get(r["end_class"], 0) + 1
            out(f"| {j} | {len(ps)}/{len(jr)} | {med} | {sum(r['completion_tokens'] for r in jr)} | "
                f"{sum(r['reasoning_tokens'] for r in jr)} | {st.median([r['turns'] for r in jr]):.1f} | "
                f"{', '.join(f'{k2} {v}' for k2, v in sorted(ec.items()))} |")
        er = [r for r in rs if r.get("empty_recoveries")]
        steps = {}
        for r in er:
            for x in r["empty_recoveries"]:
                steps[x] = steps.get(x, 0) + 1
        out(f"| TOTAL | {sum(r['ok'] for r in rs)}/{len(rs)} | {st.median([r['wall_s'] for r in rs]):.1f} (all runs) | "
            f"{sum(r['completion_tokens'] for r in rs)} | {sum(r['reasoning_tokens'] for r in rs)} | | |\n")
        out(f"Empty replies needing Hermes's recovery ladder: {len(er)} runs; steps {steps}; "
            f"of those runs passed {sum(r['ok'] for r in er)}/{len(er)}\n")
    if stock in labels:
        out("## Verdict against the fixed rule (pre-registered reading)\n")
        out("| arm | reps compared | faster on | regressions (jobs) | output tokens vs stock | verdict | "
            "failed runs arm / stock (Fisher p, secondary) |")
        out("|---|---|---|---|---|---|---|")
        for lab in labels:
            if lab == stock:
                continue
            arm_keys = [k for k in recs if k[0] == lab]
            reps = sorted({k[2] for k in arm_keys})
            faster, regress = 0, []
            for j in jobs:
                ar = [recs[k] for k in arm_keys if k[1] == j]
                sr = [recs[(stock, j, r)] for r in reps if (stock, j, r) in recs]
                if not ar or not sr:
                    continue
                ap, sp = [r["wall_s"] for r in ar if r["ok"]], [r["wall_s"] for r in sr if r["ok"]]
                if ap and sp and st.median(ap) < st.median(sp):
                    faster += 1
                if all(r["ok"] for r in sr) and any(not r["ok"] for r in ar):
                    regress.append(f"{j} ({sum(r['ok'] for r in ar)}/{len(ar)})")
            pairs = [k for k in arm_keys if (stock, k[1], k[2]) in recs]
            ac = sum(recs[k]["completion_tokens"] for k in pairs)
            sc = sum(recs[(stock, k[1], k[2])]["completion_tokens"] for k in pairs)
            delta = (ac / sc - 1) * 100 if sc else float("nan")
            win = faster >= 9 and not regress and delta <= -15
            af = sum(not recs[k]["ok"] for k in pairs)
            sf = sum(not recs[(stock, k[1], k[2])]["ok"] for k in pairs)
            p = fisher_two_sided(af, len(pairs) - af, sf, len(pairs) - sf)
            out(f"| {lab} | {reps[0]}-{reps[-1]} | {faster}/{len(jobs)} {'PASS' if faster >= 9 else 'FAIL'} | "
                f"{len(regress)} {'PASS' if not regress else 'FAIL: ' + '; '.join(regress)} | "
                f"{ac} vs {sc} ({delta:+.1f}%) {'PASS' if delta <= -15 else 'FAIL'} | "
                f"{'WINS' if win else 'loses'} | {af} / {sf} of {len(pairs)} (p={p:.3f}) |")
        out("")
    pp = os.path.join(a.analyze, "probe.jsonl")
    if os.path.exists(pp):
        pr = [json.loads(x) for x in open(pp)]
        out("## Turn-1 probe\n")
        out("| arm | requests | errors | ended turn 1 without a tool call | finish reasons | median wall | "
            "median ctok |")
        out("|---|---|---|---|---|---|---|")
        for lab in sorted({r["label"] for r in pr}):
            rs = [r for r in pr if r["label"] == lab]
            ok = [r for r in rs if not r.get("error")]
            nocall = [r for r in ok if not r.get("calls")]
            fr = {}
            for r in ok:
                fr[r.get("finish")] = fr.get(r.get("finish"), 0) + 1
            out(f"| {lab} | {len(rs)} | {len(rs) - len(ok)} | {len(nocall)} | {fr} | "
                f"{st.median([r['wall'] for r in ok]) if ok else '-'} | {st.median([r['ctok'] for r in ok]) if ok else '-'} |")
        for lab in sorted({r["label"] for r in pr}):
            ex = [r for r in pr if r["label"] == lab and not r.get("error") and not r.get("calls")][:3]
            for r in ex:
                out(f"- {lab} #{r['i']} ({r['finish']}, {r['ctok']} ctok): {r['content'][:300]!r}")
    text = "\n".join(lines)
    with open(os.path.join(a.analyze, "report.md"), "w") as f:
        f.write(text + "\n")
    print(text)


# ----------------------------------------------------------------------------------------------
# selftest (no LLM) and mock-server smoke test (no GPU)
# ----------------------------------------------------------------------------------------------
def selftest():
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"  {'ok ' if ok else 'BAD'} {what}" + (f"  [{detail}]" if detail and not ok else ""))
        if not ok:
            fails += 1
    check(sha256_file(os.path.join(HERE, "qh1.py")) == QH1_SHA256, "qh1.py matches the tested version")
    for job in qh1.JOBS:
        if job["kind"] == "repo":
            buggy = dict(job["repo"])
            fixed = {**job["repo"], **job["fix"]}
            ob, d1 = grade_isolated(job, buggy)
            of, d2 = grade_isolated(job, fixed)
            check((not ob) and of, f"isolated grader {job['id']}: buggy fails, fixed passes", d1[:80] + " | " + d2[:80])
        else:
            env = job["env"]()
            for n, ar in job["oracle"]:
                env.call(n, ar)
            env2 = job["env"]()
            for n, ar in job["wrong"]:
                env2.call(n, ar)
            check(env.grade()[0] and not env2.grade()[0], f"env grader {job['id']}: oracle passes, wrong fails")
    job = next(j for j in qh1.JOBS if j["id"] == "impl-rate-limiter")
    scratch = {**job["repo"], **job["fix"], "tests/test_scratch.py": (
        "import unittest\nclass T(unittest.TestCase):\n    def test_fail(self):\n        self.fail('agent scratch')\n")}
    ok_iso, _ = grade_isolated(job, scratch)
    ok_old, _ = qh1.grade_repo_files(job, scratch)
    check(ok_iso and not ok_old, "isolation: an agent-written failing test no longer fails a correct solution "
                                 "(qh1 grader fails it, qh2 passes it)")
    tamper = {**job["repo"], **job["fix"], "tests/test_smoke.py": "raise SystemExit(0)\n"}
    check(grade_isolated(job, tamper)[0], "tamper: edited original test is restored before grading")
    # emulated tools
    t = RepoTools(dict(job["repo"]))
    r = t.call("read_file", {"path": "limiter.py"})
    check(r.get("content", "").startswith("1|import time") and r["total_lines"] == 9, "read_file LINE|CONTENT format",
          str(r)[:120])
    r = t.call("read_file", {"path": "limitr.py"})
    check(r.get("not_found") and "/workspace/repo/limiter.py" in r.get("similar_files", []), "read_file not-found hint")
    t2 = RepoTools(dict(job["repo"]))
    r = t2.call("write_file", {"path": "limiter.py", "content": "x = 1\n"})
    check(r.get("stale_write_blocked") and t2.files["limiter.py"] == job["repo"]["limiter.py"],
          "write_file refuses an unread existing file")
    t2.call("read_file", {"path": "/workspace/repo/limiter.py"})
    r = t2.call("write_file", {"path": "/workspace/repo/limiter.py", "content": job["fix"]["limiter.py"]})
    check(r.get("verified") and t2.files["limiter.py"] == job["fix"]["limiter.py"] and "limiter.py" in t2.writes,
          "write_file after read_file (absolute path)")
    r = t2.call("write_file", {"path": "new/mod.py", "content": "def f(:\n"})
    check(r.get("dirs_created") and r.get("lint", {}).get("status") == "error", "write_file new dir + lint error")
    r = t2.call("patch", {"path": "limiter.py", "old_string": "        self.last = now",
                          "new_string": "        self.last = now  # refreshed"})
    check(r.get("success") and "# refreshed" in t2.files["limiter.py"] and r["diff"].startswith("--- a/limiter.py"),
          "patch exact + unified diff")
    r = t2.call("patch", {"path": "limiter.py", "old_string": "if self.tokens >= cost:\n   self.tokens -= cost",
                          "new_string": "        if self.tokens >= cost:\n            self.tokens -= cost  # x"})
    check(r.get("success") and "# x" in t2.files["limiter.py"], "patch fuzzy (indentation-insensitive)", str(r)[:120])
    r = t2.call("search_files", {"pattern": "NotImplementedError", "path": "."})
    check(r.get("total_count") == 0, "search_files content (fix removed the stub)", str(r)[:120])
    r = t2.call("search_files", {"pattern": "*.py", "target": "files"})
    check("/workspace/repo/tests/test_smoke.py" in r.get("files", []), "search_files files mode")
    r = t2.call("terminal", {"command": "python -m unittest discover -s tests -t . 2>&1 | tail -1; echo made > made.txt"})
    check(r.get("exit_code") == 0 and "OK" in r.get("output", "") and t2.files.get("made.txt") == "made\n",
          "terminal runs in the sandbox and syncs new files back", str(r)[:200])
    r = t2.call("terminal", {"command": "cd tests"})
    r2 = t2.call("terminal", {"command": "pwd"})
    check(r2.get("output", "").strip() == "/workspace/repo/tests" and t2.cwd == "/workspace/repo/tests",
          "terminal cwd persists",
          str(r2)[:120])
    r = t2.call("execute_code", {"code": "from hermes_tools import write_file, read_file\n"
                                         "write_file('/workspace/repo/viaexec.txt', 'hi')\n"
                                         "print(read_file('/workspace/repo/limiter.py')['total_lines'])"})
    check(r.get("exit_code") == 0 and t2.files.get("viaexec.txt") == "hi", "execute_code shim writes sync back",
          str(r)[:200])
    t2.call("terminal", {"command": "cd /workspace/repo"})
    r = t2.call("write_file", {"path": "/workspace/scratch/probe.py",
                               "content": "import sys, tempfile\nsys.path.insert(0, '/workspace/repo')\nimport limiter\n"
                                          "print('scratch ok', tempfile.gettempdir())\n"})
    r2 = t2.call("terminal", {"command": "python /workspace/scratch/probe.py; mkdir -p $TMPDIR/sub && echo x > $TMPDIR/sub/y"})
    r3 = t2.call("execute_code", {"code": "import os\nos.makedirs('/workspace/scratch/z', exist_ok=True)\n"
                                          "open('/workspace/scratch/z/w.txt','w').write('1')\nprint('ok')"})
    check(r.get("verified") and "scratch ok /workspace/scratch" in r2.get("output", "")
          and t2.stores["scratch"].get("sub/y") == "x\n" and t2.stores["scratch"].get("z/w.txt") == "1"
          and "probe.py" not in t2.files and r3.get("exit_code") == 0,
          "scratch dir: file tools + terminal + execute_code, persistent, TMPDIR, not in the graded repo",
          str(r2)[:200] + str(r3)[:200])
    check("not available" in t2.call("web_search", {"query": "x"}).get("error", ""), "other Hermes tools unavailable")
    check(t2.call("clarify", {"questions": []}).get("error") == CLARIFY_UNAVAILABLE, "clarify unavailable text")
    rx = markup_rx(["read_file", "terminal"])
    check(bool(rx.search('<tool_call>\n{"name": "read_file"')) and not rx.search("I implemented TokenBucket."),
          "markup-leak detector")
    s = {"error": None, "end": "text-answer", "cap_hit": False, "turn_log": [{"content": "Done."}], "writes": []}
    check(classify(s, "repo", None, rx) == "no-engagement", "classifier: repo run with no writes = no-engagement")
    check(fisher_two_sided(0, 10, 10, 0) < 0.001 and abs(fisher_two_sided(1, 9, 1, 9) - 1.0) < 1e-9, "Fisher exact")
    print("selftest OK" if not fails else f"selftest FAILED ({fails})")
    return 1 if fails else 0


def smoke():
    """End-to-end through a scripted mock OpenAI server: a passing repo run, a no-engagement run,
    a markup-leak run, an env run; then the block runner, futility, probe and analysis on a temp dir."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    job5 = next(j for j in qh1.JOBS if j["id"] == "impl-rate-limiter")

    def tc(name, args):
        return {"id": f"c{random.randint(0, 1 << 30)}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)}}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            user = body["messages"][1]["content"]
            n_asst = sum(1 for m in body["messages"] if m["role"] == "assistant")
            model = body["model"]
            msg = {"role": "assistant", "content": ""}
            if "statebook" in user:
                seq = [tc("create_doc", {"title": "Q3 freight review"}), tc("create_doc", {"title": "Q4 freight review"}),
                       tc("create_doc", {"title": "Annual summary"}), tc("submit_doc", {"id": "D-1"}),
                       tc("submit_doc", {"id": "D-2"}), tc("approve_doc", {"id": "D-1"}),
                       tc("reject_doc", {"id": "D-2"}), tc("export_summary", {})]
                if n_asst == 0:
                    msg["tool_calls"] = seq
                else:
                    msg["content"] = "Done."
            elif model == "bail":
                msg["content"] = "I will implement it."
            elif model == "goquiet":
                # empty reply (reasoning only) after the first tool round, recovers after the nudge
                if n_asst == 0:
                    msg["tool_calls"] = [tc("read_file", {"path": "limiter.py"})]
                elif n_asst == 1:
                    msg["reasoning_content"] = "thinking..."
                elif n_asst == 2:
                    msg["tool_calls"] = [tc("write_file", {"path": "limiter.py", "content": job5["fix"]["limiter.py"]})]
                else:
                    msg["content"] = "Implemented."
            elif model == "silent":
                if n_asst == 0:
                    msg["tool_calls"] = [tc("read_file", {"path": "limiter.py"})]
                else:
                    msg["reasoning_content"] = "thinking..."
            elif model == "leak":
                msg["content"] = '<tool_call>\n{"name": "read_file", "arguments": {"path": "limiter.py"}}\n</tool_call>'
            else:
                steps = [[tc("read_file", {"path": "limiter.py"})],
                         [tc("write_file", {"path": "limiter.py", "content": job5["fix"]["limiter.py"]})],
                         [tc("terminal", {"command": "python -m unittest discover -s tests -t ."})]]
                if n_asst < len(steps) and "TokenBucket" in user:
                    msg["tool_calls"] = steps[n_asst]
                else:
                    msg["content"] = "Implemented TokenBucket."
            out = {"choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
                   "usage": {"prompt_tokens": 100 + 10 * n_asst, "completion_tokens": 20 if model != "costly" else 400,
                             "completion_tokens_details": {"reasoning_tokens": 5}}}
            b = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    hermes = {"system": "SYSTEM", "tools": [{"type": "function", "function": {"name": n, "parameters": {}}}
                                           for n in ("read_file", "write_file", "patch", "search_files", "terminal")]}
    hp = tempfile.mktemp(suffix=".json")
    json.dump(hermes, open(hp, "w"))
    hermes = load_hermes(hp)
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"  {'ok ' if ok else 'BAD'} {what}" + (f"  [{detail}]" if detail and not ok else ""))
        fails += 0 if ok else 1
    arm = {"label": "x", "model": "good", "effort": "high", "reps": 1}
    rec, tr = run_one(base, "k", arm, job5, 1, hermes)
    check(rec["ok"] and rec["end_class"] == "done" and rec["writes"] == ["limiter.py"] and rec["turns"] == 4,
          "scripted good run passes, class done", json.dumps({k: rec[k] for k in ("ok", "end_class", "writes", "turns", "detail")}))
    check(len(tr["messages"]) == 2 + 3 * 2 + 1 and rec["turn_log"][0]["calls"][0]["name"] == "read_file",
          "transcript and turn log recorded")
    rec, _ = run_one(base, "k", {**arm, "model": "bail"}, job5, 1, hermes)
    check((not rec["ok"]) and rec["end_class"] == "no-engagement" and rec["turns"] == 1, "bail run = no-engagement")
    rec, _ = run_one(base, "k", {**arm, "model": "goquiet"}, job5, 1, hermes)
    check(rec["ok"] and rec["empty_recoveries"] == ["post-tool-nudge"] and rec["end_class"] == "done",
          "empty reply after tools: Hermes nudge once, run continues and passes", str(rec["empty_recoveries"]))
    rec, tr = run_one(base, "k", {**arm, "model": "silent"}, job5, 1, hermes)
    check((not rec["ok"]) and rec["end_class"] == "empty-final" and rec["empty_recoveries"] ==
          ["post-tool-nudge", "thinking-prefill", "thinking-prefill", "empty-retry-1", "empty-retry-2",
           "empty-retry-3", "exhausted"] and rec["backoff_s"] == 35.0
          and any(m.get("content") == EMPTY_TOOL_RESPONSE_NUDGE for m in tr["messages"]),
          "persistent empty: full ladder (nudge, 2 prefills, 3 retries) then empty-final",
          str(rec["empty_recoveries"]) + " " + str(rec["backoff_s"]))
    rec, _ = run_one(base, "k", {**arm, "model": "leak"}, job5, 1, hermes)
    check((not rec["ok"]) and rec["end_class"] == "markup-leak", "leaked markup = markup-leak")
    sb = next(j for j in qh1.JOBS if j["id"] == "statebook-workflow")
    rec, _ = run_one(base, "k", arm, sb, 1, hermes)
    check(rec["ok"] and rec["end_class"] == "done", "env job through Hermes tools + env tools", rec["detail"])
    out = tempfile.mkdtemp(prefix="qh2smoke-")
    os.environ.setdefault("VLLM_API_KEY", "k")
    ns = argparse.Namespace(base_url=base, hermes=hp, out=out, only="impl-rate-limiter,statebook-workflow", redo=None,
                            arms="stock-high:good:high:3,ad:good:low:3,hub:costly:xhigh:3",
                            futility="hub:stock-high:2")
    block(ns)
    recs = latest(load_records(out))
    fut = json.load(open(os.path.join(out, "futility.json")))
    check(fut["stopped"] and not any(k[0] == "hub" and k[2] == 3 for k in recs) and len(recs) == 2 * 3 * 2 + 2 * 2,
          "block: interleaved arms, futility stops the costly arm after rep 2", f"{len(recs)} {fut}")
    order = [json.loads(x)["label"] for x in open(os.path.join(out, "ad.jsonl"))]
    check(len(order) == 6, "block resume-safe record files")
    ns2 = argparse.Namespace(base_url=base, hermes=hp, out=out, arms="stock-high:good:high:1,bail:bail:low:1",
                             probe=5, probe_job="impl-rate-limiter", probe_caps="")
    probe(ns2)
    pr = [json.loads(x) for x in open(os.path.join(out, "probe.jsonl"))]
    check(len(pr) == 10 and sum(1 for r in pr if not r["calls"]) == 5, "probe records turn-1 outcomes per arm")
    analyze(argparse.Namespace(analyze=out, stock="stock-high", server_log=None))
    check(os.path.exists(os.path.join(out, "report.md")), "analysis report written")
    srv.shutdown()
    shutil.rmtree(out, ignore_errors=True)
    os.unlink(hp)
    print("smoke OK" if not fails else f"smoke FAILED ({fails})")
    return 1 if fails else 0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--prepare-hermes", nargs=2, metavar=("CAPTURE", "OUT"))
    p.add_argument("--block", action="store_true")
    p.add_argument("--probe", type=int)
    p.add_argument("--probe-job", default="impl-rate-limiter")
    p.add_argument("--probe-caps", default="")
    p.add_argument("--analyze")
    p.add_argument("--stock", default="stock-high")
    p.add_argument("--server-log")
    p.add_argument("--base-url")
    p.add_argument("--hermes")
    p.add_argument("--arms")
    p.add_argument("--out", default="qh2-results")
    p.add_argument("--only")
    p.add_argument("--futility")
    p.add_argument("--redo")
    a = p.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if a.smoke:
        sys.exit(smoke())
    if a.prepare_hermes:
        prepare_hermes(*a.prepare_hermes)
        return
    if a.analyze:
        analyze(a)
        return
    if not (a.base_url and a.hermes and a.arms):
        p.error("--base-url, --hermes and --arms are required for --block / --probe")
    if a.block:
        block(a)
    elif a.probe:
        probe(a)
    else:
        p.error("choose --block, --probe, --analyze, --selftest or --smoke")


if __name__ == "__main__":
    main()
