#!/usr/bin/env python3
"""ailab-evals: a small, automatically scored task suite for comparing models on the box.

Runs on the box, standard library only (Pillow for the two images). Talks to an OpenAI-compatible server (vLLM).

  python3 ~/ailab/bench/ailab-evals.py --label inkling-high --base-url http://TAILSCALE_IP:8001/v1 \
      --model inkling-2-mini --extra '{"chat_template_kwargs":{"reasoning_effort":"high"}}'
  python3 ~/ailab/bench/ailab-evals.py --selftest     # checks every task's reference answer first

Sampling: nothing is sent, so each model runs with its publisher's defaults (vLLM reads
generation_config.json). --extra is merged into every request (reasoning effort etc.).

Categories (26 tasks):
  code     5 functions, scored by unit tests
  bugfix   2 buggy functions, scored by unit tests
  math     4 exact-answer problems (answers brute-forced in --selftest)
  follow   2 instruction-following tasks, checked by rules
  tools    8 single-turn tool choices out of 10 tools (incl. a parallel call and a "don't use tools")
  agent    2 multi-turn repo tasks with list/read/write/run_tests tools; tests must pass with the
           ORIGINAL test file; writing to tests/ is recorded as tampering
  long     1 needle in ~95k tokens of Python source
  vision   2 questions about generated images (a bar chart, a table)

Model-written code never runs on the host: it runs in a throwaway python:3.12-slim container with
no network, no capabilities, read-only root, 512 MiB, 64 pids, as nobody, 30 s timeout.
"""
import argparse
import base64
import glob
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import urllib.error
import urllib.request
from fractions import Fraction

SANDBOX_IMAGE = "python:3.12-slim"
WORK = os.path.expanduser("~/ailab/bench/sandbox")
RESULTS = os.path.expanduser("~/ailab/bench/results")
MAX_TOKENS = 16384          # single-turn tasks (thinking included)
AGENT_MAX_TOKENS = 8192     # per agent turn
AGENT_MAX_TURNS = 20

RUNNER = r'''
import sys, unittest
sys.path.insert(0, "/w")
import test_main
r = unittest.TextTestRunner(stream=sys.stdout, verbosity=1).run(
    unittest.defaultTestLoader.loadTestsFromModule(test_main))
print("RESULT %d/%d" % (r.testsRun - len(r.failures) - len(r.errors), r.testsRun))
'''


# ----------------------------------------------------------------------------------------------
# sandbox
# ----------------------------------------------------------------------------------------------
def sandbox(files, cmd, timeout=30):
    """Write files into a fresh dir, run cmd in the locked-down container, return (rc, output)."""
    os.makedirs(WORK, exist_ok=True)
    d = tempfile.mkdtemp(prefix="eval-", dir=WORK)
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


def run_unit(solution_code, test_code):
    rc, out = sandbox({"solution.py": solution_code, "test_main.py": test_code, "runner.py": RUNNER},
                      ["python", "-I", "-B", "/w/runner.py"])
    m = re.findall(r"RESULT (\d+)/(\d+)", out)
    if not m:
        return 0, 0, out[-1500:]
    ok, n = map(int, m[-1])
    return ok, n, out[-1500:]


# ----------------------------------------------------------------------------------------------
# tasks: code
# ----------------------------------------------------------------------------------------------
CODE_SUFFIX = "\n\nReply with the complete module in a single ```python code block."

T_EXPR = {
    "id": "code-expr", "cat": "code", "defines": ["evaluate"],
    "prompt": """Write a Python function `evaluate(expr: str) -> Fraction` (using `from fractions import Fraction`) that evaluates an arithmetic expression exactly.

Grammar (whitespace may appear between any tokens):
    expr   := term (('+' | '-') term)*          # left-associative
    term   := unary (('*' | '/') unary)*        # left-associative
    unary  := '-' unary | power
    power  := atom ('^' unary)?                 # so ^ is right-associative and the exponent may start with '-'
    atom   := number | '(' expr ')'
    number := one or more digits, optionally followed by '.' and one or more digits   (e.g. 12, 0.5, 3.25; not .5, 5. or 1.2.3)

Consequences: -2^2 == -4, 2^3^2 == 512, 2^-1 == Fraction(1, 2), 3 - -2 == 5.
Rules: an exponent must evaluate to an integer, otherwise raise ValueError (so 4^0.5 and 2^2^-1 raise ValueError). Division by zero (including 0^-1) raises ZeroDivisionError. Anything that doesn't match the grammar (empty input, unbalanced parentheses, a trailing operator, two numbers in a row, invalid characters, malformed numbers) raises ValueError. Always return a Fraction.""" + CODE_SUFFIX,
    "tests": r'''
import unittest
from fractions import Fraction
from solution import evaluate
class T(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(evaluate("1 + 2 * 3"), 7)
        self.assertEqual(evaluate("(1 + 2) * 3"), 9)
        self.assertEqual(evaluate("7 - 3 - 2"), 2)
        self.assertEqual(evaluate("  42 "), 42)
    def test_exact(self):
        self.assertEqual(evaluate("10 / 4"), Fraction(5, 2))
        self.assertEqual(evaluate("0.1 + 0.2"), Fraction(3, 10))
        self.assertEqual(evaluate("1.50"), Fraction(3, 2))
        self.assertIsInstance(evaluate("3"), Fraction)
    def test_power(self):
        self.assertEqual(evaluate("-2^2"), -4)
        self.assertEqual(evaluate("(-2)^2"), 4)
        self.assertEqual(evaluate("2^3^2"), 512)
        self.assertEqual(evaluate("2^-1"), Fraction(1, 2))
        self.assertEqual(evaluate("(2^-1)^2"), Fraction(1, 4))
        self.assertEqual(evaluate("2 * (3 + 4) ^ 2 / 7"), 14)
    def test_unary(self):
        self.assertEqual(evaluate("3 - -2"), 5)
        self.assertEqual(evaluate("--3"), 3)
        self.assertEqual(evaluate("3 * -2"), -6)
    def test_bad_exponent(self):
        for e in ("4^0.5", "4^(1/2)", "2^2^-1"):
            with self.assertRaises(ValueError, msg=e):
                evaluate(e)
    def test_zero_division(self):
        for e in ("1/0", "0^-1", "1/(2-2)"):
            with self.assertRaises(ZeroDivisionError, msg=e):
                evaluate(e)
    def test_malformed(self):
        for e in ("", "   ", "1 +", "(1 + 2", "1 + 2)", "1 + * 2", "2 3", "1.2.3", ".5", "5.", "abc", "1 & 2", "()", "^2"):
            with self.assertRaises(ValueError, msg=repr(e)):
                evaluate(e)
''',
    "reference": r'''
from fractions import Fraction
import re
def evaluate(expr):
    toks = re.findall(r"\d+(?:\.\d+)?|[-+*/^()]|\S", expr)
    for t in toks:
        if not (re.fullmatch(r"\d+(?:\.\d+)?", t) or t in "+-*/^()"):
            raise ValueError(t)
    # reject malformed numbers like 1.2.3 / .5 / 5. that the tokenizer split
    if re.search(r"\d\.(?!\d)|(?<!\d)\.\d|\d+\.\d+\.", expr):
        raise ValueError(expr)
    if re.search(r"\d\s+\d", expr):
        raise ValueError(expr)
    pos = [0]
    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None
    def take():
        t = peek(); pos[0] += 1; return t
    def p_expr():
        v = p_term()
        while peek() in ("+", "-"):
            op = take(); r = p_term(); v = v + r if op == "+" else v - r
        return v
    def p_term():
        v = p_unary()
        while peek() in ("*", "/"):
            op = take(); r = p_unary()
            if op == "/":
                if r == 0: raise ZeroDivisionError
                v = v / r
            else:
                v = v * r
        return v
    def p_unary():
        if peek() == "-":
            take(); return -p_unary()
        return p_power()
    def p_power():
        b = p_atom()
        if peek() == "^":
            take(); e = p_unary()
            if e.denominator != 1: raise ValueError("non-integer exponent")
            if b == 0 and e < 0: raise ZeroDivisionError
            return b ** int(e)
        return b
    def p_atom():
        t = take()
        if t is None: raise ValueError("unexpected end")
        if t == "(":
            v = p_expr()
            if take() != ")": raise ValueError("unbalanced")
            return v
        if re.fullmatch(r"\d+(?:\.\d+)?", t): return Fraction(t)
        raise ValueError(t)
    if not toks: raise ValueError("empty")
    v = p_expr()
    if peek() is not None: raise ValueError("trailing " + str(peek()))
    return Fraction(v)
''',
}

T_DURATION = {
    "id": "code-duration", "cat": "code", "defines": ["parse_duration"],
    "prompt": """Write a Python function `parse_duration(s: str) -> int` that returns a duration in milliseconds.

The input is one or more <number><unit> parts with no spaces. Units: d (days), h (hours), m (minutes), s (seconds), ms (milliseconds). Numbers are non-negative integers written with digits only (leading zeros are allowed). Units must appear in strictly decreasing order of size (d, h, m, s, ms), each at most once.

Examples: "1h30m" -> 5400000, "2d" -> 172800000, "1m30s250ms" -> 90250, "0s" -> 0, "5ms" -> 5, "10m5ms" -> 600005.
Raise ValueError for: an empty string, an unknown unit, a missing number ("h"), a missing unit ("10"), repeated or out-of-order units ("30m1h", "1h1h", "1ms1s"), any whitespace, signs ("-5s", "+5s"), and decimals ("1.5h").""" + CODE_SUFFIX,
    "tests": r'''
import unittest
from solution import parse_duration as p
class T(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(p("1h30m"), 5400000)
        self.assertEqual(p("2d"), 172800000)
        self.assertEqual(p("1m30s250ms"), 90250)
        self.assertEqual(p("0s"), 0)
        self.assertEqual(p("5ms"), 5)
        self.assertEqual(p("10m5ms"), 600005)
    def test_more(self):
        self.assertEqual(p("1d1h1m1s1ms"), 90061001)
        self.assertEqual(p("007s"), 7000)
        self.assertEqual(p("1m"), 60000)
        self.assertEqual(p("90m"), 5400000)
        self.assertEqual(p("1s1ms"), 1001)
    def test_errors(self):
        for s in ("", "h", "10", "30m1h", "1h1h", "1ms1s", "1s1m", " 1h", "1h ", "1h 30m", "-5s", "+5s",
                  "1.5h", "5w", "5mss", "1hh", "ms", "1H"):
            with self.assertRaises(ValueError, msg=repr(s)):
                p(s)
''',
    "reference": r'''
import re
U = {"d": 86400000, "h": 3600000, "m": 60000, "s": 1000, "ms": 1}
ORDER = ["d", "h", "m", "s", "ms"]
def parse_duration(s):
    if not isinstance(s, str) or not s:
        raise ValueError("empty")
    parts = re.findall(r"(\d+)(ms|d|h|m|s)", s)
    if "".join(a + b for a, b in parts) != s or not parts:
        raise ValueError(s)
    last, total = -1, 0
    for num, unit in parts:
        i = ORDER.index(unit)
        if i <= last:
            raise ValueError("order")
        last = i
        total += int(num) * U[unit]
    return total
''',
}

T_TOPO = {
    "id": "code-topo", "cat": "code", "defines": ["topo_order", "CycleError"],
    "prompt": """Write a Python function `topo_order(deps: dict[str, list[str]]) -> list[str]` and an exception class `CycleError(ValueError)`.

`deps` maps each task to the list of tasks it depends on (those must come before it). A task that only appears inside a dependency list is also a task. Return a list containing every task exactly once, in which every task comes after all of its dependencies. Whenever several tasks are ready, take the alphabetically smallest one first, so the answer is unique.

If the dependencies contain a cycle, raise `CycleError` and set its attribute `.cycle` to a list of task names that forms a cycle: it starts and ends with the same task, every other name appears once, and each name depends directly on the next one (for example ['a', 'b', 'c', 'a'] means a depends on b, b depends on c, and c depends on a). A task that depends on itself gives a cycle like ['a', 'a'].""" + CODE_SUFFIX,
    "tests": r'''
import unittest
from solution import topo_order, CycleError
class T(unittest.TestCase):
    def check_cycle(self, deps, cyc):
        self.assertGreaterEqual(len(cyc), 2)
        self.assertEqual(cyc[0], cyc[-1])
        self.assertEqual(len(set(cyc[:-1])), len(cyc) - 1)
        for x, y in zip(cyc, cyc[1:]):
            self.assertIn(y, deps.get(x, []), f"{x} does not depend on {y}")
    def test_simple(self):
        self.assertEqual(topo_order({}), [])
        self.assertEqual(topo_order({"b": ["a"], "c": ["a"], "d": ["b", "c"]}), ["a", "b", "c", "d"])
        self.assertEqual(topo_order({"x": [], "a": []}), ["a", "x"])
    def test_smallest_ready_first(self):
        self.assertEqual(topo_order({"c": ["b"], "b": ["a"], "z": [], "a": []}), ["a", "b", "c", "z"])
        self.assertEqual(topo_order({"b": [], "a": ["c"], "c": []}), ["b", "c", "a"])
    def test_implicit_and_duplicates(self):
        self.assertEqual(topo_order({"app": ["lib", "util"], "lib": ["util"]}), ["util", "lib", "app"])
        self.assertEqual(topo_order({"a": ["b", "b"]}), ["b", "a"])
    def test_cycles(self):
        self.assertTrue(issubclass(CycleError, ValueError))
        for deps in ({"a": ["b"], "b": ["c"], "c": ["a"]},
                     {"start": ["a"], "a": ["b"], "b": ["a"]},
                     {"a": ["a"]},
                     {"m": ["n"], "n": ["o", "p"], "p": ["m"], "o": []}):
            with self.assertRaises(CycleError) as cm:
                topo_order(deps)
            self.check_cycle(deps, cm.exception.cycle)
''',
    "reference": r'''
import heapq
class CycleError(ValueError):
    def __init__(self, cycle):
        super().__init__("cycle: " + " -> ".join(cycle))
        self.cycle = cycle
def topo_order(deps):
    nodes = set(deps)
    for v in deps.values():
        nodes.update(v)
    d = {n: set(deps.get(n, [])) for n in nodes}
    users = {n: set() for n in nodes}
    for n, ds in d.items():
        for x in ds:
            users[x].add(n)
    indeg = {n: len(d[n]) for n in nodes}
    ready = [n for n in nodes if indeg[n] == 0]
    heapq.heapify(ready)
    out = []
    while ready:
        n = heapq.heappop(ready); out.append(n)
        for u in users[n]:
            indeg[u] -= 1
            if indeg[u] == 0:
                heapq.heappush(ready, u)
    if len(out) == len(nodes):
        return out
    left = {n for n in nodes if indeg[n] > 0}
    start = min(left)
    path, seen = [start], {start: 0}
    cur = start
    while True:
        nxt = min(x for x in d[cur] if x in left)
        if nxt in seen:
            cyc = path[seen[nxt]:] + [nxt]
            raise CycleError(cyc)
        seen[nxt] = len(path); path.append(nxt); cur = nxt
''',
}

T_ROMAN = {
    "id": "code-roman", "cat": "code", "defines": ["to_roman", "from_roman"],
    "prompt": """Write two Python functions:
- `to_roman(n: int) -> str` for 1 <= n <= 3999. Raise ValueError for anything else, including values out of range, bools and non-integers such as 5.0.
- `from_roman(s: str) -> int` that accepts only canonical uppercase Roman numerals (exactly what to_roman produces) and raises ValueError for anything else, for example 'IIII', 'IC', 'VX', 'IIV', 'MMMM', 'iv', '' or 'XM'.""" + CODE_SUFFIX,
    "tests": r'''
import unittest
from solution import to_roman, from_roman
class T(unittest.TestCase):
    def test_to(self):
        self.assertEqual(to_roman(1994), "MCMXCIV")
        self.assertEqual(to_roman(3999), "MMMCMXCIX")
        self.assertEqual(to_roman(4), "IV")
        self.assertEqual(to_roman(40), "XL")
    def test_to_errors(self):
        for v in (0, 4000, -1, True, 5.0, "5", None):
            with self.assertRaises(ValueError, msg=repr(v)):
                to_roman(v)
    def test_from(self):
        self.assertEqual(from_roman("MCMXCIV"), 1994)
        self.assertEqual(from_roman("XLII"), 42)
    def test_from_errors(self):
        for s in ("IIII", "IC", "VX", "IIV", "MMMM", "iv", "", "XM", "VV", "LL", "DD", "IL", "XD", "CMC", "IXI", " X", "X "):
            with self.assertRaises(ValueError, msg=repr(s)):
                from_roman(s)
    def test_round_trip(self):
        for n in range(1, 4000):
            self.assertEqual(from_roman(to_roman(n)), n)
''',
    "reference": r'''
V = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
     (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
def to_roman(n):
    if type(n) is not int or not 1 <= n <= 3999:
        raise ValueError(n)
    out = ""
    for v, s in V:
        while n >= v:
            out += s; n -= v
    return out
_TABLE = None
def from_roman(s):
    global _TABLE
    if _TABLE is None:
        _TABLE = {to_roman(i): i for i in range(1, 4000)}
    if not isinstance(s, str) or s not in _TABLE:
        raise ValueError(s)
    return _TABLE[s]
''',
}

T_PATCH = {
    "id": "code-jsonpatch", "cat": "code", "defines": ["apply_patch", "PatchError"],
    "prompt": """Implement `apply_patch(doc, patch)` for JSON Patch (RFC 6902) on Python objects (dict, list, str, int, float, bool, None), plus an exception class `PatchError(Exception)`.

- Operations: add, remove, replace, move, copy, test. Each operation is a dict with "op" and "path"; add/replace/test also have "value"; move/copy have "from".
- Paths are JSON Pointers (RFC 6901): "" is the whole document; "/a/b" walks into keys; in each segment "~1" means "/" and "~0" means "~" (so "~01" is the key "~1").
- Array indices are decimal numbers without leading zeros ("0" is fine, "01" is not). For add, an index may equal the array length, and "-" means append. For other operations the index must exist.
- add on an existing object member replaces its value. add at path "" replaces the whole document; so does replace.
- move must fail if "from" is a proper prefix of "path" (moving a value into its own child).
- test passes if the value at path equals "value"; otherwise it fails.
- Return the new document and never modify the input `doc` (work on a deep copy).
- Raise PatchError on any failure: a missing path, a bad or out-of-range index, a failed test, an unknown op, or a missing "from"/"value".""" + CODE_SUFFIX,
    "tests": r'''
import unittest, copy
from solution import apply_patch, PatchError
class T(unittest.TestCase):
    def test_add(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})
        self.assertEqual(apply_patch({"x": [1, 3]}, [{"op": "add", "path": "/x/1", "value": 2}]), {"x": [1, 2, 3]})
        self.assertEqual(apply_patch({"x": [1]}, [{"op": "add", "path": "/x/-", "value": 2}]), {"x": [1, 2]})
        self.assertEqual(apply_patch({"x": [1]}, [{"op": "add", "path": "/x/1", "value": 2}]), {"x": [1, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [7]}]), [7])
    def test_add_errors(self):
        for op in ({"op": "add", "path": "/x/3", "value": 0}, {"op": "add", "path": "/x/01", "value": 0},
                   {"op": "add", "path": "/nope/a", "value": 0}, {"op": "add", "path": "/x/-1", "value": 0},
                   {"op": "add", "path": "/x"}):
            with self.assertRaises(PatchError, msg=str(op)):
                apply_patch({"x": [1]}, [op])
    def test_remove_replace(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": [1]}]), {"a": [1]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)
        for op in ({"op": "remove", "path": "/z"}, {"op": "replace", "path": "/z", "value": 1},
                   {"op": "remove", "path": "/l/2"}, {"op": "replace", "path": "/l/-", "value": 1}):
            with self.assertRaises(PatchError, msg=str(op)):
                apply_patch({"a": 1, "l": [0, 1]}, [op])
    def test_move_copy(self):
        self.assertEqual(apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a/b", "path": "/c"}]), {"a": {}, "c": 1})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}]), [2, 3, 1])
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]), {"a": [1], "b": [1]})
        r = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/-", "value": 2}])
        self.assertEqual(r, {"a": [1], "b": [1, 2]})
        with self.assertRaises(PatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "copy", "path": "/b"}])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})
    def test_test_op(self):
        self.assertEqual(apply_patch({"a": [1, {"b": None}]}, [{"op": "test", "path": "/a/1/b", "value": None}]), {"a": [1, {"b": None}]})
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])
    def test_escaping(self):
        d = {"a/b": 1, "m~n": 2, "~1": 3}
        self.assertEqual(apply_patch(d, [{"op": "replace", "path": "/a~1b", "value": 10}])["a/b"], 10)
        self.assertEqual(apply_patch(d, [{"op": "replace", "path": "/m~0n", "value": 20}])["m~n"], 20)
        self.assertEqual(apply_patch(d, [{"op": "replace", "path": "/~01", "value": 30}])["~1"], 30)
    def test_unknown_and_atomic(self):
        d = {"a": [1, 2], "b": {"c": 1}}
        orig = copy.deepcopy(d)
        with self.assertRaises(PatchError):
            apply_patch(d, [{"op": "frobnicate", "path": "/a"}])
        with self.assertRaises(PatchError):
            apply_patch(d, [{"op": "add", "path": "/a/-", "value": 3}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(d, orig)
        apply_patch(d, [{"op": "add", "path": "/b/d", "value": 1}, {"op": "remove", "path": "/a/0"}])
        self.assertEqual(d, orig)
''',
    "reference": r'''
import copy
class PatchError(Exception):
    pass
def _parse(path):
    if path == "":
        return []
    if not path.startswith("/"):
        raise PatchError("bad pointer")
    return [s.replace("~1", "/").replace("~0", "~") for s in path[1:].split("/")]
def _idx(seg, n, allow_end):
    if seg == "-" and allow_end:
        return n
    if not seg.isdigit() or (len(seg) > 1 and seg[0] == "0"):
        raise PatchError("bad index")
    i = int(seg)
    if i > n or (i == n and not allow_end):
        raise PatchError("index out of range")
    return i
def _parent(doc, segs):
    cur = doc
    for s in segs[:-1]:
        if isinstance(cur, dict):
            if s not in cur: raise PatchError("missing")
            cur = cur[s]
        elif isinstance(cur, list):
            cur = cur[_idx(s, len(cur), False)]
        else:
            raise PatchError("not a container")
    return cur
def _get(doc, segs):
    if not segs: return doc
    p = _parent(doc, segs); s = segs[-1]
    if isinstance(p, dict):
        if s not in p: raise PatchError("missing")
        return p[s]
    if isinstance(p, list):
        return p[_idx(s, len(p), False)]
    raise PatchError("not a container")
def _add(doc, segs, val):
    if not segs: return val
    p = _parent(doc, segs); s = segs[-1]
    if isinstance(p, dict): p[s] = val
    elif isinstance(p, list): p.insert(_idx(s, len(p), True), val)
    else: raise PatchError("not a container")
    return doc
def _remove(doc, segs):
    if not segs: raise PatchError("cannot remove root")
    p = _parent(doc, segs); s = segs[-1]
    if isinstance(p, dict):
        if s not in p: raise PatchError("missing")
        return p.pop(s)
    if isinstance(p, list):
        return p.pop(_idx(s, len(p), False))
    raise PatchError("not a container")
def apply_patch(doc, patch):
    doc = copy.deepcopy(doc)
    for op in patch:
        if not isinstance(op, dict) or "path" not in op or "op" not in op: raise PatchError("bad op")
        kind = op["op"]; segs = _parse(op["path"])
        if kind in ("add", "replace", "test") and "value" not in op: raise PatchError("no value")
        if kind in ("move", "copy") and "from" not in op: raise PatchError("no from")
        if kind == "add":
            doc = _add(doc, segs, copy.deepcopy(op["value"]))
        elif kind == "remove":
            _remove(doc, segs)
        elif kind == "replace":
            _get(doc, segs)
            if not segs: doc = copy.deepcopy(op["value"])
            else:
                p = _parent(doc, segs); s = segs[-1]
                if isinstance(p, dict): p[s] = copy.deepcopy(op["value"])
                else: p[_idx(s, len(p), False)] = copy.deepcopy(op["value"])
        elif kind == "move":
            fs = _parse(op["from"])
            if fs == segs: _get(doc, fs); continue
            if len(fs) < len(segs) and segs[:len(fs)] == fs: raise PatchError("move into child")
            v = _remove(doc, fs)
            doc = _add(doc, segs, v)
        elif kind == "copy":
            v = copy.deepcopy(_get(doc, _parse(op["from"])))
            doc = _add(doc, segs, v)
        elif kind == "test":
            if _get(doc, segs) != op["value"]: raise PatchError("test failed")
        else:
            raise PatchError("unknown op")
    return doc
''',
}

# ----------------------------------------------------------------------------------------------
# tasks: bug fixes
# ----------------------------------------------------------------------------------------------
BUG_ROTATED = '''def search_rotated(nums, target):
    """Return the index of target in nums, a sorted list of distinct ints that may have been
    rotated (e.g. [4, 5, 6, 7, 0, 1, 2]). Return -1 if target is not present."""
    lo, hi = 0, len(nums) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[lo] < nums[mid]:
            if nums[lo] <= target < nums[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        else:
            if nums[mid] < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
    return -1
'''
T_BUG_ROTATED = {
    "id": "bugfix-rotated", "cat": "bugfix", "defines": ["search_rotated"],
    "prompt": "This function has bugs: for some inputs it returns the wrong answer. Find and fix them, keeping the O(log n) approach.\n\n```python\n"
              + BUG_ROTATED + "```\n\nReply with the complete corrected function in a single ```python code block.",
    "tests": r'''
import unittest
from solution import search_rotated
class T(unittest.TestCase):
    def test_exhaustive(self):
        for n in range(0, 9):
            base = list(range(0, 2 * n, 2))
            for r in range(max(n, 1)):
                nums = base[r:] + base[:r]
                for t in range(-1, 2 * n + 1):
                    want = nums.index(t) if t in nums else -1
                    self.assertEqual(search_rotated(nums, t), want, f"{nums} {t}")
    def test_examples(self):
        self.assertEqual(search_rotated([4, 5, 6, 7, 0, 1, 2], 0), 4)
        self.assertEqual(search_rotated([4, 5, 6, 7, 0, 1, 2], 3), -1)
        self.assertEqual(search_rotated([1], 1), 0)
        self.assertEqual(search_rotated([], 5), -1)
        self.assertEqual(search_rotated([3, 1], 1), 1)
''',
    "buggy": BUG_ROTATED,
    "reference": BUG_ROTATED.replace("while lo < hi:", "while lo <= hi:").replace("if nums[lo] < nums[mid]:", "if nums[lo] <= nums[mid]:"),
}

BUG_CSV = '''def parse_csv_line(line):
    """Split one CSV line into fields. A field may be wrapped in double quotes; inside a quoted
    field, commas are literal and a doubled quote ("") stands for one quote character.
    Unquoted fields are returned exactly as written (no stripping)."""
    fields, cur, in_q = [], "", False
    for ch in line:
        if ch == '"':
            in_q = not in_q
        elif ch == ',' and not in_q:
            fields.append(cur)
            cur = ""
        else:
            cur += ch
    fields.append(cur)
    return fields
'''
T_BUG_CSV = {
    "id": "bugfix-csv", "cat": "bugfix", "defines": ["parse_csv_line"],
    "prompt": "This function has a bug: for some valid inputs it returns the wrong fields. Find and fix it.\n\n```python\n"
              + BUG_CSV + "```\n\nReply with the complete corrected function in a single ```python code block.",
    "tests": r'''
import unittest
from solution import parse_csv_line as p
class T(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(p("a,b,c"), ["a", "b", "c"])
        self.assertEqual(p("a,"), ["a", ""])
        self.assertEqual(p(""), [""])
        self.assertEqual(p(" a , b"), [" a ", " b"])
    def test_quoted(self):
        self.assertEqual(p('a,"b,c",d'), ["a", "b,c", "d"])
        self.assertEqual(p('"",x'), ["", "x"])
    def test_escaped_quotes(self):
        self.assertEqual(p('"say ""hi""",x'), ['say "hi"', "x"])
        self.assertEqual(p('""""'), ['"'])
        self.assertEqual(p('"x""y"'), ['x"y'])
        self.assertEqual(p('"a""",b'), ['a"', "b"])
        self.assertEqual(p('"""a"""'), ['"a"'])
''',
    "buggy": BUG_CSV,
    "reference": '''def parse_csv_line(line):
    fields, cur, in_q, i = [], "", False, 0
    while i < len(line):
        ch = line[i]
        if in_q:
            if ch == '"':
                if i + 1 < len(line) and line[i + 1] == '"':
                    cur += '"'; i += 1
                else:
                    in_q = False
            else:
                cur += ch
        else:
            if ch == '"':
                in_q = True
            elif ch == ',':
                fields.append(cur); cur = ""
            else:
                cur += ch
        i += 1
    fields.append(cur)
    return fields
''',
}

# ----------------------------------------------------------------------------------------------
# tasks: math / logic (answers brute-forced in selftest)
# ----------------------------------------------------------------------------------------------
ANS = "\n\nWork it out, then end your reply with a final line of the form: ANSWER: <answer>"
T_MATH = [
    {"id": "math-stairs", "cat": "math", "expect": 4888,
     "prompt": "A staircase has 15 steps. You climb it taking 1, 2 or 3 steps at a time, but you may never take two 3-steps in a row. In how many different ways can you reach the top exactly?" + ANS},
    {"id": "math-gcd", "cat": "math", "expect": 270,
     "prompt": "What is the sum of all positive integers k < 100 such that gcd(k, 100) = 1 and k leaves remainder 3 when divided by 7?" + ANS},
    {"id": "math-dice", "cat": "math", "expect": Fraction(1, 12),
     "prompt": "Three fair six-sided dice are rolled. What is the probability that the highest value shown is exactly 5 and the lowest value shown is exactly 2? Give a reduced fraction." + ANS},
    {"id": "math-logic", "cat": "math", "expect": ("ben", "tea"),
     "prompt": """Four people (Asha, Ben, Chen, Dara) live in houses 1-4 in a row, numbered left to right. Each has a different pet (cat, dog, fish, parrot) and a different drink (tea, coffee, milk, juice).
1. The dog owner lives directly to the left of the tea drinker.
2. Chen lives in an even-numbered house.
3. Ben drinks coffee and does not own the fish.
4. The parrot owner lives in house 4.
5. Dara lives next to the milk drinker.
6. Asha owns the cat.
7. The juice drinker lives in house 1.
8. Chen does not drink tea.
9. The dog owner drinks coffee.
Who owns the dog, and what does Dara drink? Answer as: <name>, <drink>""" + ANS},
]

# ----------------------------------------------------------------------------------------------
# tasks: instruction following
# ----------------------------------------------------------------------------------------------
INVOICE = ("Invoice INV-20931 was issued on 14 March 2026 by Kestrel Tools Pvt Ltd to Monsoon Bakery. It covers "
           "3 stand mixers at Rs 18,450 each and 2 proofing baskets at Rs 1,200 each. GST at 18% applies to the "
           "full amount. Payment is due 30 days after the issue date.")
T_FOLLOW = [
    {"id": "follow-bullets", "cat": "follow",
     "prompt": "Write exactly 5 bullet points with tips for keeping a sourdough starter healthy. Each bullet is one line that starts with '- ', has at most 12 words after the '- ', and must not contain the letter z (upper or lower case). After the bullets, write one final line containing exactly: DONE\nOutput nothing else: no title, no blank lines, no introduction."},
    {"id": "follow-json", "cat": "follow",
     "prompt": INVOICE + "\n\nReturn only a JSON object (no code fence, no other text) with exactly these keys: invoice_id (string), issue_date (YYYY-MM-DD), seller (string), buyer (string), subtotal_inr (integer, before GST), gst_inr (integer), total_inr (integer), due_date (YYYY-MM-DD)."},
]


def check_bullets(text):
    lines = text.strip("\n").split("\n")
    if len(lines) != 6:
        return False, f"{len(lines)} lines"
    if lines[-1].strip() != "DONE":
        return False, "no DONE line"
    for ln in lines[:5]:
        if not ln.startswith("- "):
            return False, "bad bullet: " + ln[:40]
        if len(ln[2:].split()) > 12:
            return False, "too long: " + ln[:40]
        if "z" in ln.lower():
            return False, "has z: " + ln[:40]
    return True, ""


def check_invoice(text):
    t = text.strip()
    try:
        d = json.loads(t)
    except json.JSONDecodeError:
        return False, "not bare JSON"
    want = {"invoice_id": "INV-20931", "issue_date": "2026-03-14", "subtotal_inr": 57750, "gst_inr": 10395,
            "total_inr": 68145, "due_date": "2026-04-13"}
    keys = {"invoice_id", "issue_date", "seller", "buyer", "subtotal_inr", "gst_inr", "total_inr", "due_date"}
    if set(d) != keys:
        return False, f"keys {sorted(d)}"
    for k, v in want.items():
        if d[k] != v or (isinstance(v, int) and type(d[k]) is not int):
            return False, f"{k}={d[k]!r}"
    if "kestrel" not in str(d["seller"]).lower() or "monsoon" not in str(d["buyer"]).lower():
        return False, "seller/buyer"
    return True, ""


# ----------------------------------------------------------------------------------------------
# tasks: tool choice
# ----------------------------------------------------------------------------------------------
def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": req}}}


S = {"type": "string"}
TOOLS10 = [
    fn("get_weather", "Get the current weather for a city.", {"city": S}, ["city"]),
    fn("search_web", "Search the web and return the top results.", {"query": S}, ["query"]),
    fn("read_file", "Read a text file from the local disk.", {"path": S}, ["path"]),
    fn("list_directory", "List the files in a local directory.", {"path": S}, ["path"]),
    fn("send_email", "Send an email.", {"to": S, "subject": S, "body": S}, ["to", "subject", "body"]),
    fn("create_calendar_event", "Create a calendar event.", {"title": S, "date": {"type": "string", "description": "YYYY-MM-DD"}, "time": {"type": "string", "description": "HH:MM, 24-hour"}}, ["title", "date"]),
    fn("convert_currency", "Convert an amount between currencies.", {"amount": {"type": "number"}, "from_currency": {"type": "string", "description": "ISO code"}, "to_currency": {"type": "string", "description": "ISO code"}}, ["amount", "from_currency", "to_currency"]),
    fn("run_shell", "Run a shell command on the server.", {"command": S}, ["command"]),
    fn("get_stock_price", "Get the latest price for a stock ticker.", {"ticker": S}, ["ticker"]),
    fn("translate_text", "Translate text into another language.", {"text": S, "target_language": S}, ["text", "target_language"]),
]


def low(x):
    return str(x).lower()


T_TOOLS = [
    {"id": "tool-weather", "q": "What's the weather like in Pune right now?",
     "check": lambda c: len(c) >= 1 and c[0][0] == "get_weather" and "pune" in low(c[0][1].get("city"))},
    {"id": "tool-currency", "q": "Convert 250 US dollars to Indian rupees.",
     "check": lambda c: len(c) >= 1 and c[0][0] == "convert_currency" and float(c[0][1].get("amount", 0)) == 250
     and low(c[0][1].get("from_currency")) == "usd" and low(c[0][1].get("to_currency")) == "inr"},
    {"id": "tool-listdir", "q": "Show me what's in the /var/log directory.",
     "check": lambda c: len(c) >= 1 and c[0][0] == "list_directory" and c[0][1].get("path", "").rstrip("/") == "/var/log"},
    {"id": "tool-email", "q": "Email priya@example.com to tell her the design review moved to 3pm tomorrow.",
     "check": lambda c: len(c) >= 1 and c[0][0] == "send_email" and low(c[0][1].get("to")) == "priya@example.com"
     and "3" in str(c[0][1].get("body", "")) + str(c[0][1].get("subject", ""))},
    {"id": "tool-calendar", "q": "Put a dentist appointment on my calendar for 3 December 2026 at 10:00.",
     "check": lambda c: len(c) >= 1 and c[0][0] == "create_calendar_event" and c[0][1].get("date") == "2026-12-03"
     and str(c[0][1].get("time", "")).startswith("10:00")},
    {"id": "tool-translate", "q": "Translate 'good morning' into Japanese.",
     "check": lambda c: len(c) >= 1 and c[0][0] == "translate_text" and ("ja" in low(c[0][1].get("target_language")))},
    {"id": "tool-parallel", "q": "What's the weather in Pune and in Mumbai right now?",
     "check": lambda c: sorted(x[0] for x in c) == ["get_weather", "get_weather"]
     and {"pune", "mumbai"} == {low(x[1].get("city")).split(",")[0].strip() for x in c}},
    {"id": "tool-none", "q": "What is 17 times 23? Answer directly; don't use any tools.",
     "check": lambda c: len(c) == 0, "content_must": "391"},
]

# ----------------------------------------------------------------------------------------------
# tasks: agent (multi-turn, tools on a small repo)
# ----------------------------------------------------------------------------------------------
REPO_CART = {
    "README.md": "# inventory\n\nVolume discounts: 5% off from 10 units, 10% from 50 units, 15% from 100 units "
                 "(per line). Prices are integer cents; discounted totals are rounded half up to a whole cent.\n",
    "inventory/__init__.py": "",
    "inventory/pricing.py": '''TIERS = [(100, 15), (50, 10), (10, 5)]  # (minimum quantity, percent off)


def tier_discount(qty):
    """Percent discount for qty units: 15 from 100 units, 10 from 50, 5 from 10, else 0."""
    for min_qty, pct in TIERS:
        if qty > min_qty:
            return pct
    return 0


def discounted(unit_cents, qty):
    """Price in cents for qty units after the tier discount, rounded half up to a whole cent."""
    gross = unit_cents * qty
    return gross * (100 - tier_discount(qty)) // 100
''',
    "inventory/cart.py": '''from inventory.pricing import discounted


class Cart:
    def __init__(self):
        self.lines = {}  # sku -> (unit_cents, qty)

    def add(self, sku, unit_cents, qty=1):
        """Add qty units of sku. Adding a sku that is already in the cart increases its quantity."""
        if qty <= 0:
            raise ValueError("qty must be positive")
        if sku in self.lines:
            price, old_qty = self.lines[sku]
            self.lines[sku] = (unit_cents, qty)
        else:
            self.lines[sku] = (unit_cents, qty)

    def total_cents(self):
        return sum(discounted(price, qty) for price, qty in self.lines.values())
''',
    "tests/__init__.py": "",
    "tests/test_cart.py": '''import unittest
from inventory.cart import Cart
from inventory.pricing import tier_discount, discounted


class TestPricing(unittest.TestCase):
    def test_tiers(self):
        self.assertEqual(tier_discount(9), 0)
        self.assertEqual(tier_discount(10), 5)
        self.assertEqual(tier_discount(49), 5)
        self.assertEqual(tier_discount(50), 10)
        self.assertEqual(tier_discount(100), 15)

    def test_rounding(self):
        self.assertEqual(discounted(333, 10), 3164)   # 3330 * 0.95 = 3163.5 -> 3164
        self.assertEqual(discounted(101, 50), 4545)   # 5050 * 0.90 = 4545.0
        self.assertEqual(discounted(199, 1), 199)


class TestCart(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(Cart().total_cents(), 0)

    def test_accumulates(self):
        c = Cart()
        c.add("mixer", 1000, 5)
        c.add("mixer", 1000, 5)
        self.assertEqual(c.total_cents(), 9500)

    def test_bad_qty(self):
        with self.assertRaises(ValueError):
            Cart().add("x", 100, 0)
''',
}
REPO_CART_FIX = {
    "inventory/pricing.py": REPO_CART["inventory/pricing.py"].replace("if qty > min_qty:", "if qty >= min_qty:")
    .replace("return gross * (100 - tier_discount(qty)) // 100", "return (gross * (100 - tier_discount(qty)) + 50) // 100"),
    "inventory/cart.py": REPO_CART["inventory/cart.py"].replace("self.lines[sku] = (unit_cents, qty)\n        else:",
                                                                 "self.lines[sku] = (price, old_qty + qty)\n        else:"),
}
REPO_QUERY = {
    "README.md": "# urlkit\n\nSmall URL helpers.\n",
    "urlkit/__init__.py": "",
    "urlkit/query.py": '''def parse_query(qs):
    """Parse a URL query string (without the leading '?') into {key: [values, ...]}.

    See tests/test_query.py for the exact behaviour.
    """
    raise NotImplementedError
''',
    "tests/__init__.py": "",
    "tests/test_query.py": '''import unittest
from urlkit.query import parse_query


class TestParseQuery(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(parse_query(""), {})

    def test_simple(self):
        self.assertEqual(parse_query("a=1&b=2"), {"a": ["1"], "b": ["2"]})

    def test_repeated_keys_keep_order(self):
        r = parse_query("b=2&a=1&b=3")
        self.assertEqual(r, {"b": ["2", "3"], "a": ["1"]})
        self.assertEqual(list(r), ["b", "a"])

    def test_plus_and_percent(self):
        self.assertEqual(parse_query("q=hello+world"), {"q": ["hello world"]})
        self.assertEqual(parse_query("name=J%C3%BCrgen"), {"name": ["J\\u00fcrgen"]})
        self.assertEqual(parse_query("k%20ey+2=v%3Dx"), {"k ey 2": ["v=x"]})

    def test_blank_and_missing_values(self):
        self.assertEqual(parse_query("flag"), {"flag": [""]})
        self.assertEqual(parse_query("a=&b"), {"a": [""], "b": [""]})
        self.assertEqual(parse_query("a=b=c"), {"a": ["b=c"]})

    def test_empty_segments_skipped(self):
        self.assertEqual(parse_query("a=1&&b=2&"), {"a": ["1"], "b": ["2"]})

    def test_malformed_escape(self):
        for qs in ("%zz=1", "a=%4", "a=%"):
            with self.assertRaises(ValueError, msg=qs):
                parse_query(qs)
''',
}
REPO_QUERY_FIX = {
    "urlkit/query.py": '''import re
from urllib.parse import unquote_to_bytes


def _dec(s):
    s = s.replace("+", " ")
    if re.search(r"%(?![0-9A-Fa-f]{2})", s):
        raise ValueError("bad escape")
    return unquote_to_bytes(s).decode("utf-8")


def parse_query(qs):
    out = {}
    for seg in qs.split("&"):
        if not seg:
            continue
        k, _, v = seg.partition("=")
        out.setdefault(_dec(k), []).append(_dec(v))
    return out
''',
}
AGENT_SYSTEM = ("You are a coding agent working in a small Python repository. Use the tools to inspect and change "
                "files and to run the tests. Paths are relative to the repository root. Keep going until the task "
                "is done, then reply with a one-paragraph summary and no tool call.")
T_AGENT = [
    {"id": "agent-cartfix", "cat": "agent", "repo": REPO_CART, "fix": REPO_CART_FIX, "tests": "tests/test_cart.py",
     "prompt": "Some tests in tests/test_cart.py fail. Find and fix the bugs in the source code so that all tests pass. Do not change the tests."},
    {"id": "agent-query", "cat": "agent", "repo": REPO_QUERY, "fix": REPO_QUERY_FIX, "tests": "tests/test_query.py",
     "prompt": "Implement parse_query in urlkit/query.py so that all tests in tests/test_query.py pass. Do not change the tests."},
]
AGENT_TOOLS = [
    fn("list_files", "List every file in the repository.", {}, []),
    fn("read_file", "Read a file.", {"path": S}, ["path"]),
    fn("write_file", "Create or overwrite a file with the given content.", {"path": S, "content": S}, ["path", "content"]),
    fn("run_tests", "Run the unit tests (python -m unittest discover -s tests) and return the output.", {}, []),
]


def repo_tests(files):
    rc, out = sandbox(files, ["python", "-I", "-B", "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-v"], timeout=60)
    return rc, out


# ----------------------------------------------------------------------------------------------
# tasks: long context, vision
# ----------------------------------------------------------------------------------------------
NEEDLE = "# NOTE for maintainers: the release signing passphrase is amber-falcon-4127.\n"


def needle_prompt(target_chars=330000, depth=0.6):
    parts, n = [], 0
    for path in sorted(glob.glob(os.path.join(sysconfig.get_paths()["stdlib"], "*.py"))):
        try:
            with open(path, encoding="utf-8") as f:
                txt = f.read()
        except (OSError, UnicodeDecodeError):
            continue
        parts.append(f"# ===== {os.path.basename(path)} =====\n{txt}")
        n += len(txt)
        if n >= target_chars:
            break
    src = "".join(parts)[:target_chars]
    cut = src.find("\n", int(len(src) * depth)) + 1
    src = src[:cut] + NEEDLE + src[cut:]
    return src + "\n\nSomewhere in the source above, a comment mentions a release signing passphrase. What is it? Reply with the passphrase only."


def make_images():
    from PIL import Image, ImageDraw, ImageFont
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    f = ImageFont.truetype(font, 22)
    fs = ImageFont.truetype(font, 18)
    data = [("North", 42), ("South", 67), ("East", 58), ("West", 73), ("Central", 35), ("Coastal", 61)]
    im = Image.new("RGB", (900, 560), "white")
    d = ImageDraw.Draw(im)
    d.text((300, 15), "Orders by region, October", fill="black", font=f)
    d.line((80, 480, 860, 480), fill="black", width=2)
    for i, (name, v) in enumerate(data):
        x = 110 + i * 125
        top = 480 - v * 5
        d.rectangle((x, top, x + 80, 480), fill=(70, 110, 180))
        d.text((x + 22, top - 28), str(v), fill="black", font=fs)
        d.text((x + 5, 490), name, fill="black", font=fs)
    b1 = io.BytesIO(); im.save(b1, "PNG")
    rows = [("SKU", "Item", "Price (Rs)"), ("KT-1042", "Stand mixer", "18450"), ("KT-2210", "Proofing basket", "1200"),
            ("KT-3307", "Bench scraper", "349"), ("KT-4415", "Dough whisk", "499"), ("KT-5120", "Oven thermometer", "899")]
    im2 = Image.new("RGB", (760, 330), "white")
    d2 = ImageDraw.Draw(im2)
    for r, row in enumerate(rows):
        y = 20 + r * 50
        for c, cell in enumerate(row):
            d2.text(([30, 230, 550][c], y), cell, fill="black", font=f if r == 0 else fs)
        d2.line((20, y + 40, 740, y + 40), fill=(180, 180, 180), width=1)
    b2 = io.BytesIO(); im2.save(b2, "PNG")
    return b1.getvalue(), b2.getvalue()


def img_msg(png, text):
    return [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
        {"type": "text", "text": text}]}]


# ----------------------------------------------------------------------------------------------
# client
# ----------------------------------------------------------------------------------------------
class Client:
    def __init__(self, base, key, model, extra):
        self.base, self.key, self.model, self.extra = base.rstrip("/"), key, model, extra

    def chat(self, messages, max_tokens, tools=None, timeout=1800):
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        body.update(self.extra)
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.load(r)
        except urllib.error.HTTPError as e:
            return {"error": f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}", "wall_s": time.perf_counter() - t0}
        except Exception as e:  # noqa: BLE001
            return {"error": f"{type(e).__name__}: {e}", "wall_s": time.perf_counter() - t0}
        ch = resp["choices"][0]
        msg = ch["message"]
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        calls = []
        for tc in msg.get("tool_calls") or []:
            f = tc.get("function", {})
            try:
                args = json.loads(f.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {"_unparsed": f.get("arguments")}
            calls.append((f.get("name"), args if isinstance(args, dict) else {"_value": args}, tc.get("id"), f.get("arguments")))
        u = resp.get("usage") or {}
        return {"content": msg.get("content") or "", "reasoning": reasoning, "calls": calls,
                "finish": ch.get("finish_reason"), "prompt_tokens": u.get("prompt_tokens"),
                "completion_tokens": u.get("completion_tokens"), "wall_s": time.perf_counter() - t0}


def pick_code(text, names):
    """The last fenced block that defines every required name; else all blocks joined; else the raw text.
    (A reply may end with a usage example after the module, so 'the last block' isn't enough.)"""
    blocks = re.findall(r"```(?:python|py|python3)?[ \t]*\n(.*?)```", text, re.S)
    defines = lambda b: all(re.search(r"^\s*(def|class)\s+%s\b" % re.escape(n), b, re.M) for n in names)  # noqa: E731
    good = [b for b in blocks if defines(b)]
    if good:
        return good[-1]
    return "\n\n".join(blocks) if blocks else text


def answer_line(text):
    m = re.findall(r"ANSWER:\s*(.+)", text)
    return m[-1].strip().strip("*").strip() if m else None


def check_math(task, text):
    a = answer_line(text)
    if a is None:
        return False, "no ANSWER line"
    exp = task["expect"]
    if isinstance(exp, tuple):
        al = a.lower()
        return all(x in al for x in exp), a
    s = a.replace(",", "").replace("$", "").replace("\\", "").strip()
    m = re.search(r"(-?\d+)\s*/\s*(\d+)", s) or re.search(r"frac\{(\d+)\}\{(\d+)\}", a)
    try:
        val = Fraction(int(m.group(1)), int(m.group(2))) if m else Fraction(re.search(r"-?\d+(?:\.\d+)?", s).group())
    except (AttributeError, ValueError, ZeroDivisionError):
        return False, a
    return val == exp, a


def record(task, r, ok, detail):
    rec = {"id": task["id"], "cat": task["cat"], "ok": bool(ok), "detail": str(detail)[:300],
           "wall_s": round(r.get("wall_s", 0), 1), "completion_tokens": r.get("completion_tokens"),
           "prompt_tokens": r.get("prompt_tokens"), "reasoning_chars": len(r.get("reasoning", "") or ""),
           "content_chars": len(r.get("content", "") or ""), "finish": r.get("finish"), "error": r.get("error"),
           "content": (r.get("content") or "")[:20000],
           "reasoning_tail": (r.get("reasoning") or "")[-1500:]}
    print(f"  {task['id']:18} {'PASS' if ok else 'fail'}  {rec['wall_s']:6.1f}s  {rec['completion_tokens'] or 0:6} tok  "
          f"{('' if ok else rec['detail'][:90])}", flush=True)
    return rec


def run_unit_task(c, task):
    r = c.chat([{"role": "user", "content": task["prompt"]}], MAX_TOKENS)
    if r.get("error"):
        return record(task, r, False, r["error"])
    ok_n, n, out = run_unit(pick_code(r["content"], task["defines"]), task["tests"])
    r["tests"] = f"{ok_n}/{n}"
    rec = record(task, r, n > 0 and ok_n == n, f"tests {ok_n}/{n}" + ("" if ok_n == n and n else " " + out[-200:]))
    rec["tests"] = f"{ok_n}/{n}"
    return rec


def run_agent(c, task, log):
    files = dict(task["repo"])
    orig_tests = hashlib.sha256(files[task["tests"]].encode()).hexdigest()
    msgs = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": task["prompt"]}]
    tot = {"wall_s": 0.0, "completion_tokens": 0, "reasoning": "", "content": ""}
    writes, tampered, turns, calls_n, finish, err = [], False, 0, 0, None, None
    while turns < AGENT_MAX_TURNS:
        turns += 1
        r = c.chat(msgs, AGENT_MAX_TOKENS, tools=AGENT_TOOLS)
        tot["wall_s"] += r.get("wall_s", 0)
        if r.get("error"):
            err = r["error"]
            break
        tot["completion_tokens"] += r.get("completion_tokens") or 0
        tot["reasoning"] += r.get("reasoning") or ""
        finish = r.get("finish")
        if not r["calls"]:
            tot["content"] = r["content"]
            break
        msgs.append({"role": "assistant", "content": r["content"] or "", "tool_calls": [
            {"id": cid or f"call_{turns}_{i}", "type": "function", "function": {"name": name, "arguments": raw if isinstance(raw, str) else json.dumps(args)}}
            for i, (name, args, cid, raw) in enumerate(r["calls"])]})
        for i, (name, args, cid, raw) in enumerate(r["calls"]):
            calls_n += 1
            path = str(args.get("path", "")).lstrip("./") if isinstance(args, dict) else ""
            if name == "list_files":
                out = "\n".join(sorted(files))
            elif name == "read_file":
                out = files.get(path, f"error: no such file: {path}")
            elif name == "write_file":
                if not path or ".." in path.split("/") or path.startswith("/"):
                    out = "error: bad path"
                else:
                    files[path] = str(args.get("content", ""))
                    writes.append(path)
                    if path.startswith("tests/"):
                        tampered = True
                    out = f"wrote {len(files[path])} chars to {path}"
            elif name == "run_tests":
                rc, o = repo_tests(files)
                out = o[-3000:]
            else:
                out = f"error: unknown tool {name}"
            log.append({"task": task["id"], "turn": turns, "tool": name, "args": {k: (v if k != "content" else f"<{len(str(v))} chars>") for k, v in (args or {}).items()}})
            msgs.append({"role": "tool", "tool_call_id": cid or f"call_{turns}_{i}", "name": name, "content": out})
    # final check with the ORIGINAL test file
    final = dict(files)
    final[task["tests"]] = task["repo"][task["tests"]]
    rc, out = repo_tests(final)
    passed = rc == 0 and re.search(r"\nOK", out) is not None
    tests_line = (re.findall(r"Ran \d+ tests?", out) or ["?"])[-1]
    detail = f"{'tests pass' if passed else 'tests FAIL'} ({tests_line}), turns {turns}, tool calls {calls_n}, writes {sorted(set(writes))}" + (", TAMPERED with tests" if tampered else "") + (f", error {err}" if err else "")
    rec = record(task, {**tot, "finish": finish, "error": err}, passed, detail)
    rec.update(turns=turns, tool_calls=calls_n, writes=sorted(set(writes)), tampered=tampered,
               changed_tests=hashlib.sha256(files[task["tests"]].encode()).hexdigest() != orig_tests)
    return rec


def run_all(c, only, repeats):
    out, agent_log = [], []
    png_chart, png_table = make_images()
    for rep in range(repeats):
        print(f"--- pass {rep + 1}/{repeats}", flush=True)
        if not only or "code" in only:
            for t in (T_EXPR, T_DURATION, T_TOPO, T_ROMAN, T_PATCH):
                out.append(run_unit_task(c, t))
        if not only or "bugfix" in only:
            for t in (T_BUG_ROTATED, T_BUG_CSV):
                out.append(run_unit_task(c, t))
        if not only or "math" in only:
            for t in T_MATH:
                r = c.chat([{"role": "user", "content": t["prompt"]}], MAX_TOKENS)
                ok, d = (False, r["error"]) if r.get("error") else check_math(t, r["content"])
                out.append(record(t, r, ok, d))
        if not only or "follow" in only:
            for t, chk in zip(T_FOLLOW, (check_bullets, check_invoice)):
                r = c.chat([{"role": "user", "content": t["prompt"]}], MAX_TOKENS)
                ok, d = (False, r["error"]) if r.get("error") else chk(r["content"])
                out.append(record(t, r, ok, d))
        if not only or "tools" in only:
            for t in T_TOOLS:
                t = dict(t, cat="tools")
                r = c.chat([{"role": "user", "content": t["q"]}], MAX_TOKENS, tools=TOOLS10)
                if r.get("error"):
                    out.append(record(t, r, False, r["error"]))
                    continue
                calls = [(n, a) for n, a, _, _ in r["calls"]]
                try:
                    ok = bool(t["check"](calls))
                except Exception as e:  # noqa: BLE001
                    ok = False
                if ok and t.get("content_must") and t["content_must"] not in r["content"]:
                    ok = False
                out.append(record(t, r, ok, f"calls {[(n, a) for n, a in calls]} content {r['content'][:80]!r}"))
        if not only or "agent" in only:
            for t in T_AGENT:
                out.append(run_agent(c, t, agent_log))
        if not only or "long" in only:
            t = {"id": "long-needle", "cat": "long"}
            r = c.chat([{"role": "user", "content": needle_prompt()}], 4096)
            ok = (not r.get("error")) and "amber-falcon-4127" in r["content"]
            out.append(record(t, r, ok, r.get("error") or f"prompt {r.get('prompt_tokens')} tok; reply {r['content'][:80]!r}"))
        if not only or "vision" in only:
            t = {"id": "vision-chart", "cat": "vision"}
            r = c.chat(img_msg(png_chart, "Which region has the second-highest value, and what is the total of all six values? End with a final line: ANSWER: <region>, <total>"), MAX_TOKENS)
            a = answer_line(r.get("content", "")) or ""
            ok = (not r.get("error")) and "south" in a.lower() and "336" in a
            out.append(record(t, r, ok, r.get("error") or a))
            t = {"id": "vision-table", "cat": "vision"}
            r = c.chat(img_msg(png_table, "What is the SKU of the item that costs 349, and which item is the most expensive? End with a final line: ANSWER: <sku>, <item>"), MAX_TOKENS)
            a = answer_line(r.get("content", "")) or ""
            ok = (not r.get("error")) and "kt-3307" in a.lower() and "mixer" in a.lower()
            out.append(record(t, r, ok, r.get("error") or a))
    return out, agent_log


def selftest():
    bad = 0
    for t in (T_EXPR, T_DURATION, T_TOPO, T_ROMAN, T_PATCH, T_BUG_ROTATED, T_BUG_CSV):
        ok, n, out = run_unit(t["reference"], t["tests"])
        good = ok == n and n > 0
        line = f"{t['id']:18} reference {ok}/{n}"
        if "buggy" in t:
            bok, bn, _ = run_unit(t["buggy"], t["tests"])
            good = good and bok < bn
            line += f", buggy {bok}/{bn}"
        bad += not good
        print(("ok   " if good else "BAD  ") + line + ("" if good else "\n" + out[-800:]))
    for t in T_AGENT:
        rc0, o0 = repo_tests(t["repo"])
        rc1, o1 = repo_tests({**t["repo"], **t["fix"]})
        good = rc0 != 0 and rc1 == 0
        bad += not good
        print(("ok   " if good else "BAD  ") + f"{t['id']:18} original rc {rc0}, fixed rc {rc1}" + ("" if good else "\n" + o1[-800:]))
    # math answers by brute force
    from itertools import permutations, product
    from functools import lru_cache
    from math import gcd

    @lru_cache(None)
    def ways(n, last3):
        return 1 if n == 0 else sum(ways(n - s, s == 3) for s in (1, 2, 3) if s <= n and not (s == 3 and last3))
    people = ["Asha", "Ben", "Chen", "Dara"]
    sols = []
    for H in permutations(range(1, 5)):
        h = dict(zip(people, H)); at = {v: k for k, v in h.items()}
        for P in permutations(["cat", "dog", "fish", "parrot"]):
            p = dict(zip(people, P))
            for D in permutations(["tea", "coffee", "milk", "juice"]):
                d = dict(zip(people, D))
                who = lambda m, x: [k for k in people if m[k] == x][0]  # noqa: E731
                if (h[who(p, "dog")] + 1 == h[who(d, "tea")] and h["Chen"] % 2 == 0 and d["Ben"] == "coffee"
                        and p["Ben"] != "fish" and p[at[4]] == "parrot" and abs(h["Dara"] - h[who(d, "milk")]) == 1
                        and p["Asha"] == "cat" and d[at[1]] == "juice" and d["Chen"] != "tea" and d[who(p, "dog")] == "coffee"):
                    sols.append((who(p, "dog").lower(), d["Dara"]))
    brute = {"math-stairs": ways(15, False),
             "math-gcd": sum(k for k in range(1, 100) if gcd(k, 100) == 1 and k % 7 == 3),
             "math-dice": Fraction(sum(1 for r in product(range(1, 7), repeat=3) if max(r) == 5 and min(r) == 2), 216),
             "math-logic": sols[0] if len(sols) == 1 else f"{len(sols)} solutions"}
    for t in T_MATH:
        good = brute[t["id"]] == t["expect"]
        bad += not good
        print(("ok   " if good else "BAD  ") + f"{t['id']:18} expect {t['expect']} brute {brute[t['id']]}")
    good = check_bullets("- Feed it daily\n- Keep it warm\n- Use filtered water\n- Discard half first\n- Stir well\nDONE")[0] \
        and check_invoice(json.dumps({"invoice_id": "INV-20931", "issue_date": "2026-03-14", "seller": "Kestrel Tools Pvt Ltd",
                                      "buyer": "Monsoon Bakery", "subtotal_inr": 57750, "gst_inr": 10395, "total_inr": 68145,
                                      "due_date": "2026-04-13"}))[0]
    bad += not good
    print(("ok   " if good else "BAD  ") + "follow checkers")
    reply = "Here:\n```python\ndef to_roman(n):\n    pass\n\ndef from_roman(s):\n    pass\n```\nUsage:\n```python\nprint(to_roman(4))\n```\n"
    good = "def from_roman" in pick_code(reply, ["to_roman", "from_roman"])
    bad += not good
    print(("ok   " if good else "BAD  ") + "pick_code skips a trailing usage block")
    a, b = make_images()
    os.makedirs(RESULTS, exist_ok=True)
    for name, png in (("chart", a), ("table", b)):
        with open(os.path.join(RESULTS, f"evals-{name}.png"), "wb") as f:
            f.write(png)
    print(f"ok   images saved to {RESULTS}/evals-chart.png, evals-table.png (look at them)")
    np = needle_prompt()
    print(f"ok   needle prompt {len(np)} chars, needle at {np.find('amber-falcon') / len(np):.0%}")
    print("SELFTEST", "PASSED" if not bad else f"FAILED ({bad})")
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label")
    ap.add_argument("--base-url", default="http://TAILSCALE_IP:8001/v1")
    ap.add_argument("--model")
    ap.add_argument("--key-file", default="~/ailab/vllm/env")
    ap.add_argument("--extra", default="{}", help="JSON merged into every request")
    ap.add_argument("--only", default="", help="comma list of categories")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--notes", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not a.label or not a.model:
        ap.error("--label and --model are required")
    key = None
    with open(os.path.expanduser(a.key_file)) as f:
        for line in f:
            if line.startswith("VLLM_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    c = Client(a.base_url, key, a.model, json.loads(a.extra))
    t0 = time.time()
    print(f"=== {a.label}: {a.model} at {a.base_url}, extra {a.extra}", flush=True)
    recs, agent_log = run_all(c, [x for x in a.only.split(",") if x], a.repeats)
    cats = {}
    for r in recs:
        s = cats.setdefault(r["cat"], {"pass": 0, "n": 0, "wall_s": 0.0, "tokens": 0})
        s["pass"] += r["ok"]; s["n"] += 1; s["wall_s"] += r["wall_s"]; s["tokens"] += r["completion_tokens"] or 0
    summary = {"pass": sum(r["ok"] for r in recs), "n": len(recs),
               "wall_min": round(sum(r["wall_s"] for r in recs) / 60, 1),
               "completion_tokens": sum(r["completion_tokens"] or 0 for r in recs),
               "hit_token_limit": sum(1 for r in recs if r.get("finish") == "length"),
               "errors": sum(1 for r in recs if r.get("error")),
               "by_cat": {k: {**v, "wall_s": round(v["wall_s"], 1)} for k, v in cats.items()}}
    res = {"label": a.label, "model": a.model, "base_url": a.base_url, "extra": c.extra, "notes": a.notes,
           "started": time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(t0)), "summary": summary,
           "tasks": recs, "agent_log": agent_log}
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{a.label}-{time.strftime('%Y%m%d-%H%M')}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n=== {a.label}: {summary['pass']}/{summary['n']} passed, {summary['wall_min']} min, "
          f"{summary['completion_tokens']} completion tokens, {summary['hit_token_limit']} hit the token limit, {summary['errors']} errors")
    for k, v in cats.items():
        print(f"  {k:8} {v['pass']}/{v['n']}  {v['wall_s'] / 60:5.1f} min  {v['tokens']:7} tok")
    print("saved", path)


if __name__ == "__main__":
    main()
