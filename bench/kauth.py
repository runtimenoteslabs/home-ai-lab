#!/usr/bin/env python3
"""Run one of knapcio's stdlib bench scripts unchanged, adding 'Authorization: Bearer $VLLM_API_KEY' to every
urllib Request (our server needs a key; his scripts send none). Timing code is untouched.
Usage: VLLM_API_KEY=... python3 -I kauth.py <script.py> [script args...]"""
import os
import runpy
import sys
import urllib.request

_KEY = os.environ["VLLM_API_KEY"]
_orig_init = urllib.request.Request.__init__


def _init(self, *a, **kw):
    _orig_init(self, *a, **kw)
    self.add_header("Authorization", "Bearer " + _KEY)


urllib.request.Request.__init__ = _init
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
