#!/usr/bin/env python3
"""capture_hermes_prompt: record the system prompt and tool schemas Hermes Agent sends, without a model.

Starts a local OpenAI-compatible stub that saves every chat request to a JSONL file and answers "OK.".
Point a throwaway copy of your Hermes config at it, send one message, then convert the capture with
`qh2.py --prepare-hermes`. Your real Hermes config and memories are not touched or read.

  python3 -I capture_hermes_prompt.py capture.jsonl 18089 &
  mkdir -p /tmp/hermes-capture/home /tmp/hermes-capture/repo
  sed '0,/base_url: /s#base_url: .*#base_url: http://127.0.0.1:18089/v1#' ~/.hermes/config.yaml \
      > /tmp/hermes-capture/home/config.yaml
  (cd /tmp/hermes-capture/repo && HERMES_HOME=/tmp/hermes-capture/home hermes chat -q "Reply with OK." --oneshot -Q)
  kill %1
  rm -rf /tmp/hermes-capture      # the copied config holds your API keys
  python3 -I qh2.py --prepare-hermes capture.jsonl hermes_prompt.json

The first run in a fresh HERMES_HOME installs Hermes's tools there, which takes a few minutes.
Check hermes_prompt.json before sharing it: it contains your Hermes system prompt.
"""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OUT = sys.argv[1]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            return self._send(200, {"object": "list", "data": [{"id": "qwen4-35b-a3b", "object": "model"}]})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        with open(OUT, "a") as f:
            f.write(json.dumps({"path": self.path, "body": body}) + "\n")
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            base = {"id": "stub-1", "object": "chat.completion.chunk", "created": int(time.time()),
                    "model": body.get("model")}
            for chunk in ({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "OK."},
                                                "finish_reason": None}]},
                          {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                          {**base, "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                                                            "total_tokens": 2}}):
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        self._send(200, {"id": "stub-1", "object": "chat.completion", "model": body.get("model"),
                         "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK."},
                                      "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2])), Handler).serve_forever()
