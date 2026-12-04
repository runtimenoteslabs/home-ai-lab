#!/usr/bin/env python3
"""make_cert_model (ailab, 4 Dec 2026): build the cert overlay's model.py from the pico12 overlay's model.py.

Appends the install hook of ops/ailab_cert.py after ailab_pico12's hook (the cert wraps pico's _apply_head and its
post-load hook, so it must install second). Refuses any input but make_pico12.py's output (c464db71...). With
AILAB_CERT_HEAD unset the hook does nothing, so the built file behaves like the pico12 one.

  python3 -I make_cert_model.py ~/ailab/vllm/overlay/ailab-pico12/model.py model.py
"""
import hashlib
import sys

PICO_SHA = "c464db71759a1aa9f1180ec7aa8d21cf64b57cfc6fb78c5fa9adffe2f1a44832"
PICO_TAIL = "_ailab_pico12.install(_ailab_sys.modules[__name__])\n"
HOOK = (
    "\n# ailab: certified greedy head (AILAB_CERT_HEAD; does nothing when unset), appended by make_cert_model.py\n"
    "from .ops import ailab_cert as _ailab_cert  # noqa: E402\n\n"
    "_ailab_cert.install(_ailab_sys.modules[__name__])\n"
)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    data = open(src, "rb").read()
    got = hashlib.sha256(data).hexdigest()
    if got != PICO_SHA:
        sys.exit(f"make_cert_model: {src} sha256 {got} is not make_pico12.py's model.py ({PICO_SHA})")
    text = data.decode()
    if not text.endswith(PICO_TAIL):
        sys.exit("make_cert_model: the pico12 model.py does not end with its install line")
    out = (text + HOOK).encode()
    open(dst, "wb").write(out)
    print(f"in  {src} sha256 {got}")
    print(f"out {dst} sha256 {hashlib.sha256(out).hexdigest()}")


if __name__ == "__main__":
    main()
