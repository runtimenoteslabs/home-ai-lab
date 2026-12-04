#!/usr/bin/env python3
"""make_pico12 (ailab, 4 Dec 2026): build the pico12 overlay's model.py from the image's stock file.

Appends the install hook of ops/ailab_pico12.py to vLLM's models/inkling2/nvidia/model.py (image c2dc759f) and refuses
any other input. With AILAB_PICO12 unset the hook does nothing, so the built file behaves like the stock one.

  IMAGE=vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e
  docker run --rm --entrypoint cat "$IMAGE" /usr/local/lib/python3.14/dist-packages/vllm/models/inkling2/nvidia/model.py > model.stock.py
  python3 -I make_pico12.py model.stock.py model.py
"""
import hashlib
import sys

STOCK_SHA = "d5a4b105fd4dcf15619b8fd4ff783e6b9b056ae0076d72ba8aafc752c76b797d"
TAIL = '__all__ = ["Inkling2ForConditionalGeneration"]\n'
HOOK = (
    "\n\n# ailab: pico12 overlay (AILAB_PICO12; does nothing when unset), appended by make_pico12.py\n"
    "import sys as _ailab_sys  # noqa: E402\n\n"
    "from .ops import ailab_pico12 as _ailab_pico12  # noqa: E402\n\n"
    "_ailab_pico12.install(_ailab_sys.modules[__name__])\n"
)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    data = open(src, "rb").read()
    got = hashlib.sha256(data).hexdigest()
    if got != STOCK_SHA:
        sys.exit(f"make_pico12: {src} sha256 {got} is not the image's stock model.py ({STOCK_SHA})")
    text = data.decode()
    if not text.endswith(TAIL):
        sys.exit("make_pico12: stock model.py does not end with its __all__ line")
    out = (text + HOOK).encode()
    open(dst, "wb").write(out)
    print(f"in  {src} sha256 {got}")
    print(f"out {dst} sha256 {hashlib.sha256(out).hexdigest()}")


if __name__ == "__main__":
    main()
