#!/usr/bin/env python3
"""make_q4_allowlist (6 Dec 2026): overlay of the qwen4 image's model_executor/models/config.py that adds "dflash" to the
speculative methods Qwen4ExpForConditionalGenerationConfig.verify_and_update_config accepts (stock: mtp, ngram, ngram_gpu;
anything else raises NotImplementedError). Use with make_q4_dflash.py's model.py, which adds the hidden-state capture the
DFlash2 drafter reads. Refuses any input but the stock file.
  python3 -I make_q4_allowlist.py config.stock.py config.py
"""
import hashlib
import sys

STOCK_SHA = "307e3633a8449cf0f401e976e3247a69504f9061be2eb7894b62b5af5e03848a"
OLD = ('            "mtp",\n'
       '            "ngram",\n'
       '            "ngram_gpu",\n'
       '        }:')
NEW = ('            "mtp",\n'
       '            "ngram",\n'
       '            "ngram_gpu",\n'
       '            "dflash",  # ailab: DFlash2 drafter with the aux capture in qwen4_exp model.py overlay\n'
       '        }:')


def main():
    src, dst = sys.argv[1], sys.argv[2]
    data = open(src, "rb").read()
    got = hashlib.sha256(data).hexdigest()
    if got != STOCK_SHA:
        sys.exit(f"make_q4_allowlist: {src} sha256 {got} is not the image's stock file ({STOCK_SHA})")
    text = data.decode()
    if text.count(OLD) != 1:
        sys.exit("make_q4_allowlist: anchor not found exactly once")
    text = text.replace(OLD, NEW)
    open(dst, "w").write(text)
    print("out", dst, hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
