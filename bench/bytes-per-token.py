#!/usr/bin/env python3
"""Weight bytes Inkling 2 Mini reads per generated token, from its safetensors headers.

Reads only the headers (tensor names, shapes and byte offsets), never the weights. Counts 8 of the
128 experts per token, the looped layers 6 to 17 three times, and leaves out the vision tower and
the embedding table (one row per token). Dividing memory bandwidth by the result gives the decode
ceiling without a draft.

  python3 ~/ailab/bench/bytes-per-token.py ~/models/Inkling-2-Mini        # at 219 GB/s
  python3 ~/ailab/bench/bytes-per-token.py ~/models/Inkling-2-Mini 273    # at NVIDIA's spec
"""
import glob
import json
import os
import re
import struct
import sys


def tensors(path):
    """Read tensor metadata without loading weight data."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


folder = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/models/Inkling-2-Mini")
bandwidth = float(sys.argv[2]) if len(sys.argv) > 2 else 219.0  # GB/s, measured memory copy on a GB10
shards = sorted(glob.glob(os.path.join(folder, "model-*.safetensors")))
if not shards:
    sys.exit(f"no model-*.safetensors in {folder}")

per_token = 0

for path in shards:
    for name, t in tensors(path).items():
        if (
            name == "__metadata__"
            or name.startswith("model.visual")
            or name == "model.llm.embed.weight"
        ):
            continue

        size = t["data_offsets"][1] - t["data_offsets"][0]

        # Each token uses 8 out of 128 experts.
        if ".mlp.experts." in name and t["shape"][0] == 128:
            size *= 8 / 128

        # These layers are processed three times.
        layer = re.search(r"\.layers\.(\d+)\.", name)
        if layer and 6 <= int(layer.group(1)) <= 17:
            size *= 3

        per_token += size

print(f"{per_token / 1e9:.2f} GB per token")
print(f"Estimated bandwidth limit: {bandwidth * 1e9 / per_token:.0f} tok/s at {bandwidth:g} GB/s")
