#!/usr/bin/env python3
"""SA-0168 probe — safetensors header key structure (read-only)."""
import collections
import json
import struct
import sys

p = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B/model.safetensors"
with open(p, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    h = json.loads(f.read(n))
h.pop("__metadata__", None)
keys = list(h.keys())
print("total keys:", len(keys))
tops = collections.Counter(k.split(".")[0] for k in keys)
print("top-level prefixes:", dict(tops))
two = collections.Counter(".".join(k.split(".")[:2]) for k in keys)
print("two-level prefixes (top 12):", dict(two.most_common(12)))
print("sample:", keys[:5])
