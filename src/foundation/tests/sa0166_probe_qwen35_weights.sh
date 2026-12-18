#!/usr/bin/env bash
# SA-0166 Stage-2 probe 2: exact weight-key distribution of Qwen3.5-2B
# shard (read-only) — decides the load strategy (text-only vs cond-gen).
set -uo pipefail
PY="$HOME/opencuda-venv-manual/bin/python"

"$PY" - <<'PYEOF'
import json, re, collections
p = "/home/lucy/phase23/models/Qwen3.5-2B/model.safetensors.index.json"
with open(p) as f:
    idx = json.load(f)
wm = idx["weight_map"]
groups = collections.Counter()
sizes = collections.Counter()
for k in wm:
    if k.startswith("model.language_model."):
        g = "language_model"
    elif k.startswith("model.visual."):
        g = "visual"
    elif k.startswith("mtp."):
        g = "mtp"
    else:
        g = "OTHER:" + k
    groups[g] += 1
print("key groups:", dict(groups))
# mtp keys in full
print("mtp keys:", sorted(k for k in wm if k.startswith("mtp.")))
# per-layer tensor names for one linear-attention layer and one full-attention layer
for lyr in ("0", "3"):
    ks = sorted(k for k in wm if f".layers.{lyr}." in k)
    print(f"layer {lyr} tensors ({len(ks)}):")
    for k in ks:
        print("   ", k)
PYEOF

echo
echo "== safetensors header: tensor dtypes + shapes (read-only, no full load) =="
"$PY" - <<'PYEOF'
import json, struct
p = "/home/lucy/phase23/models/Qwen3.5-2B/model.safetensors-00001-of-00001.safetensors"
with open(p, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
header.pop("__metadata__", None)
import collections
dt = collections.Counter(v["dtype"] for v in header.values())
print("dtype counts:", dict(dt))
total = 0
for k, v in header.items():
    shape = v["shape"]
    nel = 1
    for s in shape:
        nel *= s
    es = {"F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "U8": 1}.get(v["dtype"], 0)
    total += nel * es
print(f"total weight bytes (from header): {total} = {total/2**30:.3f} GiB")
# biggest tensors
def nb(v):
    nel = 1
    for s in v["shape"]:
        nel *= s
    es = {"F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "U8": 1}.get(v["dtype"], 0)
    return nel * es
big = sorted(header.items(), key=lambda kv: -nb(kv[1]))[:12]
for k, v in big:
    print(f"   {k}: {v['shape']} {v['dtype']} = {nb(v)/2**20:.1f} MiB")
# mtp tensors detail
print("mtp tensors:")
for k, v in sorted(header.items()):
    if k.startswith("mtp."):
        print(f"   {k}: {v['shape']} {v['dtype']}")
PYEOF
echo "PROBE2 DONE"
