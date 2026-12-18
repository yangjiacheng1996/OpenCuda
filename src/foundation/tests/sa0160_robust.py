#!/usr/bin/env python3
"""SA-0160 (T-foundation-compat-launch) — robustness test (PERSISTED; PM
rework: the original 50-round run was exploratory — this is the reproducible
form, wired into build_compat160.sh --run as the `robust_verify` section).

Covers the three axes the stage-3 differential does NOT:
  R1  50-round repeated-launch stress — the materialization cache-hit path
      (fill + reduce kernels, 50 iterations) with per-iteration data asserts
      + live-tensor memory delta == 0 (no-leak; probed: allocated returns
      to baseline, delta=0 under compat; the caching-allocator `reserved`
      pool is informational — it legitimately grows).
  R2  mixed kernel sequence (fill / mul / add / arange / reduce) with data
      asserts — different kernels → different fatbin records → multiple
      materializations in one process.
  R3  non-default-stream launch (the engine's stream-borrow path) +
      cross-stream ordering (side-stream result readable after synchronize).

Determinism: output lines carry no pointers/timings — the compat and
official runs must diff byte-identical (the battery checks this).
Exit 0 + "VERDICT: ROBUST-OK" = pass; any failure prints
"VERDICT: ROBUST-FAIL <axis>" and exits non-zero (loud, data-verifying —
pitfall 7: fresh cuda memory reads as zeros, so every assert uses
non-zero constants + expected sums).
"""
import sys

import torch


def fail(msg):
    print(f"VERDICT: ROBUST-FAIL {msg}", flush=True)
    sys.exit(1)


torch.cuda.init()

# ---- R1: 50-round cache-hit stress (fill + reduce, repeated) -------------
base_alloc = torch.cuda.memory_allocated()
for i in range(50):
    x = torch.full((1024,), float(i + 1), device="cuda")  # fill kernel
    s = float(x.sum())                                     # reduce kernel
    if abs(s - 1024.0 * (i + 1)) >= 1e-2:
        fail(f"R1 iter {i}: sum={s} expected {1024.0 * (i + 1)}")
    del x
delta_alloc = torch.cuda.memory_allocated() - base_alloc
if delta_alloc != 0:
    fail(f"R1 live-tensor memory delta {delta_alloc} (leak?)")
print("R1-OK 50 rounds cache-hit: data correct every iter, alloc delta=0",
      flush=True)

# ---- R2: mixed kernel sequence (multiple fatbin records materialize) -----
a = torch.ones(256, device="cuda") * 3.0      # fill + mul kernels
if float(a.sum()) != 768.0:
    fail(f"R2 ones*3 sum={float(a.sum())} expected 768.0")
b = torch.zeros(128, device="cuda") + 5.0     # (memset-or-fill) + add kernels
if float(b[0]) != 5.0 or float(b.sum()) != 640.0:
    fail(f"R2 zeros+5 wrong: b0={float(b[0])} sum={float(b.sum())}")
c = torch.arange(100, device="cuda", dtype=torch.float32)  # arange kernel
if float(c.sum()) != 4950.0:
    fail(f"R2 arange sum={float(c.sum())} expected 4950.0")
print("R2-OK mixed kernels (fill/mul/add/arange/reduce) correct", flush=True)

# ---- R3: non-default stream (engine stream-borrow path) + ordering -------
with torch.cuda.stream(torch.cuda.Stream()):
    d = torch.full((64,), 9.0, device="cuda")
    if float(d[0]) != 9.0 or float(d.sum()) != 576.0:
        fail(f"R3 side-stream fill wrong: d0={float(d[0])} sum={float(d.sum())}")
torch.cuda.synchronize()
e = d * 2.0   # default stream reads side-stream result (ordering)
if float(e.sum()) != 1152.0:
    fail(f"R3 post-sync mul wrong: sum={float(e.sum())} expected 1152.0")
print("R3-OK non-default stream launch + cross-stream ordering correct",
      flush=True)

print("VERDICT: ROBUST-OK", flush=True)
sys.exit(0)