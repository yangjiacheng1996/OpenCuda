#!/usr/bin/env python3
"""SA-0160 (T-foundation-compat-launch) — wall DATA verification (pitfall 7).

The OQ-28 acceptance probe: the SA-0159 silent-corruption repro, now
data-verifying. Fresh cudaMalloc memory reads as zeros, so a checksum of
zeros proves nothing — the probe uses NON-ZERO constants + expected sums:

  torch.full((4,), 7.0)  → x0=7.0 sum=28.0   (fill kernel must run)
  torch.arange(1., 9.)   → arange_sum=36.0   (arange kernel must run)

Three outcomes, three verdicts:
  KERNELS-RUN     exit 0 — correct data (real launch works)
  LOUD-WALL-ABORT process dies with [ocrt-compat] LOUD-WALL on stderr
                  (the wall is loud — OQ-28 fixed; build script detects it)
  SILENT-CORRUPT  exit 2 with x0=0.0/sum=0.0 — REGRESSION, never accept
                  (this is exactly the SA-0159 stage-10 silent wall)

Run identically under:
  A) LD_PRELOAD=<compat .so>
  B) no preload (official cudart control → must be KERNELS-RUN)
"""
import sys

print("WALL-PROBE-START", flush=True)
import torch  # noqa: E402

x = torch.full((4,), 7.0, device="cuda")   # fill kernel
v0 = float(x[0].item())                    # D2H memcpy, no kernel
s = float(x.sum())                         # reduction kernel
a = torch.arange(1.0, 9.0, device="cuda")  # arange kernel
asum = float(a.sum())                      # reduction kernel

print(f"WALL-PROBE-DATA x0={v0} sum={s} arange_sum={asum}", flush=True)

if v0 == 7.0 and s == 28.0 and asum == 36.0:
    print("VERDICT: KERNELS-RUN", flush=True)
    sys.exit(0)

if v0 == 0.0 and s == 0.0 and asum == 0.0:
    print("VERDICT: SILENT-CORRUPT (kernels did not run; data corrupt — "
          "OQ-28 regression)", flush=True)
    sys.exit(2)

print(f"VERDICT: WRONG-DATA x0={v0} sum={s} arange_sum={asum}", flush=True)
sys.exit(3)