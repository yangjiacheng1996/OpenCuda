#!/usr/bin/env python3
"""SA-0161 — refined OQ-33 timing decomposition (which launch pays the scan).

The first timing pass showed an anomaly: torch.full +28.8us/launch under
compat (matches the O(n)=23718 registry scan in __cudaLaunchKernel), but
a+b only +1.0us (≈ no scan).  This probe decomposes the variables:

  P0  torch.empty x N        — allocation only, NO kernel (allocator cost)
  P1  torch.full x N         — fill kernel, new alloc/iter (the anomaly)
  P2  a+b out-of-place x N   — add kernel, new alloc/iter
  P3  x.add_(1) in-place x N — add kernel, NO alloc (isolates launch)
  P4  softmax x N            — native reduce-family kernel, no alloc
  P5  mm x N                 — cublas (compat-bypass control)

If P3 ≈ P2 ≈ +0us → the add-family kernels don't pay the scan (their
launch path differs from fill's); if P3 ≈ +28us → every stub launch pays
and P2's first-pass number was an artifact.  P0 isolates allocator cost.
P5 confirms cublas ≈ 0 overhead (driver-direct).

Timing is informational (not diffed).  Usage: sa0161_timing2.py [N]
"""
import sys
import time

import torch


def seg(name, n, fn):
    # warmup (materialization + allocator pools outside the clock)
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1e3
    print(f"{name} n={n} wall_ms={dt:.1f} per_iter_us={dt * 1e3 / n:.1f}",
          flush=True)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    torch.cuda.init()

    seg("P0 empty(no-kernel)", n, lambda: torch.empty(256, device="cuda"))

    seg("P1 full(fill)", n,
        lambda: torch.full((256,), 3.0, device="cuda"))

    a = torch.randn(256, device="cuda")
    b = torch.randn(256, device="cuda")
    seg("P2 add(out-of-place)", n, lambda: a + b)

    x = torch.randn(256, device="cuda")
    seg("P3 add_(in-place)", n, lambda: x.add_(1.0))

    y = torch.randn(8, 64, device="cuda")
    seg("P4 softmax", n, lambda: torch.softmax(y, dim=-1))

    m1 = torch.randn(64, 64, device="cuda")
    m2 = torch.randn(64, 64, device="cuda")
    seg("P5 mm(cublas)", n // 10, lambda: m1 @ m2)

    print("VERDICT: TIMING2-DONE", flush=True)


if __name__ == "__main__":
    main()
