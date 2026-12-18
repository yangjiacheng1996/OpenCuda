#!/usr/bin/env python3
"""SA-0161 — OQ-33 performance pre-warning probe: launch-overhead timing.

The compat launch path does a LINEAR registry scan per launch (O(n), torch
n=23718, SA-0160 OQ-33) under a mutex.  An LLM decode step issues
hundreds-to-thousands of torch-native kernel launches per token (cublas
launches BYPASS compat — driver-direct).  This probe measures the per-launch
overhead so the LLM-scale impact can be estimated:

  T1  N1 fill-kernel launches (torch.full)        — native stub path
  T2  N2 elementwise ops (add)                    — native stub path
  T3  N3 small matmuls (64x64)                    — cublas path (control)
  T4  sync

Output: wall ms + per-launch ms per segment — COMPARE compat vs official.
No correctness asserts here (sa0160_robust covers data); this is timing.
Determinism note: timings are informational only (not diffed); the OK lines
are what must match.

Usage: python sa0161_timing.py [N1 N2 N3]   (defaults 2000 1000 200)
"""
import sys
import time

import torch


def main():
    n1 = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    n2 = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    n3 = int(sys.argv[3]) if len(sys.argv) > 3 else 200

    torch.cuda.init()
    torch.cuda.synchronize()

    # warmup (allocator + first-launch materialization outside the clock)
    for _ in range(10):
        x = torch.full((256,), 1.0, device="cuda")
        y = x + 1.0
        z = torch.randn(64, 64, device="cuda") @ torch.randn(64, 64,
                                                             device="cuda")
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for i in range(n1):
        torch.full((256,), float(i % 7 + 1), device="cuda")
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    print(f"T1 fill n={n1} wall_ms={(t1 - t0) * 1e3:.1f} "
          f"per_launch_us={(t1 - t0) * 1e6 / n1:.1f}", flush=True)

    a = torch.randn(1024, device="cuda")
    b = torch.randn(1024, device="cuda")
    t0 = time.perf_counter()
    for _ in range(n2):
        a + b
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    print(f"T2 add n={n2} wall_ms={(t1 - t0) * 1e3:.1f} "
          f"per_launch_us={(t1 - t0) * 1e6 / n2:.1f}", flush=True)

    m1 = torch.randn(64, 64, device="cuda")
    m2 = torch.randn(64, 64, device="cuda")
    t0 = time.perf_counter()
    for _ in range(n3):
        m1 @ m2
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    print(f"T3 mm n={n3} wall_ms={(t1 - t0) * 1e3:.1f} "
          f"per_launch_us={(t1 - t0) * 1e6 / n3:.1f}", flush=True)

    print("VERDICT: TIMING-DONE", flush=True)


if __name__ == "__main__":
    main()
