#!/usr/bin/env python3
"""SA-0170 — small-dispatch threshold scan: for a grid of (m, n) shapes,
compare the inherited kernel, pipe64, and pipe32 device times (the host
picks pipe32 when blocks64 < C163_PIPE_SMALL_BLOCKS; this scan finds the
empirical crossover so the threshold is set on data, not heuristic).

Runs IN-PROCESS via ctypes-free torch routes only: the three variants are
selected by OCRT_C163_PIPE (0/2/1) — but that env is cached per process,
so the runner (sa0170_threshold_scan.sh) runs this probe three times.

Storage = the model hot route (x @ w.t(), classic T/N). Output:
  SCAN m=<m> n=<n> k=<k> blocks64=<b> us=<us>
"""
import argparse
import sys

import torch

REPS = 20
WARMUP = 5


def dev_time_us(fn):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    ts = []
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    for _ in range(REPS):
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        ts.append(ev0.elapsed_time(ev1) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


SHAPES = []
for m, n in ((121, 256), (121, 384), (121, 512), (121, 768), (121, 1024),
             (121, 1280), (121, 1536), (121, 2048),
             (256, 512), (256, 1024), (256, 1280), (256, 1536),
             (1024, 1280), (1024, 5120)):
    SHAPES.append((m, n, 1536))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1536)
    args = ap.parse_args()
    torch.cuda.init()
    torch.backends.cuda.enable_cudnn_sdp(False)
    import os
    print(f"S170-SCAN OCRT_C163_PIPE="
          f"{os.environ.get('OCRT_C163_PIPE', '(unset)')}", flush=True)
    torch.manual_seed(31)
    dt = torch.bfloat16
    for m, n, k in SHAPES:
        x = torch.randn(m, k, dtype=dt, device="cuda") * 0.05
        w = torch.randn(n, k, dtype=dt, device="cuda") * 0.05
        us = dev_time_us(lambda: torch.mm(x, w.t()))
        b64 = ((n + 63) // 64) * ((m + 63) // 64)
        print(f"SCAN m={m} n={n} k={k} blocks64={b64} us={us:.1f}",
              flush=True)
        del x, w
    torch.cuda.empty_cache()
    print("S170-SCAN-DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
