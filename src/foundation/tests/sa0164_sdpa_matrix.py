#!/usr/bin/env python3
"""SA-0164 — SDPA backend availability matrix (ONE backend×dtype per
process; the SA-0161 stage-3 process-isolation pattern: on the compat
foundation an uncovered launch path LOUD-ABORTs, so each cell runs in its
own process — the exit status + last marker are the evidence).

cudnn is DISABLED globally (PM decision — not probed; the zero-load proof
is the E8 maps check of the E2E battery).

Usage: python sa0164_sdpa_matrix.py <backend> <dtype>
  backend ∈ {flash, mem_efficient, math}
  dtype   ∈ {fp32, fp16, bf16}

Data-verified vs a CPU fp32 manual-attention reference (pitfall 7).
Tolerances: absolute, O(1)-scaled inputs (SA-0161 stage-3 class):
  fp32 2e-2 · fp16 0.1 · bf16 0.25  (corruption → O(1), still caught).

Exit 0 + "VERDICT: SDPA-<backend>-<dtype> OK max_err=..." = the route
works on this stack with correct data; non-zero + EXC/abort = the gap
evidence (which backend, which dtype, on which stack).
"""
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

BACKENDS = {
    "math": SDPBackend.MATH,
    "flash": SDPBackend.FLASH_ATTENTION,
    "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
}
DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
TOL = {torch.float32: 2e-2, torch.float16: 0.1, torch.bfloat16: 0.25}

B, H, S, D = 2, 4, 16, 64   # batch, heads, seq, head_dim (SA-0161 stage-3)


def cpu_ref(q, k, v, scale):
    scores = q.float() @ k.float().transpose(-2, -1) * scale
    w = F.softmax(scores, dim=-1)
    return w @ v.float()


def main():
    # PM decision: cudnn SDPA disabled process-wide (this probe never asks
    # for it; the flag also keeps the loader away from the cudnn wheel).
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.cuda.init()
    backend = sys.argv[1] if len(sys.argv) > 1 else None
    dtype = sys.argv[2] if len(sys.argv) > 2 else None
    if backend not in BACKENDS or dtype not in DT:
        print(f"usage: {sys.argv[0]} "
              f"<{'|'.join(BACKENDS)}> <{'|'.join(DT)}> "
              f"(got {backend!r}, {dtype!r})", flush=True)
        return 2
    dt = DT[dtype]
    g = torch.Generator().manual_seed(100)
    q = torch.randn(B, H, S, D, generator=g).to(dt)
    k = torch.randn(B, H, S, D, generator=g).to(dt)
    v = torch.randn(B, H, S, D, generator=g).to(dt)
    scale = 1.0 / (D ** 0.5)
    ref = cpu_ref(q, k, v, scale)
    qh, kh, vh = q.cuda(), k.cuda(), v.cuda()
    tol = TOL[dt]
    print(f"[M-{backend}-{dtype}] start (SDPA forced, dtype={dt})", flush=True)
    try:
        with sdpa_kernel([BACKENDS[backend]]):
            out = F.scaled_dot_product_attention(qh, kh, vh)
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001 — dispatch-level refusal is DATA
        print(f"UNAVAILABLE {type(exc).__name__}: "
              f"{str(exc).splitlines()[0][:200]}", flush=True)
        print(f"VERDICT: SDPA-{backend}-{dtype} UNAVAILABLE", flush=True)
        return 0   # availability recorded; NOT a stack failure
    e = float((out.float().cpu() - ref).abs().max())
    if e >= tol:
        print(f"VERDICT: SDPA-{backend}-{dtype} FAIL max_err={e:.2e} "
              f">= {tol}", flush=True)
        return 1
    print(f"VERDICT: SDPA-{backend}-{dtype} OK max_err={e:.2e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
