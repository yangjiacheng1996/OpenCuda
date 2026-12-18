#!/usr/bin/env python3
"""SA-0161 — Stage 3: attention gap probe (ONE backend per process).

Attention is the second LLM op class after GEMM.  Routes to discover:
  manual      — matmul + softmax + matmul (cublas + torch-native chain)
  default     — F.scaled_dot_product_attention auto-dispatch
  math        — SDPA forced MATH backend (pure torch ops → cublas+native)
  flash       — SDPA forced FLASH_ATTENTION backend (torch OWN kernels:
                flash-attn fwd kernel in torch fatbins → stub-launch path)
  mem_efficient — SDPA forced EFFICIENT_ATTENTION (torch own cutlass kernels)
  cudnn       — SDPA forced CUDNN_ATTENTION (official cudnn wheel via driver:
                cudnn_attention_forward4call — the cudnn-necessity question)

Process isolation is REQUIRED: on the compat foundation an uncovered launch
path LOUD-ABORTs (cannot be caught) — so each backend runs in its own
process (see sa0161_run_probes.sh); the exit status + last marker + stderr
are the gap evidence.

Data verification: every backend compared vs a CPU fp32 manual-attention
reference (pitfall 7: data, not exceptions).  fp32 tol 2e-2; fp16 tol 0.1.

Usage: python sa0161_stage3_attention.py <backend>
Exit 0 + "VERDICT: ATTENTION-<backend> OK" = that route works on this
foundation with correct data.
"""
import sys

import torch
import torch.nn.functional as F

BACKENDS = {
    "math": torch.nn.attention.SDPBackend.MATH,
    "flash": torch.nn.attention.SDPBackend.FLASH_ATTENTION,
    "mem_efficient": torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
    "cudnn": torch.nn.attention.SDPBackend.CUDNN_ATTENTION,
}

B, H, S, D = 2, 4, 16, 64   # batch, heads, seq, head_dim (flash-friendly)


def cpu_ref(q, k, v, scale):
    """CPU fp32 manual attention: softmax(Q K^T * scale) V."""
    scores = q.float() @ k.float().transpose(-2, -1) * scale
    w = F.softmax(scores, dim=-1)
    return w @ v.float()


def run(backend):
    g = torch.Generator().manual_seed(100)
    q = torch.randn(B, H, S, D, generator=g).to(torch.float32)
    k = torch.randn(B, H, S, D, generator=g).to(torch.float32)
    v = torch.randn(B, H, S, D, generator=g).to(torch.float32)
    scale = 1.0 / (D ** 0.5)
    ref = cpu_ref(q, k, v, scale)

    if backend == "manual":
        print("[A-manual] start (matmul+softmax+matmul, fp32)", flush=True)
        scores = q @ k.transpose(-2, -1) * scale
        w = F.softmax(scores, dim=-1)
        out = w @ v
        e = float((out - ref).abs().max())
        assert e < 2e-2, f"manual attention max_err={e}"
        print(f"VERDICT: ATTENTION-manual OK max_err={e:.2e}", flush=True)
        return 0

    # SDPA routes: fp16 for flash/mem_eff/cudnn (they require half precisions;
    # MATH also tested in fp32 below).
    dt = torch.float16 if backend in ("flash", "mem_efficient", "cudnn") \
        else torch.float32
    qh, kh, vh = q.to(dt).cuda(), k.to(dt).cuda(), v.to(dt).cuda()
    refd = ref.to(dt)
    tol = 0.1 if dt == torch.float16 else 2e-2

    print(f"[A-{backend}] start (SDPA forced, dtype={dt})", flush=True)
    with torch.nn.attention.sdpa_kernel([BACKENDS[backend]]):
        out = F.scaled_dot_product_attention(qh, kh, vh)
    torch.cuda.synchronize()
    e = float((out.float().cpu() - refd.float()).abs().max())
    assert e < tol, f"SDPA-{backend} max_err={e} >= {tol}"
    print(f"VERDICT: ATTENTION-{backend} OK max_err={e:.2e}", flush=True)
    return 0


def main():
    torch.cuda.init()
    print(f"S3 torch={torch.__version__}", flush=True)
    backend = sys.argv[1] if len(sys.argv) > 1 else None
    if backend not in ("manual", "default") + tuple(BACKENDS):
        print(f"usage: {sys.argv[0]} <manual|default|{'|'.join(BACKENDS)}> "
              f"(default run got {backend!r})", flush=True)
        return 2
    if backend == "default":
        print("[A-default] start (SDPA auto-dispatch)", flush=True)
        g = torch.Generator().manual_seed(100)
        q = torch.randn(B, H, S, D, generator=g, dtype=torch.float32)
        k = torch.randn(B, H, S, D, generator=g, dtype=torch.float32)
        v = torch.randn(B, H, S, D, generator=g, dtype=torch.float32)
        ref = cpu_ref(q, k, v, 1.0 / (D ** 0.5))
        out = F.scaled_dot_product_attention(q.cuda(), k.cuda(), v.cuda())
        torch.cuda.synchronize()
        e = float((out.float().cpu() - ref).abs().max())
        assert e < 2e-2, f"SDPA-default max_err={e}"
        print(f"VERDICT: ATTENTION-default OK max_err={e:.2e}", flush=True)
        return 0
    return run(backend)


if __name__ == "__main__":
    sys.exit(main())
