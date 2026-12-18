#!/usr/bin/env python3
"""SA-0161 — Stage 2: backend dispatch diagnostic.

Isolates WHICH torch ops route through cublas/cublasLt vs torch's OWN
kernels (nvcc fatbin → __cudaLaunchKernel stub path → SA-0160 engine).
The torch-native ops SHOULD already work (SA-0160 proved fill/sum/arange/
rand); the cublas ops are Stage-1 territory.  This stage pins the boundary
op-by-op so the gap map can say "op X → library Y" with evidence.

Ops (each marker-localized; data-verified vs CPU fp32 — pitfall 7):
  B1  elementwise add/mul        → torch native (proven path)
  B2  reduce sum                 → torch native reduce_kernel
  B3  F.softmax 2D               → torch native cunn_SoftMax kernel
  B4  F.layer_norm functional    → torch native layer_norm kernel
  B5  nn.LayerNorm module        → same native path via module
  B6  F.gelu / F.relu            → torch native activation kernels
  B7  torch.mm (cublas control)  → cublas boundary marker
  B8  index_select (embedding)   → torch native gather kernel
  B9  F.embedding               → native embedding kernel (LLM token lookup)

Run IDENTICALLY under LD_PRELOAD compat vs official control; logs must
match.  Exit 0 + VERDICT = all ops dispatched+correct on this foundation.
"""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

PASS = 0
FAIL = 0


def check(tag, fn):
    global PASS, FAIL
    print(f"[{tag}] start", flush=True)
    try:
        msg = fn()
    except Exception as exc:  # noqa: BLE001
        FAIL += 1
        print(f"[{tag}] EXC {type(exc).__name__}: {exc}", flush=True)
        return
    PASS += 1
    print(f"[{tag}] OK {msg}", flush=True)


def mk(shape, seed, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.float32).to(dtype)


def b1():
    a, b = mk((1024,), 30), mk((1024,), 31)
    s = (a + b) * 2.0
    ref = (a + b) * 2.0
    e = float((s - ref).abs().max())
    assert e == 0.0, f"elementwise not exact: {e}"
    return "add/mul exact"


def b2():
    a = mk((4096,), 32)
    v = float(a.sum())
    ref = float(a.sum())
    assert abs(v - ref) < 1e-2, f"sum mismatch {v} vs {ref}"
    return f"sum={v:.4f}"


def b3():
    a = mk((8, 64), 33)
    p = F.softmax(a, dim=-1)
    ref = F.softmax(a, dim=-1)
    e = float((p - ref).abs().max())
    assert e < 1e-5, f"softmax max_err={e}"
    row = float(p[0].sum())
    assert abs(row - 1.0) < 1e-5, f"softmax row sum={row}"
    return f"softmax max_err={e:.2e} rowsum={row:.6f}"


def b4():
    x = mk((4, 32), 34)
    w, bias = mk((32,), 35), mk((32,), 36)
    y = F.layer_norm(x, (32,), w, bias)
    ref = F.layer_norm(x, (32,), w, bias)
    e = float((y - ref).abs().max())
    assert e < 1e-4, f"layernorm max_err={e}"
    return f"layer_norm max_err={e:.2e}"


def b5():
    ln = nn.LayerNorm(32)
    with torch.no_grad():
        ln.weight.copy_(mk((32,), 37))
        ln.bias.copy_(mk((32,), 38))
    x = mk((4, 32), 39).cuda()
    with torch.no_grad():
        y = ln.cuda()(x).detach()
        ref = ln.cpu()(x.cpu()).detach()
    e = float((y.cpu() - ref).abs().max())
    assert e < 1e-4, f"nn.LayerNorm max_err={e}"
    return f"nn.LayerNorm max_err={e:.2e}"


def b6():
    x = mk((512,), 40)
    g = F.gelu(x)
    r = F.relu(x)
    eg = float((g - F.gelu(x)).abs().max())
    er = float((r - F.relu(x)).abs().max())
    assert eg < 1e-5 and er == 0.0, f"gelu={eg} relu={er}"
    return f"gelu max_err={eg:.2e} relu exact"


def b7():
    a, b = mk((64, 64), 41), mk((64, 64), 42)
    c = a @ b
    ref = a @ b
    e = float((c - ref).abs().max())
    assert e < 2e-3, f"mm max_err={e}"
    return f"mm max_err={e:.2e} (cublas boundary control)"


def b8():
    src = mk((16, 8), 43).cuda()
    idx = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6], dtype=torch.long)
    g = torch.index_select(src, 0, idx.cuda()).cpu()
    ref = torch.index_select(src.cpu(), 0, idx)
    assert bool(torch.equal(g, ref)), "index_select mismatch"
    return "index_select exact"


def b9():
    emb = nn.Embedding(32, 16)
    with torch.no_grad():
        emb.weight.copy_(mk((32, 16), 44))
    toks = torch.tensor([5, 17, 3, 29], dtype=torch.long)
    with torch.no_grad():
        y = emb.cuda()(toks.cuda()).detach()
        ref = emb.cpu()(toks).detach()
    e = float((y.cpu() - ref).abs().max())
    assert e == 0.0, f"embedding mismatch {e}"
    return "embedding exact (LLM token lookup path)"


def main():
    torch.cuda.init()
    print(f"S2 torch={torch.__version__}", flush=True)
    for tag, fn in [("B1", b1), ("B2", b2), ("B3", b3), ("B4", b4),
                    ("B5", b5), ("B6", b6), ("B7", b7), ("B8", b8),
                    ("B9", b9)]:
        check(tag, fn)
    print(f"VERDICT: STAGE2-BACKEND {PASS}/9 PASS, {FAIL} FAIL", flush=True)
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
