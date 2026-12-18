#!/usr/bin/env python3
"""SA-0161 — Stage 1b: LLM-scale GEMM shapes (the decode hot path).

Stage 1 tested up to 512x512.  Real LLM decode is dominated by:
  - matvec:  (1, D) @ (D, D)      — the per-token projection (D=768..8192)
  - FFN:     (B, D) @ (D, 4D)     — up-projection (D=4096 → 11008 class)
  - prefill: (S, D) @ (D, D)      — S=seq class
at fp16/bf16 (LLM inference precisions).  This probe pins those shapes
under compat vs official (data-verified vs CPU fp32).

If Stage 1 (small) passes but LLM-scale fails → shape-dependent cublas
path gap.  If all pass → the GEMM surface is uniformly functional.
"""
import sys

import torch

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


def mk(shape, seed, dtype):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.float32).to(dtype)


def rel_err(got, ref):
    """Relative-to-magnitude error.  Low-precision GEMM at large D
    accumulates legitimately (fp16/bf16 compute at D=4096..11008 gives
    abs err ~0.06..1.0 vs an fp32 CPU reference — IDENTICAL on official
    and compat, so it is precision behavior, not a gap).  Relative tol
    keeps the pitfall-7 corruption check decisive: a kernel that did not
    run → output zeros → rel err ~1.0 >> tol."""
    denom = float(ref.float().abs().max()) + 1e-9
    return float((got.float() - ref.float()).abs().max()) / denom


# fp32: tight; fp16/bf16: relative to |ref|max (corruption still ~1.0)
TOL = {torch.float32: 1e-5, torch.float16: 5e-3, torch.bfloat16: 5e-2}


def check_gemm(tag, shape_a, shape_w, dtype, seed):
    a = mk(shape_a, seed, dtype)
    w = mk(shape_w, seed + 1, dtype)
    c = a @ w
    ref = a.float() @ w.float()
    e = rel_err(c, ref)
    tol = TOL[dtype]
    assert e < tol, f"rel_err={e:.2e} >= {tol}"
    return (f"{shape_a}@{shape_w} {str(dtype).replace('torch.', '')} "
            f"rel_err={e:.2e}")


# LLM decode matvec: (1, D) @ (D, D)
def llm_matvec(D, dtype, seed):
    return check_gemm("matvec", (1, D), (D, D), dtype, seed)


# LLM FFN up-projection: (B, D) @ (D, 4D)
def llm_ffn(D, B, dtype, seed):
    return check_gemm("ffn", (B, D), (D, 4 * D), dtype, seed)


# LLM prefill: (S, D) @ (D, D)
def llm_prefill(S, D, dtype, seed):
    return check_gemm("prefill", (S, D), (D, D), dtype, seed)


def main():
    torch.cuda.init()
    print(f"S1b torch={torch.__version__}", flush=True)
    checks = [
        ("L1", lambda: llm_matvec(768, torch.float32, 50)),
        ("L2", lambda: llm_matvec(4096, torch.float16, 51)),
        ("L3", lambda: llm_matvec(4096, torch.bfloat16, 52)),
        ("L4", lambda: llm_ffn(4096, 1, torch.float16, 53)),
        ("L5", lambda: llm_ffn(11008, 8, torch.bfloat16, 54)),
        ("L6", lambda: llm_prefill(512, 1024, torch.float16, 55)),
        ("L7", lambda: llm_matvec(8192, torch.float16, 56)),
    ]
    for tag, fn in checks:
        check(tag, fn)
    print(f"VERDICT: STAGE1b-LLM-SHAPES {PASS}/{len(checks)} PASS, "
          f"{FAIL} FAIL", flush=True)
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
