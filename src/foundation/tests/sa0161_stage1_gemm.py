#!/usr/bin/env python3
"""SA-0161 (T-foundation-llm-feasibility-probe) — Stage 1: GEMM gap probe.

THE core question: does torch.matmul/mm/bmm/addmm/linear (the LLM's dominant
op class) run on the current foundation?  torch routes these through
cublas/cublasLt (libtorch_cuda.so references 71 cublas* + 16 cublasLt*
symbols — see sa0161_forensics_libs.sh F3c).  cublas/cublasLt are the
OFFICIAL nvidia-wheel libs with ZERO cudart references (F3a) — they talk to
the driver directly, so the compat libcudart layer is NOT structurally on
their path.  This probe verifies that EMPIRICALLY (data-verifying, pitfall 7:
every check compares against a CPU fp32 reference — fresh cuda memory reads
as zeros, so exception-catching alone gives false negatives).

Run IDENTICALLY under:
  A) LD_PRELOAD=<compat .so>   (the foundation)
  B) no preload                (official cudart control)
Logs must match on: per-check OK/err lines + VERDICT.  Determinism: fixed
seed, no pointers/timings.

Checks (each marker-localized so a loud-wall abort pinpoints the gap):
  G1  torch.mm fp32 64x64 @ 64x64        (cublasSgemm/GemmEx path)
  G2  torch.matmul fp32 2D               (same, dispatch layer)
  G3  torch.bmm fp32 (8,32,32)           (cublas batched / strided-batched)
  G4  F.linear fp32 (addmm)              (what LLM layers actually call)
  G5  torch.mm fp16                      (cublasGemmEx fp16-compute path)
  G6  torch.mm bf16                      (cublasGemmEx bf16 path)
  G7  torch.mm fp32 512x512              (different kernel/algo selection)
  G8  mm with transposed operand         (cublas op-flag axis: A^T @ B)
  G9  addmm with beta/alpha              (bias-add GEMM fusion path)
Exit 0 + "VERDICT: STAGE1-GEMM <n>/<n> PASS" = GEMM path fully functional;
any FAIL/abort localizes the gap via the last [G*] marker.
"""
import sys

import torch
import torch.nn.functional as F

PASS = 0
FAIL = 0


def check(tag, fn):
    """Run one GEMM check; verify data vs CPU fp32 reference. Loud, marked."""
    global PASS, FAIL
    print(f"[{tag}] start", flush=True)
    try:
        msg = fn()
    except Exception as exc:  # noqa: BLE001 — record whatever torch raises
        FAIL += 1
        print(f"[{tag}] EXC {type(exc).__name__}: {exc}", flush=True)
        return
    PASS += 1
    print(f"[{tag}] OK {msg}", flush=True)


def ref_mm(a, b):
    return a.float() @ b.float()  # CPU fp32 ground truth


def mk(shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.float32).to(dtype)


def max_err(got, ref):
    return float((got.float() - ref.float()).abs().max())


# fp32 checks: tight tolerance (cublas fp32 accum vs CPU fp32: ~1e-5 scale)
TOL32 = 2e-3


def g1():
    a, b = mk((64, 64), torch.float32, 1), mk((64, 64), torch.float32, 2)
    c = a @ b
    e = max_err(c, ref_mm(a, b))
    assert e < TOL32, f"max_err={e} >= {TOL32}"
    return f"64x64@64x64 max_err={e:.2e}"


def g2():
    a, b = mk((32, 48), torch.float32, 3), mk((48, 16), torch.float32, 4)
    c = torch.matmul(a, b)
    e = max_err(c, ref_mm(a, b))
    assert e < TOL32, f"max_err={e} >= {TOL32}"
    return f"matmul 32x48@48x16 max_err={e:.2e}"


def g3():
    a, b = mk((8, 32, 32), torch.float32, 5), mk((8, 32, 32), torch.float32, 6)
    c = torch.bmm(a, b)
    ref = torch.stack([a[i].float() @ b[i].float() for i in range(8)])
    e = max_err(c, ref)
    assert e < TOL32, f"max_err={e} >= {TOL32}"
    return f"bmm 8x32x32 max_err={e:.2e}"


def g4():
    x, w, bias = mk((16, 64), torch.float32, 7), mk((32, 64), torch.float32, 8), \
        mk((32,), torch.float32, 9)
    y = F.linear(x, w, bias)
    ref = x.float() @ w.float().T + bias.float()
    e = max_err(y, ref)
    assert e < TOL32, f"max_err={e} >= {TOL32}"
    return f"linear 16x64->32 max_err={e:.2e}"


def g5():
    a, b = mk((64, 64), torch.float16, 10), mk((64, 64), torch.float16, 11)
    c = a @ b
    e = max_err(c, ref_mm(a, b))
    assert e < 0.05, f"max_err={e} >= 0.05 (fp16)"
    return f"mm fp16 max_err={e:.2e}"


def g6():
    a, b = mk((64, 64), torch.bfloat16, 12), mk((64, 64), torch.bfloat16, 13)
    c = a @ b
    e = max_err(c, ref_mm(a, b))
    assert e < 0.5, f"max_err={e} >= 0.5 (bf16)"
    return f"mm bf16 max_err={e:.2e}"


def g7():
    a, b = mk((512, 512), torch.float32, 14), mk((512, 512), torch.float32, 15)
    c = a @ b
    e = max_err(c, ref_mm(a, b))
    assert e < TOL32 * 4, f"max_err={e} (512-deep dot accumulates more)"
    return f"mm 512x512 max_err={e:.2e}"


def g8():
    a, b = mk((64, 64), torch.float32, 16), mk((64, 64), torch.float32, 17)
    c = a.T @ b  # transposed-operand axis (cublas opN/opT flags)
    ref = a.float().T @ b.float()
    e = max_err(c, ref)
    assert e < TOL32, f"max_err={e} >= {TOL32}"
    return f"A^T@B max_err={e:.2e}"


def g9():
    x, w, bias = mk((16, 64), torch.float32, 18), mk((32, 64), torch.float32, 19), \
        mk((32,), torch.float32, 20)
    y = torch.addmm(bias, x, w.T, beta=2.0, alpha=0.5)
    ref = 2.0 * bias.float() + 0.5 * (x.float() @ w.float().T)
    e = max_err(y, ref)
    assert e < TOL32, f"max_err={e} >= {TOL32}"
    return f"addmm beta=2 alpha=0.5 max_err={e:.2e}"


def main():
    torch.cuda.init()
    print(f"S1 torch={torch.__version__} cuda={torch.version.cuda}", flush=True)
    for tag, fn in [("G1", g1), ("G2", g2), ("G3", g3), ("G4", g4),
                    ("G5", g5), ("G6", g6), ("G7", g7), ("G8", g8),
                    ("G9", g9)]:
        check(tag, fn)
    print(f"VERDICT: STAGE1-GEMM {PASS}/9 PASS, {FAIL} FAIL", flush=True)
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
