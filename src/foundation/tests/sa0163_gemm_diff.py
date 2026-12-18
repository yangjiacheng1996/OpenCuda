#!/usr/bin/env python3
"""SA-0163 — GPU GEMM differential probe (the Stage-2 acceptance target).

torch.matmul/mm/bmm/linear/addmm × fp32/fp16/bf16 × LLM-typical shapes,
run IDENTICALLY under:
  A) no preload                 (official cublas/cublasLt — the control)
  B) LD_PRELOAD = compat libcublas + libcublasLt pair ONLY
     (isolates the cublas layer; cudart stays official)
  C) LD_PRELOAD = compat libcudart + the cublas pair (full stack)

Two verdict layers (SA-0161 criteria, pitfall-1 discipline):
  1. DATA validity vs a CPU fp32 reference (pitfall 7: fresh cuda memory
     reads as zeros — exception-catching alone gives false negatives);
     tolerance calibrated per precision class (fp16/bf16 large-K
     accumulation is legitimate — relative-to-|ref|max, Corruption → ~1.0).
  2. BYTE-IDENTITY between runs: per-check MD5 digest of the result bits
     (`DIGEST <tag> <md5>` lines) — the runner diffs A vs B vs C digests.
     fp32 expected byte-identical (the inherited Kahan kernel matches the
     official sequential accumulation on typical shapes); fp16/bf16 may
     legitimately differ in accumulation order (WMMA vs official) — then
     the tolerance layer + err-magnitude comparison is the criterion
     (recorded honestly, not forced).

NOTE (recorded finding): SA-0161's stage1/stage1b probes turned out
CPU-bound (their mk() never moved tensors to cuda) — THIS probe is the
GPU-based GEMM differential the earlier stages lacked. Their scripts stay
untouched (recorded-md5 fidelity); they are re-run as-is for the
"Stage 1/1b re-run IDENTICAL" acceptance line.

Determinism: fixed seeds; no pointers/timings in output.
"""
import hashlib
import sys

import torch
import torch.nn.functional as F

PASS = 0
FAIL = 0

DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
# relative-to-|ref|max tolerances (SA-0161 stage1b calibration)
TOL = {torch.float32: 2e-3, torch.float16: 5e-3, torch.bfloat16: 5e-2}


def mk(shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.float32).to(
        dtype=dtype, device="cuda")


def digest(t):
    # byte digest of the RESULT BITS (dtype-independent: view as ints)
    c = t.detach().contiguous()
    if c.dtype == torch.float32:
        b = c.view(torch.int32)
    else:
        b = c.view(torch.int16)
    return hashlib.md5(b.cpu().numpy().tobytes()).hexdigest()


def check(tag, fn):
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


def mm_check(tag, shape, dtype, seed):
    def f():
        a, b = mk(shape, dtype, seed), mk((shape[1], shape[1]), dtype,
                                          seed + 1)
        c = torch.mm(a, b)
        torch.cuda.synchronize()
        ref = a.float().cpu() @ b.float().cpu()
        e = float((c.float().cpu() - ref).abs().max())
        rel = e / (float(ref.abs().max()) + 1e-9)
        assert rel < TOL[dtype], f"rel_err={rel:.2e} >= {TOL[dtype]}"
        return (f"{shape}@{shape} {dtype} rel_err={rel:.2e} "
                f"DIGEST {tag} {digest(c)}")
    return f


def check_run(tag, fn):
    check(tag, fn)


# ---- op families -------------------------------------------------------------

def op_mm(tag, dtype, n=1024, seed=101):
    def f():
        a, b = mk((n, n), dtype, seed), mk((n, n), dtype, seed + 1)
        c = torch.mm(a, b)
        torch.cuda.synchronize()
        ref = a.float().cpu() @ b.float().cpu()
        rel = float((c.float().cpu() - ref).abs().max()) / (
            float(ref.abs().max()) + 1e-9)
        assert rel < TOL[dtype], f"rel_err={rel:.2e}"
        return f"mm {n}x{n} {dtype} rel={rel:.2e} DIGEST {tag} {digest(c)}"
    return f


def op_matmul2d(tag, dtype, seed=103):
    def f():
        a, b = mk((64, 128), dtype, seed), mk((128, 96), dtype, seed + 1)
        c = torch.matmul(a, b)
        torch.cuda.synchronize()
        ref = a.float().cpu() @ b.float().cpu()
        rel = float((c.float().cpu() - ref).abs().max()) / (
            float(ref.abs().max()) + 1e-9)
        assert rel < TOL[dtype], f"rel_err={rel:.2e}"
        return (f"matmul2d 64x128@128x96 {dtype} rel={rel:.2e} "
                f"DIGEST {tag} {digest(c)}")
    return f


def op_matmulT(tag, dtype, seed=105):
    def f():
        a, b = mk((128, 64), dtype, seed), mk((128, 96), dtype, seed + 1)
        c = a.T @ b
        torch.cuda.synchronize()
        ref = a.float().cpu().T @ b.float().cpu()
        rel = float((c.float().cpu() - ref).abs().max()) / (
            float(ref.abs().max()) + 1e-9)
        assert rel < TOL[dtype], f"rel_err={rel:.2e}"
        return f"matmulT {dtype} rel={rel:.2e} DIGEST {tag} {digest(c)}"
    return f


def op_bmm(tag, dtype, seed=107):
    def f():
        a, b = mk((8, 512, 512), dtype, seed), mk((8, 512, 512), dtype,
                                                  seed + 1)
        c = torch.bmm(a, b)
        torch.cuda.synchronize()
        ref = torch.stack([a[i].float().cpu() @ b[i].float().cpu()
                           for i in range(8)])
        rel = float((c.float().cpu() - ref).abs().max()) / (
            float(ref.abs().max()) + 1e-9)
        assert rel < TOL[dtype], f"rel_err={rel:.2e}"
        return f"bmm 8x512x512 {dtype} rel={rel:.2e} DIGEST {tag} {digest(c)}"
    return f


def op_linear(tag, dtype, seed=109):
    def f():
        x = mk((1, 4096), dtype, seed)
        w = mk((4096, 4096), dtype, seed + 1)
        bias = mk((4096,), dtype, seed + 2)
        y = F.linear(x, w, bias)
        torch.cuda.synchronize()
        ref = x.float().cpu() @ w.float().cpu().T + bias.float().cpu()
        rel = float((y.float().cpu() - ref).abs().max()) / (
            float(ref.abs().max()) + 1e-9)
        assert rel < TOL[dtype], f"rel_err={rel:.2e}"
        return (f"linear 1x4096->4096 {dtype} rel={rel:.2e} "
                f"DIGEST {tag} {digest(y)}")
    return f


def op_linear_prefill(tag, dtype, seed=112):
    # n>1 bias fusion (real prefill geometry): x (512,1024) @ w.T(1024,4096)
    def f():
        x = mk((512, 1024), dtype, seed)
        w = mk((4096, 1024), dtype, seed + 1)
        bias = mk((4096,), dtype, seed + 2)
        y = F.linear(x, w, bias)
        torch.cuda.synchronize()
        ref = x.float().cpu() @ w.float().cpu().T + bias.float().cpu()
        rel = float((y.float().cpu() - ref).abs().max()) / (
            float(ref.abs().max()) + 1e-9)
        assert rel < TOL[dtype], f"rel_err={rel:.2e}"
        return (f"linear-prefill 512x1024->4096 {dtype} rel={rel:.2e} "
                f"DIGEST {tag} {digest(y)}")
    return f


def op_linear_nobias(tag, dtype, seed=115):
    def f():
        x = mk((1, 2048), dtype, seed)
        w = mk((2048, 2048), dtype, seed + 1)
        y = F.linear(x, w, None)
        torch.cuda.synchronize()
        ref = x.float().cpu() @ w.float().cpu().T
        rel = float((y.float().cpu() - ref).abs().max()) / (
            float(ref.abs().max()) + 1e-9)
        assert rel < TOL[dtype], f"rel_err={rel:.2e}"
        return (f"linear-nobias 1x2048->2048 {dtype} rel={rel:.2e} "
                f"DIGEST {tag} {digest(y)}")
    return f


def op_addmm(tag, dtype, seed=118):
    def f():
        bias = mk((4096,), dtype, seed)
        x = mk((1, 4096), dtype, seed + 1)
        w = mk((4096, 4096), dtype, seed + 2)
        y = torch.addmm(bias, x, w.t())
        torch.cuda.synchronize()
        ref = bias.float().cpu() + x.float().cpu() @ w.float().cpu().t()
        # ^ beta=alpha=1 default: addmm(bias, x, w.t())
        rel = float((y.float().cpu() - ref).abs().max()) / (
            float(ref.abs().max()) + 1e-9)
        assert rel < TOL[dtype], f"rel_err={rel:.2e}"
        return f"addmm b1 {dtype} rel={rel:.2e} DIGEST {tag} {digest(y)}"
    return f


def op_addmm_ab(tag, dtype, seed=121):
    def f():
        bias = mk((32,), dtype, seed)
        x = mk((16, 64), dtype, seed + 1)
        w = mk((32, 64), dtype, seed + 2)
        y = torch.addmm(bias, x, w.t(), beta=2.0, alpha=0.5)
        torch.cuda.synchronize()
        ref = (2.0 * bias.float().cpu() +
               0.5 * (x.float().cpu() @ w.float().cpu().t()))
        rel = float((y.float().cpu() - ref).abs().max()) / (
            float(ref.abs().max()) + 1e-9)
        assert rel < TOL[dtype], f"rel_err={rel:.2e}"
        return f"addmm ab {dtype} rel={rel:.2e} DIGEST {tag} {digest(y)}"
    return f


def op_matmul3d(tag, dtype, seed=124):
    def f():
        a = mk((4, 1, 256), dtype, seed)
        b = mk((256, 128), dtype, seed + 1)
        y = torch.matmul(a, b)
        torch.cuda.synchronize()
        ref = a.float().cpu() @ b.float().cpu()
        rel = float((y.float().cpu() - ref).abs().max()) / (
            float(ref.abs().max()) + 1e-9)
        assert rel < TOL[dtype], f"rel_err={rel:.2e}"
        return f"matmul3d 4x1x256@256x128 {dtype} rel={rel:.2e} DIGEST {tag} {digest(y)}"
    return f


def main():
    torch.cuda.init()
    print(f"S163 torch={torch.__version__} cuda={torch.version.cuda}",
          flush=True)
    print(f"S163 allow_tf32={torch.backends.cuda.matmul.allow_tf32}",
          flush=True)
    ops = []
    for dt in ("fp32", "fp16", "bf16"):
        t = DT[dt]
        ops += [
            (f"mm1024_{dt}",        op_mm(f"mm1024_{dt}", t)),
            (f"mm64_{dt}",          op_mm(f"mm64_{dt}", t, n=64, seed=201)),
            (f"matmul2d_{dt}",      op_matmul2d(f"matmul2d_{dt}", t)),
            (f"matmulT_{dt}",       op_matmulT(f"matmulT_{dt}", t)),
            (f"bmm_{dt}",           op_bmm(f"bmm_{dt}", t)),
            (f"linear_{dt}",        op_linear(f"linear_{dt}", t)),
            (f"linearPre_{dt}",     op_linear_prefill(f"linearPre_{dt}", t)),
            (f"linearNb_{dt}",      op_linear_nobias(f"linearNb_{dt}", t)),
            (f"addmm_{dt}",         op_addmm(f"addmm_{dt}", t)),
            (f"addmmAB_{dt}",       op_addmm_ab(f"addmmAB_{dt}", t)),
            (f"matmul3d_{dt}",      op_matmul3d(f"matmul3d_{dt}", t)),
        ]
    for tag, fn in ops:
        check(tag, fn)
    total = len(ops)
    print(f"VERDICT: SA0163-GEMM-DIFF {PASS}/{total} PASS, {FAIL} FAIL",
          flush=True)
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
