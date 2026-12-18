#!/usr/bin/env python3
"""SA-0163 Stage-1 trace workload — WHICH cublas symbols does torch's GEMM
family actually call on this build (torch 2.14.1+cu130, RTX 4070 sm_89)?

Run under LD_PRELOAD=libsa0163_trace_shim.so (forwards to the OFFICIAL
cublas/cublasLt — TEST-ONLY observation; no compat involved). Each op is
wrapped in a `=== SECTION <tag> ===` marker (stdout) so the stderr trace
can be sliced per op. Fixed seeds, deterministic shapes (typical LLM
geometry: 1024^2 mm, 8x512x512 bmm, 1x4096 @ 4096x4096 linear, ...).

This probe answers: classic (GemmEx/Sgemm*) vs cublasLt (LtMatmul) per op,
compute types, layouts/orders, epilogues, handle lifecycle, workspace use.
"""
import sys

import torch
import torch.nn.functional as F

DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def mk(shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    # SA-0163: tensors MUST live on the GPU — the whole point is tracing the
    # cublas path (SA-0161 stage1/1b probes turned out CPU-bound; recorded as
    # a finding, their scripts stay untouched for recorded-md5 fidelity).
    return torch.randn(shape, generator=g, dtype=torch.float32).to(
        dtype=dtype, device="cuda")


def section(tag):
    # marker on BOTH streams: stdout for the record, stderr so the trace log
    # alone can be sliced per op (first run lost the section correlation).
    print(f"=== SECTION {tag} ===", flush=True)
    print(f"=== SECTION {tag} ===", file=sys.stderr, flush=True)


def run(tag, fn):
    section(tag)
    try:
        fn()
        torch.cuda.synchronize()
        print(f"--- done {tag}", flush=True)
    except Exception as exc:  # noqa: BLE001 — trace records whatever happens
        print(f"--- EXC {tag}: {type(exc).__name__}: {exc}", flush=True)


def mm(dtype):
    def f():
        a, b = mk((1024, 1024), dtype, 101), mk((1024, 1024), dtype, 102)
        torch.mm(a, b)
    return f


def matmul2d(dtype):
    def f():
        a, b = mk((64, 128), dtype, 103), mk((128, 96), dtype, 104)
        torch.matmul(a, b)
    return f


def matmul_t(dtype):
    def f():
        a, b = mk((128, 64), dtype, 105), mk((128, 96), dtype, 106)
        a.T @ b  # transposed-operand axis
    return f


def bmm(dtype):
    def f():
        a, b = mk((8, 512, 512), dtype, 107), mk((8, 512, 512), dtype, 108)
        torch.bmm(a, b)
    return f


def linear(dtype):
    def f():
        x = mk((1, 4096), dtype, 109)
        w = mk((4096, 4096), dtype, 110)
        bias = mk((4096,), dtype, 111)
        F.linear(x, w, bias)
    return f


def linear_nobias(dtype):
    def f():
        x = mk((1, 2048), dtype, 112)
        w = mk((2048, 2048), dtype, 113)
        F.linear(x, w, None)
    return f


def addmm(dtype):
    def f():
        bias = mk((4096,), dtype, 114)
        x = mk((1, 4096), dtype, 115)
        w = mk((4096, 4096), dtype, 116)
        torch.addmm(bias, x, w.t())
    return f


def addmm_ab(dtype):
    def f():
        bias = mk((32,), dtype, 117)
        x = mk((16, 64), dtype, 118)
        w = mk((32, 64), dtype, 119)
        torch.addmm(bias, x, w.t(), beta=2.0, alpha=0.5)
    return f


def matmul3d(dtype):
    def f():
        a = mk((4, 1, 256), dtype, 120)   # broadcast matmul (batched)
        b = mk((256, 128), dtype, 121)
        torch.matmul(a, b)
    return f


def main():
    torch.cuda.init()
    print(f"S163 torch={torch.__version__} cuda={torch.version.cuda}",
          flush=True)
    print(f"S163 allow_tf32={torch.backends.cuda.matmul.allow_tf32}",
          flush=True)
    for dt in ("fp32", "fp16", "bf16"):
        run(f"mm_{dt}", mm(DT[dt]))
        run(f"matmul2d_{dt}", matmul2d(DT[dt]))
        run(f"matmulT_{dt}", matmul_t(DT[dt]))
        run(f"bmm_{dt}", bmm(DT[dt]))
        run(f"linear_{dt}", linear(DT[dt]))
        run(f"linear_nobias_{dt}", linear_nobias(DT[dt]))
        run(f"addmm_{dt}", addmm(DT[dt]))
        run(f"addmm_ab_{dt}", addmm_ab(DT[dt]))
        run(f"matmul3d_{dt}", matmul3d(DT[dt]))
    print("VERDICT: TRACE-WORKLOAD DONE", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
