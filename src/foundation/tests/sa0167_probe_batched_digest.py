#!/usr/bin/env python3
"""SA-0167 — Stage 1 verification probe: batched strided-batched single
launch (OQ-39).  Runs under whatever LD_PRELOAD config is active
(official control = TEST-ONLY / FULL compat = target; OCRT_C163_BATCHED=0
forces the SA-0163 per-item loop for the digest A/B bit-identity proof).

Sections (one process; runner picks):
  digest : deterministic bmm suite -> per-shape DIGEST (md5 of result bits,
           SA-0163 convention) + rel vs the per-item mm reference (GPU).
           The A/B comparison (batched ON vs OCRT_C163_BATCHED=0) proves
           BIT-IDENTITY between the single strided-batched launch and the
           per-item loop (each output element: one thread, inherited
           arithmetic — deterministic, no atomics).
  ctypes : direct cublasGemmStridedBatchedEx unit checks via the PUBLIC
           signature (enum values = public cublas_api.h/library_types.h,
           SA-0163 transcription): normal strides + stride-0 broadcast
           (the public API allows it; torch may materialize instead) +
           batch=1 degenerate.  Reference = torch (per-item), tolerance =
           SA-0163 precision-class TOL.

NO timing here (the SA-0166 bmm probe owns timing — comparable baseline).
Determinism: fixed seeds (SA-0163 mk() convention); no pointers/timings in
output -> digests comparable ACROSS PROCESSES and across stacks.
"""
import argparse
import ctypes
import hashlib
import sys

import torch

DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
# relative-to-|ref|max tolerances (SA-0163 stage1b calibration — same gate)
TOL = {torch.float32: 2e-3, torch.float16: 5e-3, torch.bfloat16: 5e-2}

# public enum values (cublas_api.h / library_types.h — SA-0163 transcription)
CUDA_R_32F, CUDA_R_16F, CUDA_R_16BF = 0, 2, 14
CUBLAS_COMPUTE_32F = 68
CUBLAS_OP_N, CUBLAS_OP_T = 0, 1
CUBLAS_GEMM_DEFAULT = -1

PASS = 0
FAIL = 0


def mk(shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.float32).to(
        dtype=dtype, device="cuda")


def digest(t):
    # byte digest of the RESULT BITS (SA-0163 convention: dtype-independent)
    c = t.detach().contiguous()
    if c.dtype == torch.float32:
        b = c.view(torch.int32)
    else:
        b = c.view(torch.int16)
    return hashlib.md5(b.cpu().numpy().tobytes()).hexdigest()


def rel_err(got, ref):
    e = float((got.float() - ref.float()).abs().max())
    return e / (float(ref.abs().max()) + 1e-9)


def check(tag, fn):
    global PASS, FAIL
    try:
        msg = fn()
    except Exception as exc:  # noqa: BLE001 — record whatever is raised
        FAIL += 1
        print(f"[{tag}] EXC {type(exc).__name__}: {exc}", flush=True)
        return
    PASS += 1
    print(f"[{tag}] OK {msg}", flush=True)


# ---- digest suite: deterministic bmm shapes --------------------------------
# (SA-0166 OQ-39 shapes + SA-0163 diff shape + edge/transposed/broadcast)
BMM_SHAPES = [
    # (name, batch, m, n, k, dtype, seed, variant)
    ("bmm64-512-f32",   64, 512,  512,  512, "fp32",  201, "plain"),
    ("bmm64-512-bf16",  64, 512,  512,  512, "bf16",  202, "plain"),
    ("bmm32-1536-f32",  32, 1536, 1536, 1536, "fp32", 203, "plain"),
    ("bmm32-1536-bf16", 32, 1536, 1536, 1536, "bf16", 204, "plain"),
    ("bmm8-512-f32",    8,  512,  512,  512, "fp32",  207, "plain"),
    ("bmm8-512-bf16",   8,  512,  512,  512, "bf16",  208, "plain"),
    ("bmm-edge-nsq-f32", 4, 37,   53,   29,  "fp32",  209, "plain"),
    ("bmm-edge-nsq-bf16", 4, 37,  53,   29,  "bf16",  210, "plain"),
    ("bmm-transA-f32",  8,  64,   64,   64,  "fp32",  211, "transA"),
    ("bmm-transB-f32",  8,  64,   64,   64,  "fp32",  212, "transB"),
    ("bmm-transBoth-bf16", 8, 96, 64,   48,  "bf16",  213, "transBoth"),
    ("bmm-b1-f32",      1,  512,  512,  512, "fp32",  214, "plain"),
    ("bmm-b2-f32",      2,  128,  128,  128, "fp32",  215, "plain"),
    ("bmm-bcast-f32",   8,  64,   64,   64,  "fp32",  216, "bcastA"),
]


def op_bmm_digest(name, batch, m, n, k, dtname, seed, variant):
    def f():
        dt = DT[dtname]
        if variant == "bcastA":
            # A shared across the batch (stride-0 semantics at the torch
            # level; whether torch passes stride 0 or materializes is a
            # black-box fact — our kernel handles both identically).
            A = mk((m, k), dt, seed)
            A = A.unsqueeze(0).expand(batch, m, k)
            Bm = mk((batch, k, n), dt, seed + 1)
        elif variant == "transA":
            A = mk((batch, k, m), dt, seed).transpose(1, 2)
            Bm = mk((batch, k, n), dt, seed + 1)
        elif variant == "transB":
            A = mk((batch, m, k), dt, seed)
            Bm = mk((batch, n, k), dt, seed + 1).transpose(1, 2)
        elif variant == "transBoth":
            A = mk((batch, k, m), dt, seed).transpose(1, 2)
            Bm = mk((batch, n, k), dt, seed + 1).transpose(1, 2)
        else:
            A = mk((batch, m, k), dt, seed)
            Bm = mk((batch, k, n), dt, seed + 1)
        got = torch.bmm(A.contiguous() if variant == "bcastA" else A, Bm)
        torch.cuda.synchronize()
        # reference: per-item mm (GPU) — the batched-vs-loop equivalence
        # claim itself (SA-0166 loop_equiv convention)
        ref = torch.stack([torch.mm(A[i], Bm[i]) for i in range(batch)])
        torch.cuda.synchronize()
        rel = rel_err(got, ref)
        assert rel < TOL[dt], f"rel_err={rel:.2e} >= {TOL[dt]}"
        return (f"{name} batch={batch} {m}x{n}x{k} {dtname} {variant} "
                f"rel={rel:.2e} DIGEST {digest(got)}")
    return f


def suite_digest():
    for (name, b, m, n, k, dt, seed, variant) in BMM_SHAPES:
        check(name, op_bmm_digest(name, b, m, n, k, dt, seed, variant))
    print(f"DIGEST-SUITE done pass={PASS} fail={FAIL}", flush=True)


# ---- ctypes suite: direct public-API entry ---------------------------------
def _load_cublas(path):
    lib = ctypes.CDLL(path)
    lib.cublasCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cublasCreate_v2.restype = ctypes.c_int
    lib.cublasDestroy_v2.argtypes = [ctypes.c_void_p]
    lib.cublasDestroy_v2.restype = ctypes.c_int
    # cublasStatus_t cublasGemmStridedBatchedEx(handle, transa, transb,
    #   m, n, k, alpha, A, Atype, lda, strideA, B, Btype, ldb, strideB,
    #   beta, C, Ctype, ldc, strideC, batchCount, computeType, algo)
    #   -- PUBLIC signature, cublas_api.h:4916-4938 (read-only; the strideA
    #   slot after lda is easy to miss — SA-0167 probe v1 omitted it and
    #   every argument shifted: official rc=15, compat segfault).
    lib.cublasGemmStridedBatchedEx.argtypes = [
        ctypes.c_void_p,                          # handle
        ctypes.c_int, ctypes.c_int,               # transa, transb
        ctypes.c_int, ctypes.c_int, ctypes.c_int, # m, n, k
        ctypes.c_void_p,                          # alpha (host float*)
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong,
                                                  # A, Atype, lda, strideA
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong,
                                                  # B, Btype, ldb, strideB
        ctypes.c_void_p,                          # beta
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong,
                                                  # C, Ctype, ldc, strideC
        ctypes.c_int,                             # batchCount
        ctypes.c_int, ctypes.c_int,               # computeType, algo
    ]
    lib.cublasGemmStridedBatchedEx.restype = ctypes.c_int
    return lib


def _sbf32(v):
    return ctypes.c_float(v)


def ctypes_call(lib, handle, transa, transb, m, n, k, a_ptr, atype, lda,
                strideA, b_ptr, btype, ldb, strideB, c_ptr, ctype, ldc,
                strideC, batch):
    alpha = _sbf32(1.0)
    beta = _sbf32(0.0)
    rc = lib.cublasGemmStridedBatchedEx(
        handle, transa, transb, m, n, k,
        ctypes.cast(ctypes.byref(alpha), ctypes.c_void_p),
        a_ptr, atype, lda, strideA,
        b_ptr, btype, ldb, strideB,
        ctypes.cast(ctypes.byref(beta), ctypes.c_void_p),
        c_ptr, ctype, ldc, strideC,
        batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
    return rc


def suite_ctypes(lib_path):
    torch.cuda.init()
    lib = _load_cublas(lib_path)
    handle = ctypes.c_void_p()
    rc = lib.cublasCreate_v2(ctypes.byref(handle))
    assert rc == 0, f"cublasCreate_v2 rc={rc}"
    try:
        # torch row-major swap (SA-0163 trace fact): row-major A(B,m,k) @
        # Bm(B,k,n) -> cublas col-major m_cb=n, n_cb=m, k_cb=k with
        # A_cb=Bm (lda=n), B_cb=A (ldb=k), C_cb=C (ldc=n).
        for dtname, atype in (("fp32", CUDA_R_32F), ("bf16", CUDA_R_16BF)):
            dt = DT[dtname]
            B, m, k, n = 8, 64, 48, 32
            A = mk((B, m, k), dt, 301)
            Bm = mk((B, k, n), dt, 302)
            A0 = mk((m, k), dt, 303)
            C = torch.empty((B, m, n), dtype=dt, device="cuda")

            def normal(A=A, Bm=Bm, C=C, dt=dt, dtname=dtname, atype=atype,
                       B=B, m=m, k=k, n=n):
                rc = ctypes_call(
                    lib, handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    n, m, k,                           # m_cb, n_cb, k_cb
                    Bm.data_ptr(), atype, n, k * n,   # A_cb=Bm, lda=n
                    A.data_ptr(), atype, k, m * k,    # B_cb=A,  ldb=k
                    C.data_ptr(), atype, n, m * n,    # C,      ldc=n
                    B)
                torch.cuda.synchronize()
                assert rc == 0, f"rc={rc}"
                ref = torch.stack([torch.mm(A[i], Bm[i]) for i in range(B)])
                rel = rel_err(C, ref)
                assert rel < TOL[dt], f"rel={rel:.2e}"
                return (f"normal {dtname} batch={B} {m}x{n}x{k} "
                        f"rel={rel:.2e} DIGEST {digest(C)}")

            def stride0(A0=A0, Bm=Bm, C=C, dt=dt, dtname=dtname, atype=atype,
                        B=B, m=m, k=k, n=n):
                # stride-0 broadcast: A shared across the batch (public API
                # allows stride 0; torch may materialize — this forces it)
                rc = ctypes_call(
                    lib, handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    n, m, k,
                    Bm.data_ptr(), atype, n, k * n,
                    A0.data_ptr(), atype, k, 0,         # strideA = 0
                    C.data_ptr(), atype, n, m * n,
                    B)
                torch.cuda.synchronize()
                assert rc == 0, f"rc={rc}"
                ref = torch.stack([torch.mm(A0, Bm[i]) for i in range(B)])
                rel = rel_err(C, ref)
                assert rel < TOL[dt], f"rel={rel:.2e}"
                return (f"stride0 {dtname} batch={B} {m}x{n}x{k} "
                        f"rel={rel:.2e} DIGEST {digest(C)}")

            def batch1(A=A, Bm=Bm, C=C, dt=dt, dtname=dtname, atype=atype,
                       m=m, k=k, n=n):
                rc = ctypes_call(
                    lib, handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    n, m, k,
                    Bm[0].data_ptr(), atype, n, 0,
                    A[0].data_ptr(), atype, k, 0,
                    C.data_ptr(), atype, n, 0,
                    1)
                torch.cuda.synchronize()
                assert rc == 0, f"rc={rc}"
                ref = torch.mm(A[0], Bm[0])
                rel = rel_err(C[0], ref)
                assert rel < TOL[dt], f"rel={rel:.2e}"
                return (f"batch1 {dtname} {m}x{n}x{k} "
                        f"rel={rel:.2e} DIGEST {digest(C[:1])}")

            check(f"ctypes-normal-{dtname}", normal)
            check(f"ctypes-stride0-{dtname}", stride0)
            check(f"ctypes-batch1-{dtname}", batch1)

        # transposed operands: covered by the digest suite (torch passes
        # the T flags through the same entry); the direct entry here keeps
        # to the NN contract torch's bmm trace shows.
        print("ctypes suite done (NN contract = torch bmm trace fact)",
              flush=True)
    finally:
        lib.cublasDestroy_v2(handle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["digest", "ctypes"], required=True)
    ap.add_argument("--cublas", default=None,
                    help="libcublas path for the ctypes suite")
    args = ap.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)   # PM iron rule (SDPA)
    torch.cuda.init()
    import os
    print(f"S167-PROBE torch={torch.__version__} suite={args.suite} "
          f"dev={torch.cuda.get_device_name(0)} "
          f"BATCHED_ENV={os.environ.get('OCRT_C163_BATCHED', '(unset=default)')}",
          flush=True)
    if args.suite == "digest":
        suite_digest()
    else:
        assert args.cublas, "--cublas required for the ctypes suite"
        suite_ctypes(args.cublas)
    print(f"S167-{args.suite.upper()}-DONE pass={PASS} fail={FAIL}",
          flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
