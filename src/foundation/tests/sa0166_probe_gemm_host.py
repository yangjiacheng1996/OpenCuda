#!/usr/bin/env python3
"""SA-0166 Stage 3 / P1 — GEMM host-call overhead at REAL LLM shapes.

Re-measures the SA-0163 finding ("host overhead ~0") at Qwen2.5-1.5B /
Qwen3.5-2B scales, with NO torch in the loop (ctypes direct to the library
boundary — sa0165_probe_lt_dims.py pattern):

  classic : cublasCreate_v2 + cublasSetStream_v2 + cublasGemmEx  (bf16/fp32)
  Lt      : desc/layouts/heuristic ONCE, then cublasLtMatmul timed repeated

Metric = HOST-side async call latency (perf_counter around the call; the
call returns after enqueue) — median + p90 over N calls.  This is the
per-call overhead our compat dispatch + ocrt launch adds vs official.

Shapes (column-major cublas contract, m x n x k):
  qkv/o-proj-ish   (1536, 1536, 1536)     Qwen2.5 hidden 1536
  gate/up-proj     (8960, 1536, 1536)     Qwen2.5 intermediate 8960
  prefill-mlp      (6144, 2048, 2048)     Qwen3.5 hidden 2048 inter 6144
  decode-gemv      (8960, 1, 1536)        1-token decode linear
  lm-head-decode   (151936, 1, 1536)      logits for 1 token
  lm-head-prefill  (151936, 16, 1536)     logits for 16 tokens

Usage:
  python sa0166_probe_gemm_host.py --lt <libcublasLt.so.13> \
      --cublas <libcublas.so.13> --cudart <libcudart.so.13> --tag NAME
Run twice: ours (compat build) vs official (wheel; TEST-ONLY).
"""
import argparse
import ctypes
import statistics
import sys
import time

R_32F, R_16F, R_16BF = 0, 2, 14
COMPUTE_32F = 68
OP_N = 0

DTYPES = {
    "bf16": (R_16BF, 2),
    "fp32": (R_32F, 4),
}

SHAPES = [
    ("attn-proj   ", 1536, 1536, 1536),
    ("mlp-gateup  ", 8960, 1536, 1536),
    ("qwen35-mlp  ", 6144, 2048, 2048),
    ("decode-gemv ", 8960, 1, 1536),
    ("lmhead-dec  ", 151936, 1, 1536),
    ("lmhead-pre16", 151936, 16, 1536),
]


class HeurResult(ctypes.Structure):
    _fields_ = [("algo", ctypes.c_uint64 * 8),
                ("workspaceSize", ctypes.c_size_t),
                ("state", ctypes.c_int),
                ("wavesCount", ctypes.c_float),
                ("reserved", ctypes.c_int * 4)]


def bind(lt, cudart):
    lt.cublasLtCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lt.cublasLtCreate.restype = ctypes.c_int
    lt.cublasLtMatmulDescCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                            ctypes.c_int, ctypes.c_int]
    lt.cublasLtMatmulDescCreate.restype = ctypes.c_int
    lt.cublasLtMatmulDescSetAttribute.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    lt.cublasLtMatmulDescSetAttribute.restype = ctypes.c_int
    lt.cublasLtMatrixLayoutCreate.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_int64]
    lt.cublasLtMatrixLayoutCreate.restype = ctypes.c_int
    lt.cublasLtMatmulPreferenceCreate.argtypes = [
        ctypes.POINTER(ctypes.c_void_p)]
    lt.cublasLtMatmulPreferenceCreate.restype = ctypes.c_int
    lt.cublasLtMatmulPreferenceSetAttribute.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    lt.cublasLtMatmulPreferenceSetAttribute.restype = ctypes.c_int
    lt.cublasLtMatmulAlgoGetHeuristic.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(HeurResult), ctypes.POINTER(ctypes.c_int)]
    lt.cublasLtMatmulAlgoGetHeuristic.restype = ctypes.c_int
    lt.cublasLtMatmul.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(HeurResult), ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p]
    lt.cublasLtMatmul.restype = ctypes.c_int


def bind_classic(cb):
    cb.cublasCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    cb.cublasCreate_v2.restype = ctypes.c_int
    cb.cublasSetStream_v2.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cb.cublasSetStream_v2.restype = ctypes.c_int
    cb.cublasGemmEx.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int]
    cb.cublasGemmEx.restype = ctypes.c_int


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lt", required=True)
    ap.add_argument("--cublas", required=True)
    ap.add_argument("--cudart", required=True)
    ap.add_argument("--tag", default="probe")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()

    cudart = ctypes.CDLL(args.cudart)
    lt = ctypes.CDLL(args.lt)
    cb = ctypes.CDLL(args.cublas)
    bind(lt, cudart)
    bind_classic(cb)

    rc = cudart.cudaFree(ctypes.c_void_p(0))
    print(f"[{args.tag}] ctx-init rc={rc}", flush=True)
    if rc != 0:
        return 2

    def devbuf(nbytes):
        p = ctypes.c_void_p()
        assert cudart.cudaMalloc(ctypes.byref(p),
                                 ctypes.c_size_t(nbytes)) == 0
        assert cudart.cudaMemset(p, 0, ctypes.c_size_t(nbytes)) == 0
        return p

    h = ctypes.c_void_p()
    assert cb.cublasCreate_v2(ctypes.byref(h)) == 0
    assert cb.cublasSetStream_v2(h, None) == 0
    lt_h = ctypes.c_void_p()
    assert lt.cublasLtCreate(ctypes.byref(lt_h)) == 0

    alpha = ctypes.c_float(1.0)
    beta = ctypes.c_float(0.0)

    for dtname in ("bf16", "fp32"):
        dt, es = DTYPES[dtname]
        for name, m, n, k in SHAPES:
            A = devbuf(m * k * es)
            B = devbuf(k * n * es)
            C = devbuf(m * n * es)
            # ---- classic GemmEx timing (host async latency; batches of 10
            # with a device sync BETWEEN batches so the launch queue never
            # back-pressures the measurement) ----
            times = []
            rc0 = None
            for batch in range(10):
                for _ in range(args.n // 10):
                    t0 = time.perf_counter()
                    rc0 = cb.cublasGemmEx(h, OP_N, OP_N, m, n, k,
                                          ctypes.byref(alpha), A, dt, m,
                                          B, dt, k, ctypes.byref(beta),
                                          C, dt, m, COMPUTE_32F, -1)
                    times.append((time.perf_counter() - t0) * 1e6)
                cudart.cudaDeviceSynchronize()
            times.sort()
            med = statistics.median(times)
            p90 = times[int(0.9 * len(times))]
            print(f"[{args.tag}] CLASSIC GemmEx {name} {dtname} "
                  f"m={m} n={n} k={k}: rc={rc0} "
                  f"host_med={med:.2f}us p90={p90:.2f}us", flush=True)
            # ---- Lt Matmul timing (desc set up once) ----
            d = ctypes.c_void_p()
            assert lt.cublasLtMatmulDescCreate(ctypes.byref(d), COMPUTE_32F,
                                               R_32F) == 0
            v = ctypes.c_int(OP_N)
            lt.cublasLtMatmulDescSetAttribute(d, 3, ctypes.byref(v), 4)
            lt.cublasLtMatmulDescSetAttribute(d, 4, ctypes.byref(v), 4)

            def mklayout(rows, cols, ld):
                lay = ctypes.c_void_p()
                rc = lt.cublasLtMatrixLayoutCreate(ctypes.byref(lay), dt,
                                                   rows, cols, ld)
                assert rc == 0
                return lay
            la = mklayout(m, k, m)
            lb = mklayout(k, n, k)
            lc = mklayout(m, n, m)
            pref = ctypes.c_void_p()
            lt.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
            ws = ctypes.c_size_t(1 << 20)
            lt.cublasLtMatmulPreferenceSetAttribute(pref, 1,
                                                    ctypes.byref(ws),
                                                    ctypes.sizeof(ws))
            res = (HeurResult * 1)()
            nres = ctypes.c_int(1)
            rc_h = lt.cublasLtMatmulAlgoGetHeuristic(lt_h, d, la, lb, lc, lc,
                                                     pref, 1, res,
                                                     ctypes.byref(nres))
            times = []
            rc1 = None
            for batch in range(10):
                for _ in range(args.n // 10):
                    t0 = time.perf_counter()
                    rc1 = lt.cublasLtMatmul(lt_h, d, ctypes.byref(alpha), A, la,
                                            B, lb, ctypes.byref(beta), C, lc,
                                            C, lc, res, None, 0, None)
                    times.append((time.perf_counter() - t0) * 1e6)
                cudart.cudaDeviceSynchronize()
            times.sort()
            med = statistics.median(times)
            p90 = times[int(0.9 * len(times))]
            print(f"[{args.tag}] LTENCH   LtMatmul  {name} {dtname} "
                  f"m={m} n={n} k={k}: heur_rc={rc_h} state={res[0].state} "
                  f"matmul_rc={rc1} host_med={med:.2f}us p90={p90:.2f}us",
                  flush=True)
            for p in (A, B, C):
                cudart.cudaFree(p)
            for lay in (la, lb, lc):
                lt.cublasLtMatrixLayoutDestroy(lay)
            lt.cublasLtMatmulPreferenceDestroy(pref)
            lt.cublasLtMatmulDescDestroy(d)
    print(f"[{args.tag}] GEMM-HOST-TIMING-DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
