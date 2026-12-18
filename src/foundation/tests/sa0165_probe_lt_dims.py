#!/usr/bin/env python3
"""SA-0165 — black-box probe: replay torch's gemm_and_bias (Lt BIAS epilogue)
call sequence DIRECTLY against a cublasLt implementation (ctypes; no torch).

Purpose: SA-0165 GPT-2 runs surfaced torch recovery warnings —
  "gemm_and_bias error: CUBLAS_STATUS_INVALID_VALUE when calling
   cublasLtMatmul ... m 768 n 17 k 256 ..." (abType 14 = R_16BF)
— i.e. OUR compat Lt rejected a valid non-square BIAS-epilogue call and
torch recovered via the unfused path.  This probe isolates the behavior at
the library boundary (no torch in the loop):

  CASE NS  (non-square, GPT-2 c_attn pattern):  m=768 n=17 k=256,
           transa=N transb=N, bf16, EPILOGUE=BIAS  → the failing pattern
  CASE SQ  (square control):                    m=256 n=17 k=256,
           transa=N transb=N, bf16, EPILOGUE=BIAS  → m==k (passes by
           coincidence even with a wrong k-check)
  CASE TNS (non-square, nn.Linear pattern):     m=4096 n=512 k=1024,
           transa=T transb=N, fp16, EPILOGUE=BIAS → SA-0163 linear-prefill
           geometry (also non-square)

Usage:
  python sa0165_probe_lt_dims.py --lt <libcublasLt.so.13> \
      --cudart <libcudart> [--tag NAME]

Prints the status of every step; the Matmul status is the verdict.
(Official-side run = TEST-ONLY differential, per SA-0163/0164 discipline.)
"""
import argparse
import ctypes
import sys

R_32F, R_16F, R_16BF = 0, 2, 14
COMPUTE_32F = 68
OP_N, OP_T = 0, 1
EPILOGUE_BIAS = 4
DESC_TRANSA, DESC_TRANSB, DESC_EPILOGUE, DESC_BIAS_POINTER = 3, 4, 7, 8
PREF_MAX_WORKSPACE_BYTES = 1


class HeurResult(ctypes.Structure):
    _fields_ = [("algo", ctypes.c_uint64 * 8),
                ("workspaceSize", ctypes.c_size_t),
                ("state", ctypes.c_int),
                ("wavesCount", ctypes.c_float),
                ("reserved", ctypes.c_int * 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lt", required=True, help="path to libcublasLt.so.13")
    ap.add_argument("--cudart", required=True, help="path to libcudart.so.13")
    ap.add_argument("--tag", default="probe")
    args = ap.parse_args()

    cudart = ctypes.CDLL(args.cudart)
    lt = ctypes.CDLL(args.lt)

    # --- CUDA context init + device buffers (ours or official cudart) ---
    rc = cudart.cudaFree(ctypes.c_void_p(0))
    print(f"[{args.tag}] cudaFree(0) ctx-init rc={rc}", flush=True)
    if rc != 0:
        return 2

    def devbuf(nbytes):
        p = ctypes.c_void_p()
        rc = cudart.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(nbytes))
        assert rc == 0, f"cudaMalloc rc={rc}"
        rc = cudart.cudaMemset(p, 0, ctypes.c_size_t(nbytes))
        assert rc == 0, f"cudaMemset rc={rc}"
        return p

    # --- bind the public signatures (transcribed from public headers) ---
    lt.cublasLtCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lt.cublasLtCreate.restype = ctypes.c_int
    lt.cublasLtMatmulDescCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                            ctypes.c_int, ctypes.c_int]
    lt.cublasLtMatmulDescCreate.restype = ctypes.c_int
    lt.cublasLtMatmulDescSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                                  ctypes.c_void_p,
                                                  ctypes.c_size_t]
    lt.cublasLtMatmulDescSetAttribute.restype = ctypes.c_int
    lt.cublasLtMatrixLayoutCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                              ctypes.c_int, ctypes.c_uint64,
                                              ctypes.c_uint64, ctypes.c_int64]
    lt.cublasLtMatrixLayoutCreate.restype = ctypes.c_int
    lt.cublasLtMatmulPreferenceCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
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
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,                                  # alpha
        ctypes.c_void_p, ctypes.c_void_p,                 # A, Adesc
        ctypes.c_void_p, ctypes.c_void_p,                 # B, Bdesc
        ctypes.c_void_p,                                  # beta
        ctypes.c_void_p, ctypes.c_void_p,                 # C, Cdesc
        ctypes.c_void_p, ctypes.c_void_p,                 # D, Ddesc
        ctypes.POINTER(HeurResult),                       # algo (struct*)
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]  # ws, wsSize, stream
    lt.cublasLtMatmul.restype = ctypes.c_int

    cases = [
        # (name, m, n, k, transa, dtype, es)
        ("NS  (768x17x256 N/N bf16 BIAS — GPT-2 c_attn)", 768, 17, 256, OP_N, R_16BF, 2),
        ("SQ  (256x17x256 N/N bf16 BIAS — square control)", 256, 17, 256, OP_N, R_16BF, 2),
        ("TNS (4096x512x1024 T/N fp16 BIAS — linear-prefill)", 4096, 512, 1024, OP_T, R_16F, 2),
    ]

    for name, m, n, k, transa, dt, es in cases:
        # stored dims per the public COL contract:
        #   transa=N: A is m×k (ld>=m);  transa=T: A is k×m (ld>=k)
        if transa == OP_N:
            a_rows, a_cols, a_ld = m, k, m
        else:
            a_rows, a_cols, a_ld = k, m, k
        b_rows, b_cols, b_ld = k, n, k        # transb=N: B is k×n
        c_rows, c_cols, c_ld = m, n, m        # C/D m×n
        print(f"[{args.tag}] CASE {name}", flush=True)

        h = ctypes.c_void_p()
        rc = lt.cublasLtCreate(ctypes.byref(h))
        print(f"  LtCreate rc={rc}", flush=True)

        d = ctypes.c_void_p()
        rc = lt.cublasLtMatmulDescCreate(ctypes.byref(d), COMPUTE_32F, R_32F)
        print(f"  DescCreate rc={rc}", flush=True)

        def set_attr(desc, attr, value, size):
            buf = ctypes.c_int(value) if size == 4 else ctypes.c_void_p(value)
            return lt.cublasLtMatmulDescSetAttribute(desc, attr,
                                                     ctypes.byref(buf), size)
        v = ctypes.c_int(transa)
        rc = lt.cublasLtMatmulDescSetAttribute(d, DESC_TRANSA,
                                               ctypes.byref(v), 4)
        print(f"  DescSet TRANSA={transa} rc={rc}", flush=True)
        v = ctypes.c_int(OP_N)
        rc = lt.cublasLtMatmulDescSetAttribute(d, DESC_TRANSB,
                                               ctypes.byref(v), 4)
        print(f"  DescSet TRANSB=0 rc={rc}", flush=True)
        v = ctypes.c_int(EPILOGUE_BIAS)
        rc = lt.cublasLtMatmulDescSetAttribute(d, DESC_EPILOGUE,
                                               ctypes.byref(v), 4)
        print(f"  DescSet EPILOGUE=BIAS rc={rc}", flush=True)

        bias = devbuf(m * es)
        rc = lt.cublasLtMatmulDescSetAttribute(d, DESC_BIAS_POINTER,
                                               ctypes.byref(bias),
                                               ctypes.sizeof(bias))
        print(f"  DescSet BIAS_POINTER rc={rc}", flush=True)

        def mklayout(rows, cols, ld):
            lay = ctypes.c_void_p()
            rc = lt.cublasLtMatrixLayoutCreate(ctypes.byref(lay), dt,
                                               rows, cols, ld)
            return lay, rc
        la, rc = mklayout(a_rows, a_cols, a_ld)
        lb, rc2 = mklayout(b_rows, b_cols, b_ld)
        lc, rc3 = mklayout(c_rows, c_cols, c_ld)
        ld_, rc4 = mklayout(c_rows, c_cols, c_ld)
        print(f"  LayoutCreate A/B/C/D rc={rc}/{rc2}/{rc3}/{rc4}", flush=True)

        pref = ctypes.c_void_p()
        lt.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
        ws_size = ctypes.c_size_t(1 << 20)
        rc = lt.cublasLtMatmulPreferenceSetAttribute(pref,
                                                     PREF_MAX_WORKSPACE_BYTES,
                                                     ctypes.byref(ws_size),
                                                     ctypes.sizeof(ws_size))
        print(f"  PrefSet MAX_WS rc={rc}", flush=True)

        results = (HeurResult * 1)()
        nres = ctypes.c_int(1)
        rc = lt.cublasLtMatmulAlgoGetHeuristic(h, d, la, lb, lc, ld_,
                                               pref, 1, results,
                                               ctypes.byref(nres))
        print(f"  AlgoGetHeuristic rc={rc} nres={nres.value} "
              f"state={results[0].state}", flush=True)

        A = devbuf(a_rows * a_cols * es)
        B = devbuf(b_rows * b_cols * es)
        C = devbuf(c_rows * c_cols * es)
        D = devbuf(c_rows * c_cols * es)
        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)
        rc = lt.cublasLtMatmul(h, d, ctypes.byref(alpha), A, la, B, lb,
                               ctypes.byref(beta), C, lc, D, ld_,
                               results, None, 0, None)
        verdict = ("ACCEPTED" if rc == 0 else
                   f"REJECTED status={rc}" +
                   (" (=CUBLAS_STATUS_INVALID_VALUE)" if rc == 7 else ""))
        print(f"  >>> Matmul rc={rc} {verdict}", flush=True)

        for p in (A, B, C, D, bias):
            cudart.cudaFree(p)
        lt.cublasLtMatmulPreferenceDestroy(pref)
        for lay in (la, lb, lc, ld_):
            lt.cublasLtMatrixLayoutDestroy(lay)
        lt.cublasLtMatmulDescDestroy(d)
        lt.cublasLtDestroy(h)
    print("PROBE-LT-DIMS-DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
