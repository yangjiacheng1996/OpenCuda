#!/usr/bin/env python3
"""SA-0174 — cusolver coexistence gap: dlopen + solve_triangular discovery.

Runs under whatever LD_PRELOAD config is active.  Three independent signals,
in escalating order (each isolates a different failure layer):

  DLOPEN : ctypes.CDLL("libcusolver.so.12", RTLD_NOW) — does the official
           cusolver RESOLVE against our compat cublas surface now?  This is
           the layer that was BLOCKED (undefined cublasSgemv_v2_64 @ RTLD_NOW).
           With the SA-0174 gap fill (102 symbols) it should now load.  A
           residual undefined-symbol error names the NEXT missing symbol
           (if any) — the discovery instrument for the stub tier.

  SOLVE  : torch.linalg.solve_triangular (batched unitriangular-lower fp32,
           the EXACT shape family torch_chunk_gated_delta_rule uses —
           SA-0166 micro-probe shape) vs CPU.  cusolver's triangular solve may
           call BACK into cublas (gemm/scal/swap/copy building blocks) or be
           self-contained.  With OCRT_C163_STUB_TRACE=1, each Tier-B stub the
           cusolver path actually calls prints one stderr line naming it —
           the Edison discovery loop (stub -> expose -> promote to real).

  MAPS   : /proc/self/maps provenance (official cublas zero-loaded? our
           cublas + cusolver mapped? driver mapped?) — SA-0165 R4 pattern.

NO downloads; venv read-only; model dir untouched (pure synthetic tensors).
"""
import argparse
import ctypes
import os
import sys
import time

import torch

STACK = os.environ.get("SA0174_STACK", "official")


def log(*a):
    print(*a, flush=True)


def probe_dlopen():
    """Layer 1: does libcusolver.so.12 resolve (RTLD_NOW) against our surface?"""
    # Locate the official cusolver the same way torch does (venv nvidia lib).
    import glob
    cands = glob.glob(os.path.join(
        os.path.dirname(torch.__file__), "..", "nvidia", "cu13", "lib",
        "libcusolver.so.12"))
    cands += [
        "/home/lucy/opencuda-venv-manual/lib/python3.12/site-packages/"
        "nvidia/cu13/lib/libcusolver.so.12",
    ]
    path = next((c for c in cands if os.path.exists(c)), None)
    if path is None:
        log("DLOPEN SKIP: libcusolver.so.12 not found")
        return "skip"
    log(f"DLOPEN target: {path}")
    # RTLD_NOW = 2 (glibc/Linux) — reproduces the CPython/torch dlopen mode
    # (SA-0166: sys.getdlopenflags() == 2; every ref must resolve at load).
    RTLD_NOW = 2
    try:
        ctypes.CDLL(path, mode=RTLD_NOW)
        log("DLOPEN OK: libcusolver.so.12 resolved (RTLD_NOW) against active "
            "cublas surface")
        return "ok"
    except Exception as e:  # noqa: BLE001 — record any resolve failure loudly
        log(f"DLOPEN FAIL: {type(e).__name__}: {str(e)[:400]}")
        return "fail"


def probe_solve():
    """Layer 2: the operator torch's chunked prefill needs."""
    torch.manual_seed(0)
    B, H, C, N, D = 2, 8, 16, 64, 256   # model-representative batched shape
    A = torch.zeros(B, H, C, N, N, dtype=torch.float32)
    mask = torch.tril(torch.ones(N, N, dtype=torch.bool), diagonal=-1)
    A[..., mask] = (-torch.randn(B, H, C, N, N)[..., mask].abs() * 0.01)
    A = A + torch.eye(N, dtype=torch.float32)
    V = torch.randn(B, H, C, N, D, dtype=torch.float32)
    res = {}
    for tag, dev in (("cpu", "cpu"), ("cuda", "cuda")):
        try:
            t0 = time.perf_counter()
            out = torch.linalg.solve_triangular(
                A.to(dev), V.to(dev), upper=False, unitriangular=True)
            if dev == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            res[tag] = out
            log(f"SOLVE[{tag}] OK shape={tuple(out.shape)} wall={dt*1e3:.2f}ms "
                f"finite={bool(torch.isfinite(out).all())}")
        except Exception as e:  # noqa: BLE001 — record, don't crash
            log(f"SOLVE[{tag}] EXC {type(e).__name__}: "
                f"{str(e).replace(chr(10), ' ')[:400]}")
            res[tag] = None
    if res.get("cpu") is not None and res.get("cuda") is not None:
        err = (res["cuda"].cpu() - res["cpu"]).abs().max().item()
        rel = err / max(res["cpu"].abs().max().item(), 1e-12)
        log(f"SOLVE cuda-vs-cpu max_abs_err={err:.3e} rel={rel:.3e}")
        verdict = "PASS" if rel < 1e-3 else "CHECK"
    else:
        verdict = "FAIL-OR-RECORDED-GAP"
    log(f"SOLVE-VERDICT {verdict}")
    return verdict


def probe_maps():
    """Layer 3: provenance (SA-0165 R4 pattern)."""
    keys = ("libcublas", "libcudart", "libcuda.so", "libocrt_compat",
            "libcusolver", "libcusparse")
    seen = set()
    with open("/proc/self/maps") as fh:
        for line in fh:
            p = line.rsplit(" ", 1)[-1].strip()
            if p.startswith("/"):
                for k in keys:
                    if k in p:
                        seen.add(p)
    allp = sorted(seen)
    for p in allp:
        log(f"  MAP {p}")
    off_cublas = any("nvidia/cu13" in p and "libcublas.so" in p for p in allp)
    own_cublas = any(("libcublas.so" in p or "libcublasLt.so" in p)
                     and "nvidia/cu13" not in p for p in allp)
    cusolver = any("libcusolver" in p for p in allp)
    driver = any("/usr/lib/wsl/lib/libcuda.so" in p for p in allp)
    log(f"MAPS official-cublas={off_cublas} own-cublas={own_cublas} "
        f"cusolver={cusolver} driver={driver}")
    if STACK == "full":
        assert not off_cublas, "official cublas loaded under FULL compat"
        assert own_cublas and driver, "own stack/driver not mapped"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dlopen", "solve", "maps", "all"],
                    default="all")
    args = ap.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)   # PM iron rule (SDPA)
    torch.cuda.init()
    log(f"S174-SOLVE-GAP torch={torch.__version__} stack={STACK} "
        f"stub_trace={os.environ.get('OCRT_C163_STUB_TRACE', '0')}")
    rc = 0
    if args.stage in ("dlopen", "all"):
        if probe_dlopen() == "fail":
            rc = 1
    if args.stage in ("solve", "all"):
        v = probe_solve()
        if v not in ("PASS",):
            rc = 1
    if args.stage in ("maps", "all"):
        probe_maps()
    log(f"S174-SOLVE-GAP-DONE rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
