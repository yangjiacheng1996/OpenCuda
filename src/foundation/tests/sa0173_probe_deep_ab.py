#!/usr/bin/env python3
"""SA-0173 — deep-opt variant A/B bit-identity + correctness probe.

The SA-0173 kernel variants (cublas163_pipe_kernel.cu: pipe3 = 3-stage
cp.async pipeline 64x64; pipeL = 128x64 large tile / K16 / 256 threads)
claim BIT-IDENTITY to the inherited kernel (same per-element mma sequence:
ascending 16-element K slabs; TILE_K 32 vs 16 = slab grouping only; tile
M/N = warp ownership only; cp.async zero-fill == inherited OOB->0).

This probe is run ONCE per OCRT_C163_PIPE mode (0 = inherited / 1 = pipe64
+ small / 2 = pipe64 / 3 = pipe3 / 4 = pipeL; env cached per process ->
the runner uses separate processes) and digests every output; the runner
requires identical digests across ALL FIVE modes.

Case focus (complements the SA-0170 32-case battery, which stays VERBATIM
as the regression gate — this probe adds the LARGE-m + tiling-boundary
coverage the new variants introduce):
  - large-m model shapes (the Stage-1 target class): down/gate_up/q at
    m=4096 (full tiles through the K16 path, 560 K-slabs);
  - TILE_M=128 boundary: m=129 (128+1 tail), m=193 (128+65);
  - TILE_K=16 vs 32 split boundary: k=48 (K32: 2 tiles w/ zero-fill;
    K16: 3 tiles), k=17 (odd), k=7 (< 8: single partial chunk);
  - TILE_N=64 boundary: n=65;
  - Lt route + bias at large m; addmm (C read); fp16 mirror; fp32 control
    (must be untouched); GEMV shapes (must NOT touch the pipe path);
    UNALIGNED (admission reject -> inherited fallback -> same digest).

Output lines (machine-readable; same family as SA-0170):
  ABDEEP <case> <dtype> <route> <shape> digest=<sha256[:16]> rel=<r> OK|FAIL
  ABDEEP-KERNELS <caseclass> <kernel-name> x<count>
"""
import argparse
import hashlib
import os
import sys

import torch

TOL = {torch.float32: 2e-3, torch.float16: 5e-3, torch.bfloat16: 5e-2}


def digest(t):
    b = t.detach().to("cpu").contiguous()
    if b.dtype in (torch.bfloat16, torch.float16):
        b = b.view(torch.int16)
    return hashlib.sha256(b.numpy().tobytes()).hexdigest()[:16]


def rel_err(out, ref):
    o = out.to(torch.float32).cpu()
    r = ref.to(torch.float32).cpu()
    denom = float(r.abs().max().item()) + 1e-9
    return float((o - r).abs().max().item()) / denom


CASES = []


def case(name, dtype_name, route, m, n, k, fn, ref_fn):
    CASES.append((name, dtype_name, route, m, n, k, fn, ref_fn))


def build_cases():
    torch.manual_seed(20261219)
    dt = torch.bfloat16

    def mk_mnk(m, n, k, dtype, scale=0.05):
        x = torch.randn(m, k, dtype=dtype, device="cuda") * scale
        w = torch.randn(n, k, dtype=dtype, device="cuda") * scale
        return x, w

    def ref_mm(x, w):
        return x.float().cpu() @ w.float().cpu().t()

    # ---- large-m model shapes (Stage-1 target class; T/N storage) ----
    for tag, m, n, k in (
        ("down4096",  4096, 1536,  8960),   # the collapse shape (Stage 1)
        ("gateup4096", 4096, 8960, 1536),   # compute-bound class
        ("q4096",     4096, 1536,  1536),   # mid class at prefill4 scale
    ):
        x, w = mk_mnk(m, n, k, dt)
        case(tag, "bf16", "tn", m, n, k,
             lambda x=x, w=w: torch.mm(x, w.t()),
             lambda x=x, w=w: ref_mm(x, w))
        del x, w
        torch.cuda.empty_cache()

    # ---- TILE_M=128 / TILE_N=64 / TILE_K boundaries ----
    for tag, m, n, k in (
        ("tail-m129",   129, 256, 512),    # m = 128+1 (TILE_M boundary)
        ("tail-m193n65", 193, 65, 512),    # m + n tails at once
        ("tail-k48",    256, 256, 48),     # K32:2 tiles vs K16:3 tiles
        ("tail-k17",    64, 128, 17),      # odd k
        ("tail-k7",     16, 32, 7),        # k < 8 (single partial chunk)
    ):
        x, w = mk_mnk(m, n, k, dt)
        case(tag, "bf16", "tn", m, n, k,
             lambda x=x, w=w: torch.mm(x, w.t()),
             lambda x=x, w=w: ref_mm(x, w))

    # ---- Lt route + bias at large m (the model's route) ----
    x, w = mk_mnk(2048, 8960, 1536, dt)
    b = torch.randn(8960, dtype=dt, device="cuda") * 0.05
    case("lt-2048", "bf16", "lt", 2048, 8960, 1536,
         lambda x=x, w=w, b=b: torch.nn.functional.linear(x, w, b),
         lambda x=x, w=w, b=b: ref_mm(x, w) + b.float().cpu())
    del x, w
    torch.cuda.empty_cache()

    # ---- addmm (beta=1: C read path) at large m ----
    x, w = mk_mnk(1024, 1536, 1536, dt)
    c0 = torch.randn(1024, 1536, dtype=dt, device="cuda") * 0.1
    case("addmm-1024", "bf16", "addmm", 1024, 1536, 1536,
         lambda x=x, w=w, c0=c0: torch.addmm(c0, x, w.t()),
         lambda x=x, w=w, c0=c0: ref_mm(x, w) + c0.float().cpu())

    # ---- small-dispatch boundary (pipe32 in modes 1/3/4) ----
    for tag, m, n in (("small-25", 288, 288), ("small-45", 576, 288)):
        x, w = mk_mnk(m, n, 512, dt)
        case(tag, "bf16", "tn", m, n, 512,
             lambda x=x, w=w: torch.mm(x, w.t()),
             lambda x=x, w=w: ref_mm(x, w))

    # ---- GEMV shapes (must NOT touch the pipe path) ----
    x, w = mk_mnk(1, 256, 1536, dt)
    case("gemv-m1", "bf16", "tn", 1, 256, 1536,
         lambda x=x, w=w: torch.mm(x, w.t()),
         lambda x=x, w=w: ref_mm(x, w))
    x, w = mk_mnk(256, 1, 1536, dt)
    case("gemv-n1", "bf16", "tn", 256, 1, 1536,
         lambda x=x, w=w: torch.mm(x, w.t()),
         lambda x=x, w=w: ref_mm(x, w))

    # ---- fp16 mirror at large m ----
    x, w = mk_mnk(1024, 2048, 1024, torch.float16)
    case("f16-big", "fp16", "tn", 1024, 2048, 1024,
         lambda x=x, w=w: torch.mm(x, w.t()),
         lambda x=x, w=w: ref_mm(x, w))

    # ---- fp32 control (pipe must NOT touch fp32) ----
    x, w = mk_mnk(1024, 1536, 1536, torch.float32)
    case("fp32-ctl", "fp32", "tn", 1024, 1536, 1536,
         lambda x=x, w=w: torch.mm(x, w.t()),
         lambda x=x, w=w: ref_mm(x, w))

    # ---- UNALIGNED (admission must REJECT -> inherited fallback) ----
    base = torch.randn(1 + 1024 * 1536, dtype=dt, device="cuda") * 0.05
    w_un = base[1:].view(1024, 1536)
    x = torch.randn(1024, 1536, dtype=dt, device="cuda") * 0.05
    case("unaligned-w", "bf16", "tn", 1024, 1536, 1536,
         lambda x=x, w_un=w_un: torch.mm(x, w_un.t()),
         lambda x=x, w_un=w_un: ref_mm(x, w_un))


def suite_ab():
    fails = 0
    for name, dt_name, route, m, n, k, fn, ref_fn in CASES:
        out = fn()
        torch.cuda.synchronize()
        ref = ref_fn()
        r = rel_err(out, ref)
        tol = TOL[torch.bfloat16 if dt_name == "bf16"
                  else torch.float16 if dt_name == "fp16" else torch.float32]
        ok = r < tol
        if not ok:
            fails += 1
        print(f"ABDEEP {name} {dt_name} {route} m={m} n={n} k={k} "
              f"digest={digest(out)} rel={r:.2e} "
              f"{'OK' if ok else 'FAIL'}", flush=True)
        del out, ref
        torch.cuda.empty_cache()
    if fails:
        raise SystemExit(2)


def suite_kernels():
    """Profiler kernel-name observability per mode: large-grid shape ->
    the mode's variant (pipe / pipe3 / pipeL) or inherited (mode 0);
    small-grid shape -> pipe32 in modes 1/3/4; unaligned -> inherited."""
    from torch.profiler import ProfilerActivity, profile
    torch.manual_seed(7)
    dt = torch.bfloat16

    def names_of(fn):
        with profile(activities=[ProfilerActivity.CPU,
                                 ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        out = {}
        for ev in prof.events():
            nm = ev.name if hasattr(ev, "name") else str(ev)
            if "gemm" in nm or "gemv" in nm:
                out[nm] = out.get(nm, 0) + 1
        return out

    # blocks64 = ceil(2048/64)*ceil(1024/64) = 32*16 = 512 >= 20 -> variant
    x = torch.randn(1024, 1536, dtype=dt, device="cuda") * 0.05
    w = torch.randn(2048, 1536, dtype=dt, device="cuda") * 0.05
    for nm, cnt in names_of(lambda: torch.mm(x, w.t())).items():
        print(f"ABDEEP-KERNELS big-grid {nm} x{cnt}", flush=True)

    # blocks64 = ceil(256/64)*ceil(121/64) = 4*2 = 8 < 20 -> pipe32
    xs = torch.randn(121, 1536, dtype=dt, device="cuda") * 0.05
    ws = torch.randn(256, 1536, dtype=dt, device="cuda") * 0.05
    for nm, cnt in names_of(lambda: torch.mm(xs, ws.t())).items():
        print(f"ABDEEP-KERNELS small-grid {nm} x{cnt}", flush=True)

    base = torch.randn(1 + 256 * 1536, dtype=dt, device="cuda") * 0.05
    w_un = base[1:].view(256, 1536)
    xu = torch.randn(121, 1536, dtype=dt, device="cuda") * 0.05
    for nm, cnt in names_of(lambda: torch.mm(xu, w_un.t())).items():
        print(f"ABDEEP-KERNELS unaligned-reject {nm} x{cnt}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["ab", "kernels", "all"],
                    default="ab")
    args = ap.parse_args()
    torch.cuda.init()
    torch.backends.cuda.enable_cudnn_sdp(False)
    print(f"S173-DEEPAB torch={torch.__version__} "
          f"OCRT_C163_PIPE={os.environ.get('OCRT_C163_PIPE', '(unset)')}",
          flush=True)
    build_cases()
    if args.suite in ("ab", "all"):
        suite_ab()
    if args.suite in ("kernels", "all"):
        suite_kernels()
    print("S173-DEEPAB-DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
