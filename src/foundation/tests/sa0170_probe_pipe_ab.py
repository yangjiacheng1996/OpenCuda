#!/usr/bin/env python3
"""SA-0170 Stage 2/3 — pipelined GEMM kernel A/B bit-identity + correctness
probe.

The pipelined kernel (cublas163_pipe_kernel.cu, cp.async 2-stage, own
design) claims BIT-IDENTITY to the inherited single-stage kernel (same
per-element mma sequence; cp.async zero-fill == inherited OOB->0). This
probe is run ONCE per OCRT_C163_PIPE mode (0 = inherited / 2 = pipe-64
only / 1 = pipe + small dispatch; the env is cached per process -> the
runner uses separate processes) and digests every output; the runner
joins and requires identical digests across the three modes.

Cases cover:
  - model hot routes: classic T/N (x @ w.t()) + Lt (T,N) (F.linear w/ bias)
    at text-prefill families (m=121) and vision-tower classes (m=1024);
  - K/M/N tails: k%32 != 0 (100, 33), k < 8 (7), m%64 != 0 (17), n tails;
  - small-shape dispatch boundary: blocks64 around the 72 threshold;
  - GEMV shapes (m==1 / n==1 — must NOT touch the pipe path);
  - addmm (beta=1, C read);
  - fp16 mirror + fp32 control (fp32 must be untouched by the pipe change);
  - UNALIGNED A/B (pointer not 16B-aligned) -> admission must REJECT ->
    inherited kernel -> digest still identical (fallback correctness).

Also a `kernels` suite: profiler kernel-name check per case class (the
admission gate observability: aligned -> c163_gemm_pipe_*, unaligned ->
gemm_bf16_f32acc inherited).

Output lines (machine-readable):
  ABPIPE <case> <dtype> <route> <shape> digest=<sha256[:16]> rel=<r> OK|FAIL
  ABPIPE-KERNELS <caseclass> <kernel-name> x<count>
"""
import argparse
import hashlib
import sys

import torch

TOL = {torch.float32: 2e-3, torch.float16: 5e-3, torch.bfloat16: 5e-2}


def digest(t):
    b = t.detach().to("cpu").contiguous()
    if b.dtype == torch.bfloat16:
        b = b.view(torch.int16)
    elif b.dtype == torch.float16:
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
    torch.manual_seed(20261218)
    dt = torch.bfloat16

    def mk_mnk(m, n, k, dtype, scale=0.05):
        x = torch.randn(m, k, dtype=dtype, device="cuda") * scale
        w = torch.randn(n, k, dtype=dtype, device="cuda") * scale
        return x, w

    def ref_mm(x, w):
        return x.float().cpu() @ w.float().cpu().t()

    # ---- model hot routes: classic T/N (x @ w.t()) ----
    for tag, m, n, k in (
        ("kproj", 121, 256, 1536),      # small-n: 32-variant dispatch class
        ("vproj", 121, 256, 1536),
        ("qproj", 121, 1536, 1536),
        ("gateup", 121, 8960, 1536),    # compute-bound class
        ("down", 121, 1536, 8960),      # large-k class
        ("lmhead", 121, 151936, 1536),  # huge-n class (64 variant)
        ("vis-qkv", 1024, 3840, 1280),  # vision tower classes
        ("vis-o", 1024, 1280, 1280),
        ("vis-mlp", 1024, 5120, 1280),
        ("vis-down", 1024, 1280, 5120),
        ("vis-fc1", 256, 5120, 5120),   # merger
        ("big4096", 4096, 4096, 4096),  # large square (T/N storage)
    ):
        x, w = mk_mnk(m, n, k, dt)
        case(tag, "bf16", "tn", m, n, k,
             lambda x=x, w=w: torch.mm(x, w.t()),
             lambda x=x, w=w: ref_mm(x, w))

    # ---- Lt route (F.linear, bias, T/N) ----
    for tag, m, n, k in (("lt-kproj", 121, 256, 1536),
                         ("lt-mlp", 256, 5120, 1280),
                         ("lt-qkv", 1024, 3840, 1280)):
        x, w = mk_mnk(m, n, k, dt)
        b = torch.randn(n, dtype=dt, device="cuda") * 0.05
        case(tag, "bf16", "lt", m, n, k,
             lambda x=x, w=w, b=b: torch.nn.functional.linear(x, w, b),
             lambda x=x, w=w, b=b: ref_mm(x, w) + b.float().cpu())

    # ---- K/M/N tails ----
    for tag, m, n, k in (("tail-k100", 64, 128, 100),   # k % 32 != 0
                         ("tail-k33", 32, 64, 33),       # k % 32 != 0 odd
                         ("tail-k7", 16, 32, 7),         # k < 8 (1 partial chunk)
                         ("tail-m17", 17, 256, 512),     # m tail
                         ("tail-n33", 128, 33, 512),     # n tail
                         ("tail-all", 17, 33, 100)):     # all tails at once
        x, w = mk_mnk(m, n, k, dt)
        case(tag, "bf16", "tn", m, n, k,
             lambda x=x, w=w: torch.mm(x, w.t()),
             lambda x=x, w=w: ref_mm(x, w))

    # ---- small-dispatch boundary (blocks64 around 72) ----
    # m=288,n=288: blocks64 = 5*5 = 25 (<72 -> 32 variant);
    # m=576,n=288: blocks64 = 5*9 = 45 (<72); m=1024,n=576: 9*16=144 (>72)
    for tag, m, n in (("small-25", 288, 288), ("small-45", 576, 288),
                      ("big-144", 1024, 576)):
        x, w = mk_mnk(m, n, 512, dt)
        case(tag, "bf16", "tn", m, n, 512,
             lambda x=x, w=w: torch.mm(x, w.t()),
             lambda x=x, w=w: ref_mm(x, w))

    # ---- GEMV shapes (m==1 / n==1 — must NOT touch the pipe path) ----
    x, w = mk_mnk(1, 256, 1536, dt)
    case("gemv-m1", "bf16", "tn", 1, 256, 1536,
         lambda x=x, w=w: torch.mm(x, w.t()),
         lambda x=x, w=w: ref_mm(x, w))
    x, w = mk_mnk(256, 1, 1536, dt)
    case("gemv-n1", "bf16", "tn", 256, 1, 1536,
         lambda x=x, w=w: torch.mm(x, w.t()),
         lambda x=x, w=w: ref_mm(x, w))

    # ---- addmm (beta=1: C read path) ----
    x, w = mk_mnk(121, 1536, 1536, dt)
    c0 = torch.randn(121, 1536, dtype=dt, device="cuda") * 0.1
    case("addmm", "bf16", "addmm", 121, 1536, 1536,
         lambda x=x, w=w, c0=c0: torch.addmm(c0, x, w.t()),
         lambda x=x, w=w, c0=c0: ref_mm(x, w) + c0.float().cpu())

    # ---- fp16 mirror ----
    for tag, m, n, k in (("f16-kproj", 121, 256, 1536),
                         ("f16-big", 1024, 2048, 1024)):
        x, w = mk_mnk(m, n, k, torch.float16)
        case(tag, "fp16", "tn", m, n, k,
             lambda x=x, w=w: torch.mm(x, w.t()),
             lambda x=x, w=w: ref_mm(x, w))

    # ---- fp32 control (pipe must NOT touch fp32) ----
    x, w = mk_mnk(121, 1536, 1536, torch.float32)
    case("fp32-ctl", "fp32", "tn", 121, 1536, 1536,
         lambda x=x, w=w: torch.mm(x, w.t()),
         lambda x=x, w=w: ref_mm(x, w))

    # ---- UNALIGNED A/B -> admission must REJECT -> inherited fallback ----
    # w stored with a 1-element (2-byte) offset -> base % 16 != 0.
    base = torch.randn(1 + 256 * 1536, dtype=dt, device="cuda") * 0.05
    w_un = base[1:].view(256, 1536)
    x = torch.randn(121, 1536, dtype=dt, device="cuda") * 0.05
    case("unaligned-w", "bf16", "tn", 121, 256, 1536,
         lambda x=x, w_un=w_un: torch.mm(x, w_un.t()),
         lambda x=x, w_un=w_un: ref_mm(x, w_un))
    # ldb % 8 != 0: w2 = randn(n, k+1)[:, :k] -> w2.t() has ld = k+1 (1537)
    w2 = torch.randn(256, 1537, dtype=dt, device="cuda") * 0.05
    w2v = w2[:, :1536]
    case("unaligned-ldb", "bf16", "tn", 121, 256, 1536,
         lambda x=x, w2v=w2v: torch.mm(x, w2v.t()),
         lambda x=x, w2v=w2v: ref_mm(x, w2v))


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
        print(f"ABPIPE {name} {dt_name} {route} m={m} n={n} k={k} "
              f"digest={digest(out)} rel={r:.2e} "
              f"{'OK' if ok else 'FAIL'}", flush=True)
    if fails:
        raise SystemExit(2)


def suite_kernels():
    """Profiler kernel-name observability of the admission gate (run with
    OCRT_C163_PIPE unset/1): aligned model shapes -> c163_gemm_pipe_*;
    small-dispatch shape -> c163_gemm_pipe_*_32; unaligned -> inherited
    gemm_bf16_f32acc (rejection fallback)."""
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

    x = torch.randn(256, 1536, dtype=dt, device="cuda") * 0.05
    w = torch.randn(2048, 1536, dtype=dt, device="cuda") * 0.05
    # blocks64 = ceil(2048/64)*ceil(256/64) = 32*4 = 128 >= 72 -> pipe64
    for nm, cnt in names_of(lambda: torch.mm(x, w.t())).items():
        print(f"ABPIPE-KERNELS aligned-tn {nm} x{cnt}", flush=True)

    xs = torch.randn(121, 1536, dtype=dt, device="cuda") * 0.05
    ws = torch.randn(256, 1536, dtype=dt, device="cuda") * 0.05
    for nm, cnt in names_of(lambda: torch.mm(xs, ws.t())).items():
        print(f"ABPIPE-KERNELS small-dispatch {nm} x{cnt}", flush=True)

    base = torch.randn(1 + 256 * 1536, dtype=dt, device="cuda") * 0.05
    w_un = base[1:].view(256, 1536)
    xu = torch.randn(121, 1536, dtype=dt, device="cuda") * 0.05
    for nm, cnt in names_of(lambda: torch.mm(xu, w_un.t())).items():
        print(f"ABPIPE-KERNELS unaligned-reject {nm} x{cnt}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["ab", "kernels", "all"],
                    default="ab")
    args = ap.parse_args()
    torch.cuda.init()
    torch.backends.cuda.enable_cudnn_sdp(False)
    import os
    print(f"S170-PIPEAB torch={torch.__version__} "
          f"OCRT_C163_PIPE={os.environ.get('OCRT_C163_PIPE', '(unset)')}",
          flush=True)
    build_cases()
    if args.suite in ("ab", "all"):
        suite_ab()
    if args.suite in ("kernels", "all"):
        suite_kernels()
    print("S170-PIPEAB-DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
