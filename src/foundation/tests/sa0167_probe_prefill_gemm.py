#!/usr/bin/env python3
"""SA-0167 Stage 2 — prefill GEMM efficiency root-cause probe (bounded:
root-cause + optimization plan, NOT closing the gap — SA-0168 input).

SA-0166 baseline: Qwen2.5-1.5B prefill 92.84 vs 26.84 ms = 3.46x (device
kernel efficiency: our kernels vs NVIDIA ampere tuned kernels).  This probe
isolates WHERE the gap lives, at the model's own shapes.

Qwen2.5-1.5B-Instruct geometry (config.json, read-only): hidden=1536,
intermediate=8960, layers=28, heads=12 (head_dim=128), kv_heads=2 (256),
vocab=151936 (tied lm_head), bf16.  NOTE (SA-0166 r10 audit): attention
QK^T/PV go through SDPA->flash (torch kernels, NOT cublas bmm) — the model
prefill cost is the LINEAR projections (single GEMM: Lt with bias / classic
mm).  The bmm section below measures the batched surface directly (the
OQ-39 path SA-0167 fixed) for completeness.

Sections:
  shapes : model-faithful prefill GEMMs — F.linear (bias -> cublasLt route)
           and torch.mm (classic route) per family, bf16 + fp32.
           Device time = cuda events, median of REPS; TFLOPS = 2mnk/t.
  scaling: square fp32/bf16 512/1024/2048/4096 — where the gap opens with
           size (tiling/pipeline attribution; small-m vs large-k classes).
  attn   : bmm (12,121,128)x(12,128,121) + (12,121,121)x(12,121,128) bf16
           — the batched surface (our new strided-batched kernel).
  sanity : one mm per dtype vs CPU reference (pitfall-7 data validity).

Output lines are machine-readable for the runner's side-by-side table:
  PGEMM <family> <dtype> <route> m=<m> n=<n> k=<k> dev_us=<us> tflops=<f>
Kernel names: profiler capture (compat side; official side may be empty =
OQ-46 family — reported as such).
"""
import argparse
import sys

import torch

REPS = 30
WARMUP = 5
# relative-to-|ref|max tolerances (SA-0163 stage1b calibration)
TOL = {torch.float32: 2e-3, torch.float16: 5e-3, torch.bfloat16: 5e-2}

# Qwen2.5-1.5B prefill geometry (m = prefill tokens = 121)
M_PREFILL = 121
HIDDEN = 1536
INTER = 8960
HEADS = 12
HEAD_DIM = 128
KV = 2 * 128          # kv_heads(2) x head_dim(128)
VOCAB = 151936

FAMILIES = [
    # (name, k, n)  — linear: x (m,k) @ W.T (k,n); W is (n,k) row-major
    ("q_proj",   HIDDEN, HIDDEN),   # 1536 -> 1536
    ("k_proj",   HIDDEN, KV),       # 1536 -> 256  (small-n: block starvation class)
    ("v_proj",   HIDDEN, KV),
    ("o_proj",   HIDDEN, HIDDEN),
    ("gate_up",  HIDDEN, INTER),    # 1536 -> 8960 (compute-bound class)
    ("down",     INTER,  HIDDEN),   # 8960 -> 1536 (large-k class)
    ("lm_head",  HIDDEN, VOCAB),    # 1536 -> 151936 (huge-n class)
]


def dev_time_us(fn):
    """Median device time (cuda events) of fn, one call per rep."""
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    ts = []
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    for _ in range(REPS):
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        ts.append(ev0.elapsed_time(ev1) * 1e3)  # us
    ts.sort()
    return ts[len(ts) // 2]


def pgemm(family, dtype_name, route, m, n, k, fn, flops=None):
    dt_us = dev_time_us(fn)
    fl = flops if flops is not None else 2.0 * m * n * k
    tflops = fl / (dt_us * 1e-6) / 1e12
    print(f"PGEMM {family} {dtype_name} {route} m={m} n={n} k={k} "
          f"dev_us={dt_us:.1f} tflops={tflops:.2f}", flush=True)
    return dt_us


def suite_shapes():
    torch.manual_seed(0)
    for dtype_name, dt in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        for name, k, n in FAMILIES:
            x = torch.randn(M_PREFILL, k, dtype=dt, device="cuda")
            w = (torch.randn(n, k, dtype=dt, device="cuda") * 0.02)
            b = torch.randn(n, dtype=dt, device="cuda")
            # route 1: F.linear (bias -> cublasLt route; the model's route)
            pgemm(name, dtype_name, "linear", M_PREFILL, n, k,
                  lambda x=x, w=w, b=b: torch.nn.functional.linear(x, w, b))
            # route 2: torch.mm (classic GemmEx/Sgemm route; no bias)
            pgemm(name, dtype_name, "mm", M_PREFILL, n, k,
                  lambda x=x, w=w: torch.mm(x, w.t()))
            del x, w, b
            torch.cuda.empty_cache()


def suite_scaling():
    torch.manual_seed(1)
    for dtype_name, dt in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        for n in (512, 1024, 2048, 4096):
            a = torch.randn(n, n, dtype=dt, device="cuda")
            b = torch.randn(n, n, dtype=dt, device="cuda")
            pgemm(f"sq{n}", dtype_name, "mm", n, n, n,
                  lambda a=a, b=b: torch.mm(a, b))
            del a, b
            torch.cuda.empty_cache()


def suite_attn():
    """The batched surface (OQ-39 path) at attention geometry.  NOTE: the
    model itself routes attention through SDPA->flash (SA-0166 r10 audit),
    so this measures the bmm API surface, not the model hot path.  m/n/k
    label = batch / out-rows / red-dim; flops passed explicitly."""
    torch.manual_seed(2)
    dt = torch.bfloat16
    q = torch.randn(HEADS, M_PREFILL, HEAD_DIM, dtype=dt, device="cuda")
    kt = torch.randn(HEADS, HEAD_DIM, M_PREFILL, dtype=dt, device="cuda")
    v = torch.randn(HEADS, M_PREFILL, HEAD_DIM, dtype=dt, device="cuda")
    # attn weights precomputed OUTSIDE the timed region (the timed call is
    # the bmm only — a softmax inside would measure softmax, SA-0163
    # pitfall-7 family: the probe must measure what it claims)
    attn = torch.softmax(
        torch.randn(HEADS, M_PREFILL, M_PREFILL, dtype=torch.float32,
                    device="cuda"), dim=-1).to(dt)
    fl = 2.0 * HEADS * M_PREFILL * M_PREFILL * HEAD_DIM
    pgemm("attn_qk", "bf16", "bmm", HEADS, M_PREFILL, HEAD_DIM,
          lambda: torch.bmm(q, kt), flops=fl)
    pgemm("attn_pv", "bf16", "bmm", HEADS, M_PREFILL, HEAD_DIM,
          lambda: torch.bmm(attn, v), flops=fl)
    del q, kt, v, attn
    torch.cuda.empty_cache()


def suite_sanity():
    torch.manual_seed(3)
    for dtype_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        a = torch.randn(512, 512, dtype=dt, device="cuda")
        b = torch.randn(512, 512, dtype=dt, device="cuda")
        c = torch.mm(a, b)
        torch.cuda.synchronize()
        ref = a.float().cpu() @ b.float().cpu()
        rel = float((c.float().cpu() - ref).abs().max()) / (
            float(ref.abs().max()) + 1e-9)
        ok = rel < TOL[dt]
        print(f"SANITY mm512 {dtype_name} rel={rel:.2e} "
              f"{'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            raise SystemExit(2)
        del a, b, c, ref
    torch.cuda.empty_cache()


def suite_kernel_names():
    """Profiler kernel-name capture (compat side captures fine — SA-0164/
    0165 precedent; official side may be empty = OQ-46 family)."""
    from torch.profiler import ProfilerActivity, profile
    torch.manual_seed(4)
    x = torch.randn(M_PREFILL, HIDDEN, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(INTER, HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.02
    b = torch.randn(INTER, dtype=torch.bfloat16, device="cuda")
    q = torch.randn(HEADS, M_PREFILL, HEAD_DIM, dtype=torch.bfloat16,
                    device="cuda")
    kt = torch.randn(HEADS, HEAD_DIM, M_PREFILL, dtype=torch.bfloat16,
                     device="cuda")
    with profile(activities=[ProfilerActivity.CPU,
                             ProfilerActivity.CUDA]) as prof:
        torch.nn.functional.linear(x, w, b)
        torch.mm(x, w.t())
        torch.bmm(q, kt)
        torch.cuda.synchronize()
    names = set()
    for ev in prof.events():
        nm = ev.name if hasattr(ev, "name") else str(ev)
        if nm and nm not in ("cudaLaunchKernel", "cudaDeviceSynchronize"):
            names.add(nm)
    print(f"PROF kernel/aten events ({len(names)}):", flush=True)
    for nm in sorted(names):
        print(f"   {nm}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite",
                    choices=["shapes", "scaling", "attn", "sanity",
                             "kernels", "all"],
                    default="all")
    args = ap.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)   # PM iron rule (SDPA)
    torch.cuda.init()
    print(f"S167-PREFILL torch={torch.__version__} "
          f"dev={torch.cuda.get_device_name(0)} suite={args.suite}",
          flush=True)
    if args.suite in ("sanity", "all"):
        suite_sanity()
    if args.suite in ("shapes", "all"):
        suite_shapes()
    if args.suite in ("scaling", "all"):
        suite_scaling()
    if args.suite in ("attn", "all"):
        suite_attn()
    if args.suite in ("kernels", "all"):
        suite_kernel_names()
    print("S167-PREFILL-DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
