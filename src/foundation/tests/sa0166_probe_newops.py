#!/usr/bin/env python3
"""SA-0166 — micro-probe: NEW op families of the Qwen3.5 linear-attention
path + OQ-39 batched-launch measurement.  Runs under whatever LD_PRELOAD
config is active (official control = TEST-ONLY / FULL compat = target).

Suites (one per process; runner picks):
  solve : torch.linalg.solve_triangular (fp32, batched, unitriangular-lower —
          the exact shape family torch_chunk_gated_delta_rule uses) vs CPU.
          RISK: if torch routes this through cublas trsm, our compat STUB
          tier returns NOT_SUPPORTED(15) -> torch raises = recorded gap.
  conv  : F.conv1d DEPTHWISE (groups=C, the causal_conv1d_fn fallback shape)
          bf16+fp32 vs CPU + profiler kernel-name capture.
          Env SA0166_CUDNN=on|off flips torch.backends.cudnn.enabled
          (cudnn-conv = L3 boundary question; off = native fallback).
  bmm   : OQ-39 — torch.bmm batched GEMM: HOST launch latency (async, no
          sync) + DEVICE time (cuda events) + profiler kernel-event count.
          Our compat = host-side per-item loop (gemm_batched_loop, source-
          recorded); official = ONE batched launch.  Numbers = first-hand.

No downloads; venv read-only; model dir untouched (pure synthetic tensors).
"""
import argparse
import os
import sys
import time

import torch

CUDNN_ENV = os.environ.get("SA0166_CUDNN", "on")


def hdr(tag):
    print(f"== {tag} (cudnn_env={CUDNN_ENV}) ==", flush=True)


def suite_solve():
    torch.manual_seed(0)
    dev = "cuda"
    B, H, C, N, D = 2, 8, 16, 64, 256   # model-representative batched shape
    # unitriangular LOWER system (I - strictly-lower), fp32 (chunk path casts
    # everything to fp32 before solve_triangular)
    N2 = N
    A = torch.zeros(B, H, C, N2, N2, dtype=torch.float32)
    mask = torch.tril(torch.ones(N2, N2, dtype=torch.bool), diagonal=-1)
    # strictly-lower entries: small-magnitude (well-conditioned UT system,
    # matching the model's decay-scaled ut_system)
    A[..., mask] = (-torch.randn(B, H, C, N2, N2)[..., mask].abs() * 0.01)
    A = A + torch.eye(N2, dtype=torch.float32)
    V = torch.randn(B, H, C, N, D, dtype=torch.float32)
    res = {}
    for tag, d in (("cpu", "cpu"), ("cuda", dev)):
        try:
            t0 = time.perf_counter()
            out = torch.linalg.solve_triangular(
                A.to(d), V.to(d), upper=False, unitriangular=True)
            torch.cuda.synchronize() if d == "cuda" else None
            dt = time.perf_counter() - t0
            res[tag] = out
            print(f"solve[{tag}] OK shape={tuple(out.shape)} wall={dt*1e3:.2f}ms "
                  f"finite={bool(torch.isfinite(out).all())}", flush=True)
        except Exception as e:  # noqa: BLE001 — record, don't crash the probe
            msg = str(e).replace("\n", " ")[:400]
            print(f"solve[{tag}] EXC {type(e).__name__}: {msg}", flush=True)
            res[tag] = None
    if res.get("cpu") is not None and res.get("cuda") is not None:
        err = (res["cuda"].cpu() - res["cpu"]).abs().max().item()
        rel = err / max(res["cpu"].abs().max().item(), 1e-12)
        print(f"solve cuda-vs-cpu max_abs_err={err:.3e} rel={rel:.3e}",
              flush=True)
        verdict = "PASS" if rel < 1e-3 else "CHECK"
    else:
        verdict = "FAIL-OR-RECORDED-GAP"
    print(f"SOLVE-VERDICT {verdict}", flush=True)


def _profile_kernel_names(fn, tag):
    """Capture kernel names for fn() under torch.profiler (compat side
    captures fine — SA-0164/0165 precedent; official side may be empty =
    OQ-46, reported as such)."""
    from torch.profiler import ProfilerActivity, profile
    try:
        with profile(activities=[ProfilerActivity.CPU,
                                 ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        names = set()
        for ev in prof.events():
            n = getattr(ev, "device_time", None)
            nm = ev.name if hasattr(ev, "name") else str(ev)
            if nm and nm not in ("cudaLaunchKernel", "cudaDeviceSynchronize"):
                names.add(nm)
        print(f"prof[{tag}] kernel/aten events ({len(names)}):", flush=True)
        for nm in sorted(names)[:40]:
            print(f"   {nm}", flush=True)
        return names
    except Exception as e:  # noqa: BLE001
        print(f"prof[{tag}] EXC {type(e).__name__}: {str(e)[:200]}", flush=True)
        return set()


def suite_conv():
    torch.backends.cudnn.enabled = (CUDNN_ENV == "on")
    print(f"conv: cudnn.enabled={torch.backends.cudnn.enabled}", flush=True)
    torch.manual_seed(0)
    Cc, L, K = 6144, 32, 4               # model channels / seq / kernel size
    for dt in (torch.float32, torch.bfloat16):
        x = torch.randn(1, Cc, L, dtype=dt)
        w = (torch.randn(Cc, 1, K, dtype=dt) * 0.5)
        for dev in ("cpu", "cuda"):
            try:
                xx, ww = x.to(dev), w.to(dev)
                out = torch.nn.functional.conv1d(
                    xx, ww, bias=None, padding=K - 1, groups=Cc)[:, :, :L]
                torch.cuda.synchronize() if dev == "cuda" else None
                print(f"conv[{dt}/{dev}] OK shape={tuple(out.shape)} "
                      f"finite={bool(torch.isfinite(out).all())}", flush=True)
                if dev == "cuda":
                    if dt == torch.float32:
                        cpu_ref = torch.nn.functional.conv1d(
                            x, w, bias=None, padding=K - 1, groups=Cc)[:, :, :L]
                        err = (out.cpu() - cpu_ref).abs().max().item()
                        print(f"conv[fp32 cuda-vs-cpu] max_abs_err={err:.3e}",
                              flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"conv[{dt}/{dev}] EXC {type(e).__name__}: "
                      f"{str(e)[:300]}", flush=True)
        if torch.cuda.is_available():
            xx, ww = x.cuda(), w.cuda()
            names = _profile_kernel_names(
                lambda: torch.nn.functional.conv1d(
                    xx, ww, bias=None, padding=K - 1, groups=Cc),
                f"conv-{str(dt).replace('torch.', '')}")
            cudnnish = [n for n in names if "cudnn" in n.lower()
                        or "xmma" in n.lower() or "conv_sgemm" in n.lower()]
            print(f"conv[{dt}] cudnn-kernel-signatures: {cudnnish or 'NONE'}",
                  flush=True)


def suite_bmm():
    torch.manual_seed(0)
    shapes = [
        ("bmm64-512", 64, 512, 512, 512),
        ("bmm32-1536", 32, 1536, 1536, 1536),
    ]
    for dt in (torch.float32, torch.bfloat16):
        for name, B, m, n, k in shapes:
            A = torch.randn(B, m, k, dtype=dt, device="cuda")
            Bm = torch.randn(B, k, n, dtype=dt, device="cuda")
            # warmup
            for _ in range(5):
                torch.bmm(A, Bm)
            torch.cuda.synchronize()
            # host launch latency (async; no sync inside loop)
            hosts = []
            for _ in range(20):
                t0 = time.perf_counter()
                torch.bmm(A, Bm)
                hosts.append((time.perf_counter() - t0) * 1e6)
            torch.cuda.synchronize()
            hosts.sort()
            host_med = hosts[len(hosts) // 2]
            # device time (cuda events around 20 calls)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(20):
                torch.bmm(A, Bm)
            ev1.record()
            torch.cuda.synchronize()
            dev_med = ev0.elapsed_time(ev1) * 1e3 / 20.0  # us/call
            # correctness vs a single-item loop (our batched-loop equivalence)
            ref = torch.stack([torch.mm(A[i], Bm[i]) for i in range(B)])
            got = torch.bmm(A, Bm)
            err = (got.float() - ref.float()).abs().max().item()
            rel = err / max(ref.float().abs().max().item(), 1e-12)
            print(f"BMM {name} {str(dt).replace('torch.', '')}: "
                  f"host_launch_med={host_med:.1f}us "
                  f"device_med={dev_med:.1f}us loop_equiv_rel={rel:.3e}",
                  flush=True)
            del A, Bm, ref, got
            torch.cuda.empty_cache()
    # profiler kernel-event count for ONE bmm call (compat side; official
    # may be empty = OQ-46)
    A = torch.randn(64, 512, 512, device="cuda")
    Bm = torch.randn(64, 512, 512, device="cuda")
    torch.bmm(A, Bm)
    torch.cuda.synchronize()
    _profile_kernel_names(lambda: torch.bmm(A, Bm), "bmm-fp32-count")
    print("BMM-SUITE DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["solve", "conv", "bmm"], required=True)
    args = ap.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)   # PM iron rule (SDPA)
    torch.cuda.init()
    print(f"S166-NEWOPS torch={torch.__version__} suite={args.suite} "
          f"cuda={torch.cuda.is_available()} "
          f"dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}",
          flush=True)
    {"solve": suite_solve, "conv": suite_conv, "bmm": suite_bmm}[args.suite]()
    print(f"S166-{args.suite.upper()}-DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
