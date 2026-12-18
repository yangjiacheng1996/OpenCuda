#!/usr/bin/env python3
"""SA-0159 (T-foundation-pytorch-mem-e2e) — PyTorch memory-path E2E.

Pure memory path (no kernels): import → device queries → allocation →
H2D → D2H → data equality → D2D copy_ → synchronize.

Run IDENTICALLY under:
  A) LD_PRELOAD=<compat .so>   (the foundation)
  B) no preload                (official cudart control)
The two logs must be byte-identical (the "foundation stands" criterion).

Determinism rules: no pointers, no timings, no free-memory VALUES (a
resident desktop/ComfyUI load varies between runs) — only stable facts,
booleans, and deterministic checksums. Stage markers localize any
failure/wall to a step.

Optional forensic stage (NOT part of the diff target):
  OCRT_E2E_KERNEL_PROBE=1 → an extra stage attempts a kernel launch
  (torch.zeros) to record the kernel wall precisely (compat: gate 801 →
  torch exception; official: succeeds). Pair with OCRT_COMPAT_GATE_TRACE=1
  for per-symbol gate forensics.
"""
import os
import sys


def stage(n, msg):
    print(f"[stage {n}] {msg}", flush=True)


N = 1 << 20  # 1 Mi elements, int64 → 8 MiB

stage(1, "import torch")
import torch  # noqa: E402
print(f"torch={torch.__version__} torch_cuda={torch.version.cuda}", flush=True)

stage(2, "device_count (first CUDA touch → lazy init)")
print(f"count={torch.cuda.device_count()}", flush=True)

stage(3, "device properties")
p = torch.cuda.get_device_properties(0)
print(f"name={p.name}", flush=True)
print(f"cap={p.major}.{p.minor} sms={p.multi_processor_count} "
      f"total={p.total_memory}", flush=True)

stage(4, "memGetInfo")
free, total = torch.cuda.mem_get_info()
# free varies with resident load → boolean only; total is stable
print(f"total={total} free_positive={free > 0}", flush=True)

stage(5, "torch.empty on cuda (pure allocation, no kernel)")
t = torch.empty(N, dtype=torch.int64, device="cuda")
print(f"shape={tuple(t.shape)} dtype={t.dtype} device={t.device} "
      f"allocated={torch.cuda.memory_allocated()}", flush=True)

stage(6, "H2D copy (CPU arange → .to('cuda'), async memcpy)")
src = torch.arange(N, dtype=torch.int64)  # CPU only — no kernel
gpu = src.to("cuda")                      # H2D memcpy path
print("h2d_done", flush=True)

stage(7, "D2H copy + data equality (.cpu(), CPU-side compare)")
back = gpu.cpu()                          # D2H memcpy path
equal = bool(torch.equal(src, back))      # CPU-side compare
checksum = int(back.sum())                # CPU-side reduction (deterministic)
print(f"d2h_done equal={equal} checksum={checksum}", flush=True)
if not equal:
    print("E2E-DIFF-FAIL data mismatch", flush=True)
    sys.exit(2)

stage(8, "D2D copy_ (same-device memcpy)")
dst = torch.empty_like(gpu)
dst.copy_(gpu)                            # DtoD memcpy (contiguous same-dtype)
back2 = dst.cpu()
equal2 = bool(torch.equal(back, back2))
print(f"d2d_done equal={equal2}", flush=True)
if not equal2:
    print("E2E-DIFF-FAIL d2d mismatch", flush=True)
    sys.exit(3)

stage(9, "synchronize")
torch.cuda.synchronize()
print("sync_done", flush=True)

stage(10, "kernel wall probe (env-gated, forensic only)")
if os.environ.get("OCRT_E2E_KERNEL_PROBE") == "1":
    # Data-verifying wall probe (iter-2 lesson: the nvcc launch-stub macro
    # DISCARDS the launch return — a gated 801 is SILENT on torch's stub
    # path, so catching exceptions alone gives false negatives; fresh cuda
    # memory reads as zeros). torch.full(7.0) + sum distinguishes:
    #   kernels-run        → x0=7.0 sum=28.0
    #   silent-skip (wall) → x0=0.0 sum=0.0 (fresh zero pages, no kernel)
    #   loud error         → exception
    try:
        x = torch.full((4,), 7.0, device="cuda")   # fill kernel
        v0 = float(x[0].item())                    # D2H memcpy, no kernel
        s = float(x.sum())                         # reduction kernel
        if v0 == 7.0 and s == 28.0:
            print(f"WALL-NOT-HIT kernels-run x0={v0} sum={s}", flush=True)
        else:
            print(f"WALL-SILENT-SKIP kernels-did-not-run x0={v0} sum={s} "
                  "(launch gate 801 discarded by nvcc stub macro — "
                  "SA-0160 must make the wall loud)", flush=True)
    except Exception as exc:  # noqa: BLE001 — record whatever torch raises
        print(f"WALL-HIT-LOUD {type(exc).__name__}: {exc}", flush=True)

print("E2E-DONE", flush=True)
