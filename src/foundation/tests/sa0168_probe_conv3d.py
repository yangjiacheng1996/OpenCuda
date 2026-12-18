#!/usr/bin/env python3
"""SA-0168 probe-first — Conv3d patch-embed micro-probe (vision-domain
NEW shape: SA-0166 proved conv1d-depthwise native; qwen2_vl patch-embed
is nn.Conv3d(3, 1280, k=(2,14,14), s=(2,14,14), bias=False) on
(N_patches, 3, 2, 14, 14) inputs — 2D/3D conv routing UNPROBED).

Matrix: dtype {fp32, bf16} x cudnn {on, off} — for each:
  - run on CUDA, record kernel signatures via profiler (cudnn-conv vs
    native fallback vs error);
  - data check vs CPU fp32 reference (fp32: tight tol; bf16: coarse);
  - timing (informational — naive native conv3d could be slow).

Also probes the exact patch-embed geometry from the MinerU config
(embed_dim=1280, patch=14, temporal=2, in_ch=3) at 224x224 image scale:
  input (256, 3, 2, 14, 14) -> output (256, 1280).

NO cudnn implementation added (red line); this only OBSERVES torch's
dispatch behavior (black-box, official stack unless --full given).
"""
import argparse
import sys

import torch


def log(*a):
    print(*a, flush=True)


def run_case(conv, x, dt, cudnn_on, tag):
    torch.backends.cudnn.enabled = cudnn_on
    x = x.to(dt).cuda()
    w = conv.weight.to(dt)
    with torch.no_grad():
        try:
            if cudnn_on:
                y = torch.nn.functional.conv3d(x, w, bias=None,
                                               stride=conv.stride)
            else:
                y = torch.nn.functional.conv3d(x, w, bias=None,
                                               stride=conv.stride)
            torch.cuda.synchronize()
        except RuntimeError as e:
            log(f"[{tag}] EXC {type(e).__name__}: {str(e)[:300]}")
            return None
    # kernel audit (profiler)
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU,
                             ProfilerActivity.CUDA]) as prof:
        with torch.no_grad():
            y2 = torch.nn.functional.conv3d(x, w, bias=None, stride=conv.stride)
        torch.cuda.synchronize()
    kernels = set()
    for ev in prof.events():
        nm = ev.name if hasattr(ev, "name") else str(ev)
        low = nm.lower()
        if any(s in low for s in ("cudnn", "conv", "gemm", "im2col",
                                  "col2im", "xmma", "sm90", "sm80")):
            kernels.add(nm[:120])
    log(f"[{tag}] OK shape={tuple(y.shape)} kernels={sorted(kernels)[:8]}")
    cudnnish = [k for k in kernels if "cudnn" in k.lower() or "xmma" in k.lower()]
    log(f"[{tag}] cudnn-kernel-signatures: {cudnnish or 'NONE'}")
    # data vs CPU fp32 reference
    with torch.no_grad():
        ref = torch.nn.functional.conv3d(x.cpu().float(),
                                         conv.weight.cpu().float(),
                                         bias=None, stride=conv.stride)
    err = (y.float().cpu() - ref).abs().max().item()
    rel = err / ref.abs().max().item()
    log(f"[{tag}] data vs CPU-fp32: max_abs_err={err:.3e} rel={rel:.3e}")
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true",
                    help="run under FULL compat (caller sets LD_PRELOAD); "
                         "default = observation on current stack")
    args = ap.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.cuda.init()
    log(f"S168-CONV3D stack={'full' if args.full else 'plain'} "
        f"torch={torch.__version__} "
        f"cudnn.enabled(default)={torch.backends.cudnn.enabled}")

    # exact patch-embed geometry (MinerU config: embed_dim 1280, patch 14,
    # temporal 2, in_ch 3) at 224x224 -> 16x16=256 patches
    conv = torch.nn.Conv3d(3, 1280, kernel_size=(2, 14, 14),
                           stride=(2, 14, 14), bias=False)
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(256, 3, 2, 14, 14, generator=gen)
    conv = conv.cuda().eval()

    for dt_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        for cudnn_on in (True, False):
            run_case(conv, x, dt, cudnn_on, f"patchembed-{dt_name}-cudnn{'on' if cudnn_on else 'off'}")

    # smaller generic conv3d (sanity: is it geometry-specific?)
    conv2 = torch.nn.Conv3d(3, 8, kernel_size=3, stride=1, bias=False).cuda().eval()
    x2 = torch.randn(4, 3, 4, 16, 16, generator=gen)
    for cudnn_on in (True, False):
        run_case(conv2, x2, torch.float32, cudnn_on,
                 f"generic3d-fp32-cudnn{'on' if cudnn_on else 'off'}")

    log("VERDICT: SA0168-CONV3D-PROBE DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
