#!/usr/bin/env python3
"""SA-0169 Stage 1/2 — conv3d patch-embed microbenchmark (the vision-tower
hot spot located by sa0169_debug_q35_phases.py: patch-embed = 1853ms of a
1878ms qwen3_5 tower forward).

Variables isolated (one process, official stack default; runner may add
LD_PRELOAD for FULL):
  geometry : qwen3_5 (256,3,2,16,16) k=s=(2,16,16) [the slow one] vs
             qwen2_vl (256,3,2,14,14) k=s=(2,14,14) [SA-0168 model]
  bias     : True vs False (qwen3_5 conv HAS bias, qwen2_vl does not)
  dtype    : bf16 vs fp32
  cudnn    : on (xmma executor) vs off (aten native fallback — the
             zero-cudnn target config)
  metric   : HOST enqueue (perf_counter, sync-before) + DEVICE (cuda
             events) + wall — SA-0167 pitfall-2 discipline (inputs
             pre-built outside closures).

Purpose: attribute the ~3.6ms/iteration cost (bias? dtype? geometry?
native fallback?) — OQ-57 conv axis + Stage 2 optimization input.
NO cudnn implementation. Black-box.
"""
import sys
import time

import torch
import torch.nn.functional as F


def log(*a):
    print(*a, flush=True)


def med(ts):
    ts = sorted(ts)
    return ts[len(ts) // 2]


def bench(conv, x, tag, reps_host=5, reps_dev=3):
    # NOTE: caller controls torch.backends.cudnn.enabled per case — do NOT
    # touch it here (first version of this probe reset it to True inside and
    # silently turned every "off" case into "on"; smoke-caught, Edison log).
    with torch.no_grad():
        # warmup
        y = F.conv3d(x, conv.weight, bias=conv.bias, stride=conv.stride)
        torch.cuda.synchronize()
        # host enqueue
        hs = []
        for _ in range(reps_host):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            F.conv3d(x, conv.weight, bias=conv.bias, stride=conv.stride)
            hs.append((time.perf_counter() - t0) * 1e6)
            torch.cuda.synchronize()
        # device
        ds = []
        for _ in range(reps_dev):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            s.record()
            F.conv3d(x, conv.weight, bias=conv.bias, stride=conv.stride)
            e.record()
            torch.cuda.synchronize()
            ds.append(s.elapsed_time(e))
        # wall
        ws = []
        for _ in range(reps_dev):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            F.conv3d(x, conv.weight, bias=conv.bias, stride=conv.stride)
            torch.cuda.synchronize()
            ws.append((time.perf_counter() - t0) * 1e3)
    log(f"CONV {tag}: host_med={med(hs):.1f}us dev_med={med(ds):.3f}ms "
        f"wall_med={med(ws):.3f}ms out={tuple(y.shape)}")
    return y


def main():
    stack = sys.argv[1] if len(sys.argv) > 1 else "official"
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.cuda.init()
    log(f"S169-CONV-MICRO stack={stack} torch={torch.__version__} "
        f"cudnn.default={torch.backends.cudnn.enabled}")
    g = torch.Generator().manual_seed(5169)

    cases = []
    for geom, (kt, kh, kw) in (("q35-16", (2, 16, 16)),
                               ("q2vl-14", (2, 14, 14))):
        out_ch = 1024 if geom == "q35-16" else 1280
        for bias in (False, True):
            # NOTE: conv created PER dtype case — nn.Module.to() mutates
            # IN PLACE, so sharing one module across dtype cases would
            # alias the weights (second .to() overwrites the first;
            # smoke-caught: "expected BFloat16 but found Float").
            x = torch.randn(256, 3, kt, kh, kw, generator=g,
                            dtype=torch.float32)
            for dt_name, dt in (("bf16", torch.bfloat16),
                                ("fp32", torch.float32)):
                conv = torch.nn.Conv3d(3, out_ch, kernel_size=(kt, kh, kw),
                                       stride=(kt, kh, kw),
                                       bias=bias).to(dt).cuda()
                cases.append((geom, bias, dt_name, conv,
                              x.to(dt).cuda()))

    for geom, bias, dt_name, conv, x in cases:
        for cudnn_on in (False, True):
            torch.backends.cudnn.enabled = cudnn_on
            bench(conv, x, f"{geom}-bias{int(bias)}-{dt_name}-cudnn"
                  f"{'on' if cudnn_on else 'off'}")
    torch.backends.cudnn.enabled = True
    log("CONV-MICRO-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())