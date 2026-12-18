#!/usr/bin/env python3
"""SA-0164 — cudnn/cublas mapping-trigger isolation probe.

Question (measured, not guessed): WHEN does the official cudnn wheel get
mapped — at `import torch` (DT_NEEDED), at torch.cuda.init(), or at SDPA
dispatch?  And does the compat stack change any of that?

Stages (each dumps the relevant /proc/self/maps lines):
  T1  import torch (no CUDA)
  T2  + torch.cuda.init()
  T3  + one matmul (GEMM)
  T4  + one SDPA call (cudnn flag OFF — the PM-decision routing)
  T5  + one SDPA call (cudnn flag ON — contrast; official side only)

Usage: python sa0164_cudnn_trigger.py [--with-cudnn-on]
"""
import sys

import torch


def dump(stage):
    lines = []
    with open("/proc/self/maps") as fh:
        for line in fh:
            path = line.rsplit(" ", 1)[-1].strip()
            if ("libcudnn" in path or "libcublas" in path
                    or "libcudart" in path or "libocrt_compat" in path):
                if path not in lines:
                    lines.append(path)
    print(f"TRIGGER-{stage}:")
    for p in sorted(lines):
        print(f"  {p}")
    cudnn = any("libcudnn" in p for p in lines)
    print(f"TRIGGER-{stage}-CUDNN-MAPPED: {cudnn}")


def main():
    with_cudnn_on = "--with-cudnn-on" in sys.argv
    print(f"T1 import done: torch={torch.__version__}")
    dump("T1-import")
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.cuda.init()
    dump("T2-cudainit")
    x = torch.randn(64, 64, device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    dump("T3-matmul")
    q = torch.randn(1, 4, 8, 16, device="cuda")
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
        o = torch.nn.functional.scaled_dot_product_attention(q, q, q)
    torch.cuda.synchronize()
    dump("T4-sdpa-cudnn-off")
    if with_cudnn_on:
        torch.backends.cuda.enable_cudnn_sdp(True)
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            o2 = torch.nn.functional.scaled_dot_product_attention(q, q, q)
        torch.cuda.synchronize()
        dump("T5-sdpa-cudnn-on")
    print("TRIGGER-DONE")


if __name__ == "__main__":
    main()
