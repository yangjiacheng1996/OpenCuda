#!/usr/bin/env python3
"""SA-0164 — kernel-audit feasibility probe: does torch.profiler list CUDA
kernel names on this stack (and does it work under the compat stack)?

If yes, the battery can AUDIT which kernels actually served the run:
  - our inherited GEMM kernels (gemm_* device names) on the compat side;
  - torch-native kernels (softmax/layernorm/gelu/flash...);
  - and the ABSENCE of cudnn kernel names (cudnn mapped-but-unused).

Usage: python sa0164_kernel_audit.py
"""
import torch

torch.backends.cuda.enable_cudnn_sdp(False)
torch.cuda.init()

x = torch.randn(256, 256, device="cuda")
w = torch.randn(256, 256, device="cuda")
q = torch.randn(1, 4, 16, 64, device="cuda")

from torch.nn.attention import SDPBackend, sdpa_kernel
import torch.nn.functional as F

with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA]) as prof:
    y = x @ w
    torch.cuda.synchronize()
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
        o = torch.nn.functional.scaled_dot_product_attention(q, q, q)
    torch.cuda.synchronize()

print("AUDIT-BEGIN")
for evt in prof.key_averages():
    if evt.self_device_time_total > 0 or evt.self_cpu_time_total > 0:
        print(f"  {evt.key} | dev_us={evt.self_device_time_total:.1f}")
print("AUDIT-END")

# fp16 + FLASH-forced section: catalog the flash kernel name + the half
# GEMM kernel name (the PM-preferred attention route + fp16 GEMM).
qh = torch.randn(1, 4, 16, 64, device="cuda", dtype=torch.float16)
xh, wh = x.half(), w.half()
with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA]) as prof2:
    yh = xh @ wh
    torch.cuda.synchronize()
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        oh = F.scaled_dot_product_attention(qh, qh, qh)
    torch.cuda.synchronize()

print("AUDIT-FP16-BEGIN")
for evt in prof2.key_averages():
    if evt.self_device_time_total > 0 or evt.self_cpu_time_total > 0:
        print(f"  {evt.key} | dev_us={evt.self_device_time_total:.1f}")
print("AUDIT-FP16-END")
print("AUDIT-DONE")
