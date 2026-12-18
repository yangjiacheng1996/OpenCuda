#!/usr/bin/env python3
"""SA-0165 — kernel audit for the REAL-framework GPT-2 workload (torch
profiler).  Answers "WHO computed the results" on the compat side:
  - our inherited GEMM kernel names (gemm_sgemm_fp32 / gemm_f16/bf16_f32acc
    / cublas163 bias kernel) — Conv1D=addmm, attention matmuls, lm_head;
  - SDPA aten path actually taken by transformers (math vs flash — torch
    dispatch fact, cudnn disabled);
  - KV-cache decode-step kernels (cat/index/update chain);
  - the ABSENCE of cudnn kernel signatures (mapped-but-never-executor).
Battery greps the markers (AUDIT-*-BEGIN/END) + cudnn signatures.

Usage: python sa0165_kernel_audit.py   (runs the workload; catalog to stdout)
"""
import copy

import torch
import transformers
from transformers import GPT2Config, GPT2LMHeadModel

torch.backends.cuda.enable_cudnn_sdp(False)
torch.cuda.init()

VOCAB, N_POS, N_EMBD, N_LAYER, N_HEAD = 50257, 128, 256, 4, 4
SEQ = 16


def build(seed=165):
    torch.manual_seed(seed)
    return GPT2LMHeadModel(
        GPT2Config(vocab_size=VOCAB, n_positions=N_POS, n_embd=N_EMBD,
                   n_layer=N_LAYER, n_head=N_HEAD)).eval()


def catalog(prof, begin, end):
    print(begin, flush=True)
    for evt in prof.key_averages():
        if evt.self_device_time_total > 0 or evt.self_cpu_time_total > 0:
            print(f"  {evt.key} | dev_us={evt.self_device_time_total:.1f}",
                  flush=True)
    print(end, flush=True)


model = build()
ids = torch.randint(0, VOCAB, (1, SEQ),
                    generator=torch.Generator().manual_seed(166))
gpu = copy.deepcopy(model).cuda()

# --- fp32 section: prefill (GEMM family + SDPA math path) ---
with torch.no_grad(), torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA]) as prof:
    gpu(ids.cuda())
    torch.cuda.synchronize()
catalog(prof, "AUDIT-BEGIN", "AUDIT-END")

# --- fp16 section: prefill (half GEMM + flash-class routing) ---
gpu16 = copy.deepcopy(model).cuda().half()
with torch.no_grad(), torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA]) as prof2:
    gpu16(ids.cuda())
    torch.cuda.synchronize()
catalog(prof2, "AUDIT-FP16-BEGIN", "AUDIT-FP16-END")

# --- KV-cache decode section: 1-token steps through DynamicCache ---
with torch.no_grad():
    out = gpu(ids.cuda())
    cache = out.past_key_values
    step = torch.tensor([[int(out.logits[:, -1, :].argmax(-1))]],
                        device="cuda")
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA]) as prof3:
        gpu(step, cache=cache)
        torch.cuda.synchronize()
catalog(prof3, "AUDIT-KVCACHE-BEGIN", "AUDIT-KVCACHE-END")

print("AUDIT-DONE", flush=True)
