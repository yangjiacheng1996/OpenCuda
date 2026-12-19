#!/usr/bin/env python3
"""SA-0173 Stage 1 — LARGE-m shape microbenchmark (OQ-63).

SA-0172 pinned the single-GEMM residual 1.4-2.2x at m=121 (decode/text-prefill
shape).  Vision prefill4 (1.34x) amplifies the gap SUPERLINEARLY with m
(bigger batches -> more compute-bound).  This probe measures OUR vs OFFICIAL
at PREFILL-scale m so the deep-opt target (Stage 2) is quantified at the
shapes that actually drive the model-level gap.

Instrument = sa0167_probe_prefill_gemm.py REUSED VERBATIM methodology
(cuda events, WARMUP=5, REPS=30, median; PGEMM line format identical so the
SA-0172 parser family applies; only the m sweep + family subset differ):

  families : q_proj / o_proj / gate_up / down / lm_head  (k_proj / v_proj
             EXCLUDED per SA-0172 §3.4: official-side bimodal dispatch,
             our side already fast/parity — not a target)
  m values : 121 (anchor, SA-0172 comparability) / 512 / 1024 / 2048 / 4096
  route    : linear (the MODEL route: F.linear -> Lt + bias; SA-0172 showed
             the mm route mirrors the same pattern — linear suffices and
             halves the battery)
  dtype    : bf16 (the model dtype)

Output lines (machine-readable; m is part of the key this time):
  PGEMM <family> bf16 linear m=<m> n=<n> k=<k> dev_us=<us> tflops=<f>
  S173-BIGM-DONE
"""
import sys

import torch

REPS = 30
WARMUP = 5

# Qwen2.5-1.5B geometry (config.json, read-only; same source as SA-0167/0172)
HIDDEN = 1536
INTER = 8960
VOCAB = 151936

FAMILIES = [
    # (name, k, n)  — linear: x (m,k) @ W.T (k,n); W is (n,k) row-major
    ("q_proj",  HIDDEN, HIDDEN),
    ("o_proj",  HIDDEN, HIDDEN),
    ("gate_up", HIDDEN, INTER),
    ("down",    INTER,  HIDDEN),
    ("lm_head", HIDDEN, VOCAB),
]

M_VALUES = [121, 512, 1024, 2048, 4096]  # 121 = SA-0172 anchor


def dev_time_us(fn):
    """Median device time (cuda events) of fn, one call per rep.
    VERBATIM sa0167_probe_prefill_gemm.py methodology."""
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


def pgemm(family, m, n, k, fn):
    dt_us = dev_time_us(fn)
    fl = 2.0 * m * n * k
    tflops = fl / (dt_us * 1e-6) / 1e12
    print(f"PGEMM {family} bf16 linear m={m} n={n} k={k} "
          f"dev_us={dt_us:.1f} tflops={tflops:.2f}", flush=True)


def suite_bigm():
    torch.manual_seed(0)
    dt = torch.bfloat16
    for name, k, n in FAMILIES:
        # weights are m-independent: allocate ONCE per family, sweep m
        w = torch.randn(n, k, dtype=dt, device="cuda") * 0.02
        b = torch.randn(n, dtype=dt, device="cuda")
        for m in M_VALUES:
            x = torch.randn(m, k, dtype=dt, device="cuda")
            pgemm(name, m, n, k,
                  lambda x=x, w=w, b=b: torch.nn.functional.linear(x, w, b))
            del x
        del w, b
        torch.cuda.empty_cache()


def main():
    torch.backends.cuda.enable_cudnn_sdp(False)  # PM iron rule (SDPA)
    torch.cuda.init()
    print(f"S173-BIGM torch={torch.__version__} "
          f"dev={torch.cuda.get_device_name(0)}", flush=True)
    suite_bigm()
    print("S173-BIGM-DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
