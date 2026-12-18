#!/usr/bin/env python3
"""SA-0170 Stage 1 — device GEMM gap deep-dive probe (root-cause isolation).

SA-0169 located the ONLY remaining perf gap = device GEMM efficiency
(vision tower 2.32x / prefill 2.15x / prefill4 2.88x vs official). SA-0167
named candidate root causes RC-1..RC-6 (tile/dispatch, no cp.async pipeline,
no split-K, Kahan fp32, register pressure, no shape dispatch) but did NOT
attribute WHICH one dominates, and did NOT weight them by workload.

This probe adds the two missing pieces (bounded, measurement-only):

  E2  occupancy axis   : n-scan (and m-scan) at fixed k — our 64x64-tile
                         kernel's block count vs achieved TFLOPS. Isolates
                         RC-1/RC-6 (block starvation on small-n shapes:
                         k_proj class = 8 blocks / 46 SM).
  E3  K-depth axis     : k-scan at fixed m,n — serial K-loop scaling vs
                         official split-K family. Isolates RC-3 (large-k
                         shapes: down k=8960 class, 8x gap).
  E4  compute-bound    : large square scan — pipeline efficiency at scale.
                         Isolates RC-2 (no cp.async prefetch; official
                         stages_3 scales, ours flat).
  E5  vision-tower     : qwen2_vl tower GEMM shapes (from the model config,
                         read-only) — confirms the same RC classes dominate
                         the VISION gap, not just text prefill.
  cfg  geometry dump   : read the model config for the E5 shape list.

Timing discipline (SA-0166 P3 / SA-0167 pitfall-2 family): cuda events,
median of REPS, warmup first, inputs built OUTSIDE the timed closure,
sanity check vs CPU reference per dtype (data validity).

Output lines machine-readable:
  DP <suite> <tag> <dtype> m=<m> n=<n> k=<k> dev_us=<us> tflops=<f> blocks=<b>
"""
import argparse
import json
import sys

import torch

REPS = 20
WARMUP = 5
TOL = {torch.float32: 2e-3, torch.float16: 5e-3, torch.bfloat16: 5e-2}

# our inherited bf16/fp16 kernel geometry (compat dispatch, cublas163_core.c)
OUR_TILE_M, OUR_TILE_N = 64, 64
SM_COUNT = 46  # RTX 4070 Laptop (sm_89); queried at runtime below


def blocks_ours(m, n):
    return ((n + OUR_TILE_N - 1) // OUR_TILE_N) * (
        (m + OUR_TILE_M - 1) // OUR_TILE_M)


def dev_time_us(fn):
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
        ts.append(ev0.elapsed_time(ev1) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def dp(suite, tag, dt, m, n, k, fn):
    us = dev_time_us(fn)
    tf = 2.0 * m * n * k / (us * 1e-6) / 1e12
    print(f"DP {suite} {tag} {dt} m={m} n={n} k={k} dev_us={us:.1f} "
          f"tflops={tf:.2f} blocks={blocks_ours(m, n)}", flush=True)
    return us


def mm_fn(a, b):
    return lambda: torch.mm(a, b)


def suite_e2_occupancy():
    """n-scan: fix m=k=512, vary n 64..4096 (block starvation axis).
    m-scan: fix n=k=512, vary m 16..512 (same axis, other operand)."""
    torch.manual_seed(10)
    dt = torch.bfloat16
    for n in (64, 128, 256, 384, 512, 1024, 2048, 4096):
        a = torch.randn(512, 512, dtype=dt, device="cuda")
        b = torch.randn(512, n, dtype=dt, device="cuda")
        dp("e2", f"n{n}", "bf16", 512, n, 512, mm_fn(a, b))
        del a, b
        torch.cuda.empty_cache()
    for m in (16, 32, 64, 96, 128, 256, 512):
        a = torch.randn(m, 512, dtype=dt, device="cuda")
        b = torch.randn(512, 512, dtype=dt, device="cuda")
        dp("e2", f"m{m}", "bf16", m, 512, 512, mm_fn(a, b))
        del a, b
        torch.cuda.empty_cache()


def suite_e3_kdepth():
    """k-scan: fix m=n=512, vary k 512..32768 (serial K-loop axis)."""
    torch.manual_seed(11)
    dt = torch.bfloat16
    for k in (512, 1024, 2048, 4096, 8192, 16384, 32768):
        a = torch.randn(512, k, dtype=dt, device="cuda")
        b = torch.randn(k, 512, dtype=dt, device="cuda")
        dp("e3", f"k{k}", "bf16", 512, 512, k, mm_fn(a, b))
        del a, b
        torch.cuda.empty_cache()


def suite_e4_compute():
    """large square scan (pipeline efficiency at scale)."""
    torch.manual_seed(12)
    dt = torch.bfloat16
    for n in (1024, 2048, 3072, 4096, 6144, 8192):
        a = torch.randn(n, n, dtype=dt, device="cuda")
        b = torch.randn(n, n, dtype=dt, device="cuda")
        dp("e4", f"sq{n}", "bf16", n, n, n, mm_fn(a, b))
        del a, b
        torch.cuda.empty_cache()


def suite_e5_vision(model_dir):
    """qwen2_vl vision-tower GEMM shapes (config read-only) at the model's
    own patch counts. Tower geometry per Qwen2-VL family: qkv = hidden->3*
    hidden (or separate), attn out hidden->hidden, MLP gate_up hidden->mlp,
    down mlp->hidden; merger: (hidden*merge^2)->hidden... exact numbers come
    from the config; m = merged token count (post spatial-merge) AND patch
    count (pre-merge) — both measured (conv output patches vs block stream).
    """
    with open(model_dir + "/config.json") as f:
        c = json.load(f)
    vc = c.get("vision_config") or {}
    # qwen2_vl vision geometry: embed_dim is the tower width (this model's
    # config carries hidden_size=896 = the TEXT tower value — do not use it
    # for the vision stream; verified against config dump, SA-0170 Stage 1).
    h = vc.get("embed_dim") or vc.get("hidden_size", 1280)
    heads = vc.get("num_heads") or vc.get("num_attention_heads", 16)
    ratio = vc.get("mlp_ratio", 4)
    inter = vc.get("intermediate_size") or (h * ratio)
    hd = h // max(heads, 1)
    merge = vc.get("spatial_merge_size", 2)
    print(f"DP cfg vision hidden={h} inter={inter} heads={heads} "
          f"head_dim={hd} merge={merge}", flush=True)
    dt = torch.bfloat16
    # patch stream (pre-merge) and merged stream (post-merge) token counts
    # for a 448x448 image at patch14/merge2 = 32x32 grid -> 1024 patches,
    # 256 merged tokens. (MinerU tile shapes vary; these bracket the range.)
    for tag, mseq in (("patch1024", 1024), ("merged256", 256),
                      ("patch4096", 4096)):
        # qkv-proj class: (mseq, h) @ (h, 3h)  [tn route, W row-major]
        w_qkv = torch.randn(3 * h, h, dtype=dt, device="cuda") * 0.02
        x = torch.randn(mseq, h, dtype=dt, device="cuda")
        dp("e5", f"{tag}-qkv", "bf16", mseq, 3 * h, h,
           lambda x=x, w=w_qkv: torch.mm(x, w.t()))
        del w_qkv, x
        torch.cuda.empty_cache()
        # attn-out class: (mseq, h) @ (h, h)
        w_o = torch.randn(h, h, dtype=dt, device="cuda") * 0.02
        x = torch.randn(mseq, h, dtype=dt, device="cuda")
        dp("e5", f"{tag}-o", "bf16", mseq, h, h,
           lambda x=x, w=w_o: torch.mm(x, w.t()))
        del w_o, x
        torch.cuda.empty_cache()
        # MLP gate_up class: (mseq, h) @ (h, inter)
        w_gu = torch.randn(inter, h, dtype=dt, device="cuda") * 0.02
        x = torch.randn(mseq, h, dtype=dt, device="cuda")
        dp("e5", f"{tag}-mlp", "bf16", mseq, inter, h,
           lambda x=x, w=w_gu: torch.mm(x, w.t()))
        del w_gu, x
        torch.cuda.empty_cache()
        # MLP down class: (mseq, inter) @ (inter, h)  [large-k class]
        w_d = torch.randn(h, inter, dtype=dt, device="cuda") * 0.02
        x = torch.randn(mseq, inter, dtype=dt, device="cuda")
        dp("e5", f"{tag}-down", "bf16", mseq, h, inter,
           lambda x=x, w=w_d: torch.mm(x, w.t()))
        del w_d, x
        torch.cuda.empty_cache()
    # merger class (Qwen2-VL PatchMerger, modeling source read-only):
    # input = merged-stream x (h * merge^2) -> fc1 (4h -> 4h) -> fc2
    # (4h -> text hidden). Text hidden read from the config (this model: 896).
    with open(model_dir + "/config.json") as f:
        tc = json.load(f).get("text_config", {}) or {}
    the = tc.get("hidden_size", 896)
    mseq = 256
    w1 = torch.randn(4 * h, 4 * h, dtype=dt, device="cuda") * 0.02
    x = torch.randn(mseq, 4 * h, dtype=dt, device="cuda")
    dp("e5", "merger-fc1", "bf16", mseq, 4 * h, 4 * h,
       lambda x=x, w=w1: torch.mm(x, w.t()))
    del w1, x
    torch.cuda.empty_cache()
    w2 = torch.randn(the, 4 * h, dtype=dt, device="cuda") * 0.02
    x = torch.randn(mseq, 4 * h, dtype=dt, device="cuda")
    dp("e5", "merger-fc2", "bf16", mseq, the, 4 * h,
       lambda x=x, w=w2: torch.mm(x, w.t()))
    del w2, x
    torch.cuda.empty_cache()


def suite_cfg(model_dir):
    with open(model_dir + "/config.json") as f:
        c = json.load(f)
    vc = c.get("vision_config") or {}
    tc = c.get("text_config", c)
    print(f"DP cfg text hidden={tc.get('hidden_size')} "
          f"inter={tc.get('intermediate_size')} layers={tc.get('num_hidden_layers')}"
          f" dtype={tc.get('torch_dtype')}", flush=True)
    print(f"DP cfg vision={json.dumps(vc)[:400]}", flush=True)


def suite_sanity():
    torch.manual_seed(13)
    for dt_name, dt in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        a = torch.randn(256, 256, dtype=dt, device="cuda")
        b = torch.randn(256, 256, dtype=dt, device="cuda")
        c = torch.mm(a, b)
        torch.cuda.synchronize()
        ref = a.float().cpu() @ b.float().cpu()
        rel = float((c.float().cpu() - ref).abs().max()) / (
            float(ref.abs().max()) + 1e-9)
        ok = rel < TOL[dt]
        print(f"SANITY mm256 {dt_name} rel={rel:.2e} "
              f"{'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            raise SystemExit(2)
        del a, b, c, ref
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite",
                    choices=["e2", "e3", "e4", "e5", "cfg", "sanity", "all"],
                    default="all")
    ap.add_argument("--model",
                    default="/home/lucy/phase23/models/"
                            "MinerU2.5-Pro-2605-1.2B")
    args = ap.parse_args()
    global SM_COUNT
    torch.cuda.init()
    try:
        SM_COUNT = torch.cuda.get_device_properties(
            0).multi_processor_count
    except Exception:
        pass
    torch.backends.cuda.enable_cudnn_sdp(False)
    print(f"S170-DEEPDIVE torch={torch.__version__} "
          f"dev={torch.cuda.get_device_name(0)} sm={SM_COUNT} "
          f"suite={args.suite}", flush=True)
    if args.suite in ("sanity", "all"):
        suite_sanity()
    if args.suite in ("cfg", "all"):
        suite_cfg(args.model)
    if args.suite in ("e2", "all"):
        suite_e2_occupancy()
    if args.suite in ("e3", "all"):
        suite_e3_kdepth()
    if args.suite in ("e4", "all"):
        suite_e4_compute()
    if args.suite in ("e5", "all"):
        suite_e5_vision(args.model)
    print("S170-DEEPDIVE-DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
