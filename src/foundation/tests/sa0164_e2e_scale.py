#!/usr/bin/env python3
"""SA-0164 — Stage C: FULLER LLM load on the own full stack (stretch).

Stage A re-ran the SA-0161 Stage-4 template (2 layers, DIM=64, 8-token
decode).  Stage C scales the hand-built transformer up and lengthens the
generation, still bounded (prefill-form decode, no KV-cache — SA-0161
OQ-C; SA-0165 candidate) and still on the own stack:

  geometry: LAYERS=4, DIM=256, HEADS=8, FFN=1024, VOCAB=256, SEQ=16
            (~3.3M params — LLM-shaped, not LLM-sized)
  S1  fp32 prefill (16 tokens) vs CPU fp32 reference
  S2  fp32 greedy 24-token decode == CPU decode (exact; extended)
  S3  fp16 model + FLASH-forced SDPA: prefill rel-err + 8-token decode
      (tokens are DATA — runner cross-compares official vs compat)
  S4  bf16 model + FLASH-forced SDPA: same shape as S3
  S5  A1 provenance (/proc/self/maps), same per-stack logic as Stage A E8

Stack configs identical to Stage A (env SA0164_STACK: official | cudart |
cublas | full); cudnn SDPA disabled process-wide (PM decision).

Determinism: fixed seeds; no pointers/timings in output.
"""
import hashlib
import math
import os
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

PASS = 0
FAIL = 0

# Stage-C geometry (hand-built transformer, LLM-shaped)
VOCAB, DIM, HEADS, FFN, LAYERS, SEQ = 256, 256, 8, 1024, 4, 16
DECODE_N = 24          # fp32 greedy decode length (extended)
DECODE_HALF = 8        # half-precision decode length

STACK = os.environ.get("SA0164_STACK", "official")

TOL32 = 1e-2           # SA-0161 stage-4 class (O(1)-scaled model)
TOL16_REL = 5e-2       # SA-0163 precision-class discipline
TOLBF_REL = 1e-1

# NOTE: sdpa_kernel demands a LIST of SDPBackend (tuple → AssertionError;
# measured in the official-side smoke, SA-0161 pitfall-4 discipline).
PRIO32 = [SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]
PRIO_HALF = [SDPBackend.FLASH_ATTENTION]


def check(tag, fn):
    global PASS, FAIL
    print(f"[{tag}] start", flush=True)
    try:
        msg = fn()
    except Exception as exc:  # noqa: BLE001
        FAIL += 1
        print(f"[{tag}] EXC {type(exc).__name__}: {exc}", flush=True)
        return
    PASS += 1
    print(f"[{tag}] OK {msg}", flush=True)


def digest(t):
    c = t.detach().contiguous()
    if c.dtype == torch.float32:
        b = c.view(torch.int32)
    else:
        b = c.view(torch.int16)
    return hashlib.md5(b.cpu().numpy().tobytes()).hexdigest()


def build_model(seed=300):
    """Deterministic mini-GPT at Stage-C geometry (same builder pattern
    as Stage A / SA-0161, scaled)."""
    g = torch.Generator().manual_seed(seed)
    m = {}
    m["emb"] = torch.randn(VOCAB, DIM, generator=g) * 0.1
    for i in range(LAYERS):
        m[f"ln1_w{i}"] = torch.full((DIM,), 1.0)
        m[f"ln1_b{i}"] = torch.zeros(DIM)
        m[f"wq{i}"] = torch.randn(DIM, DIM, generator=g) * 0.1
        m[f"wkv{i}"] = torch.randn(DIM, 2 * DIM, generator=g) * 0.1
        m[f"wo{i}"] = torch.randn(DIM, DIM, generator=g) * 0.1
        m[f"ln2_w{i}"] = torch.full((DIM,), 1.0)
        m[f"ln2_b{i}"] = torch.zeros(DIM)
        m[f"w1{i}"] = torch.randn(DIM, FFN, generator=g) * 0.1
        m[f"w2{i}"] = torch.randn(FFN, DIM, generator=g) * 0.1
    m["lnf_w"] = torch.full((DIM,), 1.0)
    m["lnf_b"] = torch.zeros(DIM)
    m["lm"] = torch.randn(DIM, VOCAB, generator=g) * 0.1
    return m


def attn_block(m, x, i, manual, prio):
    h = F.layer_norm(x, (DIM,), m[f"ln1_w{i}"], m[f"ln1_b{i}"])
    B_, S_, _ = h.shape
    q = h @ m[f"wq{i}"]
    kv = h @ m[f"wkv{i}"]
    k, v = kv.split(DIM, dim=-1)
    hd = DIM // HEADS
    q = q.view(B_, S_, HEADS, hd).transpose(1, 2)
    k = k.view(B_, S_, HEADS, hd).transpose(1, 2)
    v = v.view(B_, S_, HEADS, hd).transpose(1, 2)
    if manual:
        scores = q @ k.transpose(-2, -1) / math.sqrt(hd)
        w = F.softmax(scores, dim=-1)
        o = w @ v
    else:
        with sdpa_kernel(prio):
            o = F.scaled_dot_product_attention(q, k, v)
    o = o.transpose(1, 2).reshape(B_, S_, DIM)
    return o @ m[f"wo{i}"]


def ffn_block(m, x, i):
    h = F.layer_norm(x, (DIM,), m[f"ln2_w{i}"], m[f"ln2_b{i}"])
    h = F.gelu(h @ m[f"w1{i}"])
    return h @ m[f"w2{i}"]


def model_fwd(m, toks, manual=False, prio=PRIO32):
    x = F.embedding(toks, m["emb"])
    for i in range(LAYERS):
        x = x + attn_block(m, x, i, manual, prio)
        x = x + ffn_block(m, x, i)
    x = F.layer_norm(x, (DIM,), m["lnf_w"], m["lnf_b"])
    return x @ m["lm"]


def to_cuda(m, dtype=None):
    if dtype is None:
        return {k: v.cuda() for k, v in m.items()}
    return {k: v.cuda().to(dtype) for k, v in m.items()}


def greedy_decode(m, toks, n, manual=False, prio=PRIO32, tie_report=False):
    cur = toks
    gen = []
    for _ in range(n):
        logits = model_fwd(m, cur, manual=manual, prio=prio)
        nxt = logits[:, -1, :].argmax(-1)
        gen.append(int(nxt))
        if tie_report:
            top2 = torch.topk(logits[:, -1, :], 2)
            gap = float(top2.values[0, 0] - top2.values[0, 1])
            if gap < 1e-3:
                print(f"NEAR-TIE step={len(gen) - 1} gap={gap:.2e}",
                      flush=True)
        cur = torch.cat([cur, nxt.view(1, 1)], dim=1)
    return gen


def prompt_tokens():
    """Deterministic prompt (VOCAB=256 now)."""
    g = torch.Generator().manual_seed(7)
    return torch.randint(0, VOCAB, (1, SEQ), generator=g, dtype=torch.long)


def s0():
    flags = {}
    for name in ("flash_sdp_enabled", "mem_efficient_sdp_enabled",
                 "math_sdp_enabled", "cudnn_sdp_enabled"):
        fn = getattr(torch.backends.cuda, name, None)
        try:
            flags[name] = bool(fn()) if fn else None
        except Exception:  # noqa: BLE001
            flags[name] = None
    dev = torch.cuda.get_device_name()
    print(f"S0-TORCH {torch.__version__} cuda={torch.version.cuda} dev={dev}",
          flush=True)
    print(f"S0-TF32 {torch.backends.cuda.matmul.allow_tf32}", flush=True)
    for k in sorted(flags):
        print(f"S0-FLAG {k}={flags[k]}", flush=True)
    assert flags.get("cudnn_sdp_enabled") is False, \
        "cudnn SDPA must be disabled (PM decision)"
    return f"config ok (geometry {LAYERS}x{DIM}/FFN{FFN}/{HEADS}h, cudnn-sdp off)"


def s1():
    """fp32 prefill (16 tokens, 4 layers) vs CPU fp32 reference."""
    m = build_model(300)
    toks = prompt_tokens()
    logits = model_fwd(to_cuda(m), toks.cuda(), manual=False, prio=PRIO32)
    torch.cuda.synchronize()
    ref = model_fwd(m, toks, manual=True)
    e = float((logits.cpu() - ref).abs().max())
    assert e < TOL32, f"S1 prefill max_err={e}"
    assert bool(torch.isfinite(logits).all()), "S1 non-finite logits"
    return (f"4-layer fp32 prefill (SDPA-routed) max_err={e:.2e} "
            f"shape={tuple(logits.shape)} DIGEST S1prefill32 {digest(logits.cpu())}")


def s2():
    """fp32 greedy 24-token decode == CPU decode (exact; extended)."""
    m = build_model(300)
    toks = prompt_tokens()
    gen_gpu = greedy_decode(to_cuda(m), toks.cuda(), DECODE_N,
                            manual=False, prio=PRIO32)
    gen_cpu = greedy_decode(m, toks.clone(), DECODE_N, manual=True)
    assert gen_gpu == gen_cpu, f"S2 decode mismatch gpu={gen_gpu} cpu={gen_cpu}"
    print(f"S2-TOKENS {gen_gpu}", flush=True)
    return f"greedy {DECODE_N}-token decode == CPU"


def s3():
    """fp16 + FLASH-forced SDPA: prefill rel-err + 8-token decode."""
    m = build_model(300)
    toks = prompt_tokens()
    gm = to_cuda(m, dtype=torch.float16)
    logits = model_fwd(gm, toks.cuda(), manual=False, prio=PRIO_HALF)
    torch.cuda.synchronize()
    ref = model_fwd(m, toks, manual=True)
    e = float((logits.float().cpu() - ref).abs().max())
    rel = e / (float(ref.abs().max()) + 1e-9)
    assert rel < TOL16_REL, f"S3 fp16 prefill rel_err={rel:.2e}"
    assert bool(torch.isfinite(logits).all()), "S3 non-finite logits"
    gen = greedy_decode(gm, toks.cuda(), DECODE_HALF, manual=False,
                        prio=PRIO_HALF, tie_report=True)
    print(f"S3-TOKENS {gen}", flush=True)
    return (f"fp16 FLASH prefill rel_err={rel:.2e} decode {len(gen)} tokens "
            f"DIGEST S3fp16 {digest(logits)}")


def s4():
    """bf16 + FLASH-forced SDPA: same shape as S3."""
    m = build_model(300)
    toks = prompt_tokens()
    gm = to_cuda(m, dtype=torch.bfloat16)
    logits = model_fwd(gm, toks.cuda(), manual=False, prio=PRIO_HALF)
    torch.cuda.synchronize()
    ref = model_fwd(m, toks, manual=True)
    e = float((logits.float().cpu() - ref).abs().max())
    rel = e / (float(ref.abs().max()) + 1e-9)
    assert rel < TOLBF_REL, f"S4 bf16 prefill rel_err={rel:.2e}"
    assert bool(torch.isfinite(logits).all()), "S4 non-finite logits"
    gen = greedy_decode(gm, toks.cuda(), DECODE_HALF, manual=False,
                        prio=PRIO_HALF, tie_report=True)
    print(f"S4-TOKENS {gen}", flush=True)
    return (f"bf16 FLASH prefill rel_err={rel:.2e} decode {len(gen)} tokens "
            f"DIGEST S4bf16 {digest(logits)}")


def s5():
    """A1 provenance — same per-stack logic as Stage A E8."""
    keys = ("libcublas", "libcudnn", "libcudart", "libcuda.so",
            "libocrt_compat", "libtorch_cuda")
    seen = {}
    with open("/proc/self/maps") as fh:
        for line in fh:
            path = line.rsplit(" ", 1)[-1].strip()
            if not path.startswith("/"):
                continue
            for key in keys:
                if key in path:
                    seen.setdefault(key, set()).add(path)
    lines = []
    for key in sorted(seen):
        for p in sorted(seen[key]):
            lines.append(f"{key} -> {p}")
    print("[S5] mapped-lib provenance:", flush=True)
    for ln in lines:
        print(f"  {ln}", flush=True)
    allp = [p for s in seen.values() for p in s]
    # classic cublas vs cublasLt distinguished ("libcublas" ⊂ "libcublasLt"
    # — the Stage-A first draft conflated them; measured in config B).
    off_cublas = any("nvidia/cu13" in p and "libcublas.so" in p for p in allp)
    off_cublasLt = any("nvidia/cu13" in p and "libcublasLt.so" in p
                       for p in allp)
    # cudnn wheel home = site-packages/nvidia/cudnn/lib (NOT nvidia/cu13 —
    # measured).  WE ship no cudnn at all → ANY libcudnn mapping = official.
    # STRUCTURAL FACT (SA-0164): libcudnn.so.9 ∈ DT_NEEDED(libtorch_cuda)
    # → mapped at import in EVERY run (official control included);
    # compute-level independence is what we prove (flag + digest + audit).
    off_cudnn = any("libcudnn" in p for p in allp)
    off_cudart = any("libcudart" in p and "libocrt_compat" not in p
                     for p in allp)
    own_cudart = any("libocrt_compat" in p for p in allp)
    own_cublas = any(("libcublas.so" in p or "libcublasLt.so" in p)
                     and "nvidia/cu13" not in p for p in allp)
    driver = any("/usr/lib/wsl/lib/libcuda.so" in p for p in allp)
    print(f"S5-OFFICIAL-CUBLAS-LOADED: {off_cublas}", flush=True)
    print(f"S5-OFFICIAL-CUBLASLT-LOADED: {off_cublasLt}", flush=True)
    print(f"S5-OFFICIAL-CUDNN-LOADED: {off_cudnn} (DT_NEEDED structural — "
          f"mapped in official control too; compute-unused, see report)",
          flush=True)
    print(f"S5-OFFICIAL-CUDART-LOADED: {off_cudart}", flush=True)
    print(f"S5-OWN-CUDART-LOADED: {own_cudart}", flush=True)
    print(f"S5-OWN-CUBLAS-LOADED: {own_cublas}", flush=True)
    print(f"S5-DRIVER-LOADED: {driver}", flush=True)
    if STACK == "official":
        assert off_cublas, "control blind: official cublas not mapped"
    elif STACK == "full":
        # HARD: the compute path is 100% ours — the WHOLE official family
        # (classic cublas + Lt + cudart) is zero under soname dedup;
        # cudnn reported-not-asserted (DT_NEEDED structural fact above)
        assert not off_cublas, "official cublas loaded under FULL compat"
        assert not off_cublasLt, "official cublasLt loaded under FULL compat"
        assert not off_cudart, "official cudart loaded under FULL compat"
        assert own_cudart and own_cublas and driver
    elif STACK == "cublas":
        # Config B: official cudart lazy chain maps the official Lt
        # (residency — reported); official classic cublas load FAILS
        # (its cublasLtCtxInit binds to OUR preloaded Lt — interception).
        assert not off_cublas, "official classic cublas loaded (pair failed?)"
        assert own_cublas
    elif STACK == "cudart":
        assert own_cudart
    else:
        raise SystemExit(f"unknown SA0164_STACK={STACK!r}")
    return (f"provenance ok (stack={STACK}: official_cublas={off_cublas}, "
            f"official_cublasLt={off_cublasLt}, official_cudart={off_cudart}, "
            f"official_cudnn_mapped={off_cudnn}[DT_NEEDED], driver={driver})")


def main():
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.cuda.init()
    print(f"S164C torch={torch.__version__} stack={STACK} "
          f"geometry={LAYERS}x{DIM}/FFN{FFN}/{HEADS}h/SEQ{SEQ} "
          f"decode={DECODE_N}/{DECODE_HALF}", flush=True)
    for tag, fn in [("S0", s0), ("S1", s1), ("S2", s2),
                    ("S3", s3), ("S4", s4), ("S5", s5)]:
        check(tag, fn)
    print(f"VERDICT: SA0164-SCALE {PASS}/6 PASS, {FAIL} FAIL", flush=True)
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
