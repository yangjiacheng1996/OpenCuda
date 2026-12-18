#!/usr/bin/env python3
"""SA-0161 — Stage 4: end-to-end minimal LLM-style inference (if reachable).

The full-chain view: layernorm → QKV linear (cublas) → attention → out
linear (cublas) → residual → FFN (cublas+native gelu) → final LN → lm_head
(cublas) → logits → greedy decode loop (argmax native).  Every check is
data-verified against the SAME model run on CPU fp32 (pitfall 7).

Checks:
  E1  one minimal transformer block vs CPU          (the taskbook's block)
  E2  2-layer mini GPT, prefill (SDPA default)      (real dispatch chain)
  E3  2-layer mini GPT, prefill (manual attention)  (pure cublas+native)
  E4  greedy 3-token decode loop vs CPU decode      (repeated-forward + argmax)
  E5  /proc/self/maps provenance dump: which cublas/cudnn/cudart/libcuda
      files actually served the run (venv wheels vs system — the
      "official user-space lib" dependence question, made visible)

Run IDENTICALLY under LD_PRELOAD compat vs official; logs must match
(E5 prints file paths — stable across both runs).  Exit 0 + VERDICT.
"""
import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

PASS = 0
FAIL = 0

VOCAB, DIM, HEADS, FFN, LAYERS, SEQ = 64, 64, 4, 256, 2, 8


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


def build_model(seed=200):
    """Deterministic mini-GPT: emb + LAYERS×(LN→attn→+res→LN→FFN→+res)
    → final LN → lm_head.  All weights CPU-seeded (same tensors on both
    sides of the comparison)."""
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


def attn_block(m, x, i, manual):
    """LN → QKV → heads → attention → merge → Wo → (residual added by caller
    pattern: here returns the attention output; caller adds residual)."""
    h = F.layer_norm(x, (DIM,), m[f"ln1_w{i}"], m[f"ln1_b{i}"])
    B_, S_, _ = h.shape
    q = h @ m[f"wq{i}"]                       # cublas
    kv = h @ m[f"wkv{i}"]                     # cublas
    k, v = kv.split(DIM, dim=-1)
    hd = DIM // HEADS
    q = q.view(B_, S_, HEADS, hd).transpose(1, 2)
    k = k.view(B_, S_, HEADS, hd).transpose(1, 2)
    v = v.view(B_, S_, HEADS, hd).transpose(1, 2)
    if manual:
        scores = q @ k.transpose(-2, -1) / math.sqrt(hd)   # cublas
        w = F.softmax(scores, dim=-1)                      # native
        o = w @ v                                          # cublas
    else:
        o = F.scaled_dot_product_attention(q, k, v)        # auto-dispatch
    o = o.transpose(1, 2).reshape(B_, S_, DIM)
    return o @ m[f"wo{i}"]                                # cublas


def ffn_block(m, x, i):
    h = F.layer_norm(x, (DIM,), m[f"ln2_w{i}"], m[f"ln2_b{i}"])
    h = F.gelu(h @ m[f"w1{i}"])          # cublas + native gelu
    return h @ m[f"w2{i}"]               # cublas


def model_fwd(m, toks, manual=False):
    x = F.embedding(toks, m["emb"])
    for i in range(LAYERS):
        x = x + attn_block(m, x, i, manual)
        x = x + ffn_block(m, x, i)
    x = F.layer_norm(x, (DIM,), m["lnf_w"], m["lnf_b"])
    return x @ m["lm"]                   # cublas (lm_head)


def to_cuda(m):
    return {k: v.cuda() for k, v in m.items()}


def e1():
    """One minimal transformer block: LN→QKV→attn→out→res (taskbook block)."""
    m = build_model(seed=201)
    toks = (torch.arange(SEQ, dtype=torch.long) % VOCAB).view(1, -1)
    x0 = F.embedding(toks, m["emb"])
    # GPU: block only (attn+res), fp32, SDPA default
    g = to_cuda(m)
    x0g = x0.cuda()
    a_out = attn_block(g, x0g, 0, manual=False)
    y = (x0g + a_out).cpu()
    # CPU reference: same block
    a_ref = attn_block(m, x0, 0, manual=True)
    ref = x0 + a_ref
    e = float((y - ref).abs().max())
    assert e < 1e-2, f"E1 block max_err={e}"
    return f"block LN→QKV→attn→out→res max_err={e:.2e}"


def e2():
    m = build_model(200)
    toks = torch.tensor([[7, 3, 11, 2, 19, 5, 23, 1]], dtype=torch.long)
    logits = model_fwd(to_cuda(m), toks.cuda(), manual=False)
    torch.cuda.synchronize()
    ref = model_fwd(m, toks, manual=True)
    e = float((logits.cpu() - ref).abs().max())
    assert e < 1e-2, f"E2 prefill max_err={e}"
    assert bool(torch.isfinite(logits).all()), "E2 non-finite logits"
    return f"2-layer prefill (SDPA default) max_err={e:.2e} shape={tuple(logits.shape)}"


def e3():
    m = build_model(200)
    toks = torch.tensor([[7, 3, 11, 2, 19, 5, 23, 1]], dtype=torch.long)
    logits = model_fwd(to_cuda(m), toks.cuda(), manual=True)
    torch.cuda.synchronize()
    ref = model_fwd(m, toks, manual=True)
    e = float((logits.cpu() - ref).abs().max())
    assert e < 1e-2, f"E3 prefill-manual max_err={e}"
    return f"2-layer prefill (manual attn) max_err={e:.2e}"


def e4():
    """Greedy 3-token decode loop (repeated forward + argmax native)."""
    m = build_model(200)
    toks = torch.tensor([[7, 3, 11, 2, 19, 5, 23, 1]], dtype=torch.long)
    gm = to_cuda(m)
    cur = toks.cuda()
    gen_gpu = []
    for _ in range(3):
        logits = model_fwd(gm, cur, manual=False)
        nxt = logits[:, -1, :].argmax(-1)          # native argmax kernel
        gen_gpu.append(int(nxt))
        cur = torch.cat([cur, nxt.view(1, 1)], dim=1)
    # CPU reference decode (manual attn on both sides for exact match)
    curc = toks.clone()
    gen_cpu = []
    for _ in range(3):
        logits = model_fwd(m, curc, manual=True)
        nxt = logits[:, -1, :].argmax(-1)
        gen_cpu.append(int(nxt))
        curc = torch.cat([curc, nxt.view(1, 1)], dim=1)
    assert gen_gpu == gen_cpu, f"E4 decode mismatch gpu={gen_gpu} cpu={gen_cpu}"
    return f"greedy 3-token decode {gen_gpu} == CPU"


def e5():
    """Library provenance from /proc/self/maps (what actually served this
    run): cublas/cublasLt/cudnn/cudart/libcuda file paths."""
    seen = {}
    with open("/proc/self/maps") as fh:
        for line in fh:
            path = line.rsplit(" ", 1)[-1].strip()
            for key in ("libcublas", "libcudnn", "libcudart", "libcuda.so",
                        "libocrt_compat"):
                if key in path:
                    seen.setdefault(key, set()).add(path)
    lines = []
    for key in sorted(seen):
        for p in sorted(seen[key]):
            lines.append(f"{key} -> {p}")
    print("[E5] mapped-lib provenance:", flush=True)
    for ln in lines:
        print(f"  {ln}", flush=True)
    has_compat = any("libocrt_compat" in ln for ln in lines)
    has_sys_cudart = any("/usr/local/cuda" in p for key in seen
                         for p in seen[key] if "cudart" in key)
    print(f"E5 compat_loaded={has_compat} system_cudart_loaded={has_sys_cudart}",
          flush=True)
    return f"{len(lines)} mapped lib lines (compat={has_compat})"


def main():
    torch.cuda.init()
    print(f"S4 torch={torch.__version__}", flush=True)
    for tag, fn in [("E1", e1), ("E2", e2), ("E3", e3), ("E4", e4),
                    ("E5", e5)]:
        check(tag, fn)
    print(f"VERDICT: STAGE4-E2E {PASS}/5 PASS, {FAIL} FAIL", flush=True)
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
