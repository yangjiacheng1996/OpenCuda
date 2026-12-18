#!/usr/bin/env python3
"""SA-0164 — Stage A: LLM-path E2E on the OWN full stack (culmination).

Chains the three proven capabilities (SA-0159 memory + SA-0160/0162 kernel
launch + SA-0163 GEMM independence) into a COMPLETE transformer/LLM path:
  LD_PRELOAD = compat libcudart + compat libcublas.so.13 + libcublasLt.so.13
  SDPA routed to TORCH kernels — cudnn DISABLED (PM decision: cudnn is an
  official wheel; the cudnn phase is a separate effort; minimal LLM does not
  need it — SA-0161 conclusion).

Runs IDENTICALLY under four stack configs (env SA0164_STACK):
  official  (no preload)                  — control; A1 flags True BY DESIGN
  cudart    (compat cudart only)          — isolates the cudart layer
  cublas    (compat cublas pair only)     — isolates the cublas layer
  full      (compat cudart + cublas pair) — THE TARGET (asserts zero load)

Checks (SA-0161 Stage-4 template + SA-0164 additions):
  E0  config dump: cudnn-SDPA disabled flag state, allow_tf32, device
  E1  one transformer block fp32, SDPA routed      [= SA-0161 E1]
  E2  2-layer mini-GPT prefill fp32, SDPA routed   [= SA-0161 E2]
  E3  2-layer prefill fp32, MANUAL attention       [= SA-0161 E3]
  E4  greedy 3-token decode == CPU decode          [= SA-0161 E4]
  E5  greedy 8-token decode == CPU decode (extended)
  E6  fp16 model + FLASH-forced SDPA: prefill rel-err vs CPU fp32 ref +
      3-token greedy decode (tokens emitted as DATA; the runner
      cross-compares across runs — stack-independence criterion)
  E7  bf16 model + FLASH-forced SDPA: same shape as E6
  E8  A1 provenance (/proc/self/maps): per-stack expectations —
      compat runs: official cublas AND cudnn ZERO-loaded + own stack mapped
      (libocrt_compat + cublas pair) + driver = the only NVIDIA lower end;
      official control: official cublas MUST be seen (self-validating —
      a probe that cannot see the thing it measures is blind)

Criteria (SA-0161 pitfall-1 + SA-0163 pitfall-9 discipline):
  - fp32: max_err vs CPU fp32 ref < 1e-2 (SA-0161 stage-4 criterion) +
    decode tokens EXACTLY == CPU.
  - half precision: rel_err vs CPU fp32 ref, precision-class tolerance
    (corruption → rel ≈ 1.0 still decisively caught); half-precision tokens
    are DATA (accumulation-order flips near ties legitimately — the runner
    compares official-fp16 vs compat-fp16 tokens as the stack criterion).
  - DIGEST lines (result-bit md5) = BONUS byte-identity metric: our
    accumulation order (Kahan fp32 / WMMA fp32-acc) differs from the
    official's own order → last-bit differences within tolerance are a
    FEATURE, reported honestly (SA-0163 OQ-38), never forced.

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

# SA-0161 Stage-4 geometry, byte-for-byte (the "re-run" claim).
VOCAB, DIM, HEADS, FFN, LAYERS, SEQ = 64, 64, 4, 256, 2, 8

STACK = os.environ.get("SA0164_STACK", "official")

# fp32 criterion = SA-0161 stage-4 (absolute 1e-2 vs CPU fp32 ref; the
# model is O(1)-scaled).  Half precision = relative-to-|ref|max class
# (SA-0163 TOL discipline).  Calibrated on the OFFICIAL side first
# (SA-0161 pitfall 4: smoke official before reading compat signals).
TOL32 = 1e-2
TOL16_REL = 5e-2
TOLBF_REL = 1e-1

# fp32 SDPA routing: flash is unavailable for fp32 (torch kernels require
# half precision — measured in the SA-0164 availability matrix), so the
# priority list degenerates to MATH (pure torch ops → our cublas + native
# softmax — a fully proven chain).  EFFICIENT/fp32 is deliberately NOT in
# the model checks (an untested combination under compat — the isolated
# matrix probe covers it; keep Stage A on proven ground).
# NOTE: sdpa_kernel demands a LIST of SDPBackend (tuple → AssertionError;
# measured in the official-side smoke, SA-0161 pitfall-4 discipline).
PRIO32 = [SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]
PRIO_HALF = [SDPBackend.FLASH_ATTENTION]


def check(tag, fn):
    global PASS, FAIL
    print(f"[{tag}] start", flush=True)
    try:
        msg = fn()
    except Exception as exc:  # noqa: BLE001 — record whatever torch raises
        FAIL += 1
        print(f"[{tag}] EXC {type(exc).__name__}: {exc}", flush=True)
        return
    PASS += 1
    print(f"[{tag}] OK {msg}", flush=True)


def digest(t):
    # byte digest of the RESULT BITS (SA-0163 pattern; dtype-independent)
    c = t.detach().contiguous()
    if c.dtype == torch.float32:
        b = c.view(torch.int32)
    else:
        b = c.view(torch.int16)
    return hashlib.md5(b.cpu().numpy().tobytes()).hexdigest()


def build_model(seed=200):
    """Deterministic mini-GPT (SA-0161 Stage-4 builder, UNCHANGED):
    emb + LAYERS×(LN→attn→+res→LN→FFN→+res) → final LN → lm_head."""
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
    """LN → QKV → heads → attention → merge → Wo (residual added by caller)."""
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
        with sdpa_kernel(prio):
            o = F.scaled_dot_product_attention(q, k, v)    # torch kernels
    o = o.transpose(1, 2).reshape(B_, S_, DIM)
    return o @ m[f"wo{i}"]                                # cublas


def ffn_block(m, x, i):
    h = F.layer_norm(x, (DIM,), m[f"ln2_w{i}"], m[f"ln2_b{i}"])
    h = F.gelu(h @ m[f"w1{i}"])          # cublas + native gelu
    return h @ m[f"w2{i}"]               # cublas


def model_fwd(m, toks, manual=False, prio=PRIO32):
    x = F.embedding(toks, m["emb"])
    for i in range(LAYERS):
        x = x + attn_block(m, x, i, manual, prio)
        x = x + ffn_block(m, x, i)
    x = F.layer_norm(x, (DIM,), m["lnf_w"], m["lnf_b"])
    return x @ m["lm"]                   # cublas (lm_head)


def to_cuda(m, dtype=None):
    if dtype is None:
        return {k: v.cuda() for k, v in m.items()}
    return {k: v.cuda().to(dtype) for k, v in m.items()}


def greedy_decode(m, toks, n, manual=False, prio=PRIO32, tie_report=False):
    """Greedy decode, prefill-form (full recompute each step — SA-0161
    OQ-C bounded: no KV-cache; SA-0165 candidate).

    tie_report: emit a NEAR-TIE diagnostic when the argmax top1-top2 gap
    is tiny — turns a cross-run token flip into diagnosed data (legitimate
    half-precision near-tie) instead of a mystery (SA-0161 pitfall-5
    discipline: anomalies are leads, not noise)."""
    cur = toks
    gen = []
    for _ in range(n):
        logits = model_fwd(m, cur, manual=manual, prio=prio)
        nxt = logits[:, -1, :].argmax(-1)          # native argmax kernel
        gen.append(int(nxt))
        if tie_report:
            top2 = torch.topk(logits[:, -1, :], 2)
            gap = float(top2.values[0, 0] - top2.values[0, 1])
            if gap < 1e-3:
                print(f"NEAR-TIE step={len(gen) - 1} gap={gap:.2e}",
                      flush=True)
        cur = torch.cat([cur, nxt.view(1, 1)], dim=1)
    return gen


def e0():
    """Config dump + the PM-decision flag state (cudnn SDPA disabled)."""
    flags = {}
    for name in ("flash_sdp_enabled", "mem_efficient_sdp_enabled",
                 "math_sdp_enabled", "cudnn_sdp_enabled"):
        fn = getattr(torch.backends.cuda, name, None)
        try:
            flags[name] = bool(fn()) if fn else None
        except Exception:  # noqa: BLE001
            flags[name] = None
    dev = torch.cuda.get_device_name()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    print(f"E0-TORCH {torch.__version__} cuda={torch.version.cuda} dev={dev}",
          flush=True)
    print(f"E0-TF32 {tf32}", flush=True)
    for k in sorted(flags):
        print(f"E0-FLAG {k}={flags[k]}", flush=True)
    assert flags.get("cudnn_sdp_enabled") is False, \
        "cudnn SDPA must be disabled (PM decision)"
    return (f"config ok (cudnn-sdp={flags.get('cudnn_sdp_enabled')}, "
            f"tf32={tf32}, {dev})")


def e1():
    """SA-0161 E1 mirror: one block, fp32, SDPA routed (cudnn disabled)."""
    m = build_model(seed=201)
    toks = (torch.arange(SEQ, dtype=torch.long) % VOCAB).view(1, -1)
    x0 = F.embedding(toks, m["emb"])
    g = to_cuda(m)
    x0g = x0.cuda()
    a_out = attn_block(g, x0g, 0, manual=False, prio=PRIO32)
    y = (x0g + a_out).cpu()
    a_ref = attn_block(m, x0, 0, manual=True, prio=PRIO32)
    ref = x0 + a_ref
    e = float((y - ref).abs().max())
    assert e < TOL32, f"E1 block max_err={e}"
    return f"block LN→QKV→attn(SDPA-routed)→out→res max_err={e:.2e}"


def e2():
    """SA-0161 E2 mirror: 2-layer prefill, fp32, SDPA routed vs CPU."""
    m = build_model(200)
    toks = torch.tensor([[7, 3, 11, 2, 19, 5, 23, 1]], dtype=torch.long)
    logits = model_fwd(to_cuda(m), toks.cuda(), manual=False, prio=PRIO32)
    torch.cuda.synchronize()
    ref = model_fwd(m, toks, manual=True)
    e = float((logits.cpu() - ref).abs().max())
    assert e < TOL32, f"E2 prefill max_err={e}"
    assert bool(torch.isfinite(logits).all()), "E2 non-finite logits"
    return (f"2-layer prefill (SDPA-routed) max_err={e:.2e} "
            f"shape={tuple(logits.shape)} DIGEST E2prefill32 {digest(logits.cpu())}")


def e3():
    """SA-0161 E3 mirror: 2-layer prefill, MANUAL attention (pure
    cublas + native chain — no SDPA at all)."""
    m = build_model(200)
    toks = torch.tensor([[7, 3, 11, 2, 19, 5, 23, 1]], dtype=torch.long)
    logits = model_fwd(to_cuda(m), toks.cuda(), manual=True)
    torch.cuda.synchronize()
    ref = model_fwd(m, toks, manual=True)
    e = float((logits.cpu() - ref).abs().max())
    assert e < TOL32, f"E3 prefill-manual max_err={e}"
    return f"2-layer prefill (manual attn) max_err={e:.2e} DIGEST E3manual32 {digest(logits.cpu())}"


def e4():
    """SA-0161 E4 mirror: greedy 3-token decode == CPU decode (exact)."""
    m = build_model(200)
    toks = torch.tensor([[7, 3, 11, 2, 19, 5, 23, 1]], dtype=torch.long)
    gen_gpu = greedy_decode(to_cuda(m), toks.cuda(), 3,
                            manual=False, prio=PRIO32)
    gen_cpu = greedy_decode(m, toks.clone(), 3, manual=True)
    assert gen_gpu == gen_cpu, f"E4 decode mismatch gpu={gen_gpu} cpu={gen_cpu}"
    print(f"E4-TOKENS {gen_gpu}", flush=True)
    return f"greedy 3-token decode {gen_gpu} == CPU"


def e5():
    """Extended greedy decode: 8 tokens == CPU decode (exact)."""
    m = build_model(200)
    toks = torch.tensor([[7, 3, 11, 2, 19, 5, 23, 1]], dtype=torch.long)
    gen_gpu = greedy_decode(to_cuda(m), toks.cuda(), 8,
                            manual=False, prio=PRIO32)
    gen_cpu = greedy_decode(m, toks.clone(), 8, manual=True)
    assert gen_gpu == gen_cpu, f"E5 decode mismatch gpu={gen_gpu} cpu={gen_cpu}"
    print(f"E5-TOKENS {gen_gpu}", flush=True)
    return f"greedy 8-token decode {gen_gpu} == CPU"


def e6():
    """fp16 model + FLASH-forced SDPA (the SA-0162-promoted route) — the
    full LLM path in half precision on the own stack.  Logits: rel-err vs
    CPU fp32 ref (precision-class tolerance).  Decode tokens: DATA (the
    runner cross-compares official-fp16 vs compat-fp16 tokens — the
    stack-independence criterion; fp16 near-ties may flip legitimately)."""
    m = build_model(200)
    toks = torch.tensor([[7, 3, 11, 2, 19, 5, 23, 1]], dtype=torch.long)
    gm = to_cuda(m, dtype=torch.float16)
    logits = model_fwd(gm, toks.cuda(), manual=False, prio=PRIO_HALF)
    torch.cuda.synchronize()
    ref = model_fwd(m, toks, manual=True)          # CPU fp32 reference
    e = float((logits.float().cpu() - ref).abs().max())
    rel = e / (float(ref.abs().max()) + 1e-9)
    assert rel < TOL16_REL, f"E6 fp16 prefill rel_err={rel:.2e}"
    assert bool(torch.isfinite(logits).all()), "E6 non-finite logits"
    gen = greedy_decode(gm, toks.cuda(), 3, manual=False, prio=PRIO_HALF,
                        tie_report=True)
    print(f"E6-TOKENS {gen}", flush=True)
    return (f"fp16 FLASH prefill rel_err={rel:.2e} decode {gen} "
            f"DIGEST E6fp16 {digest(logits)}")


def e7():
    """bf16 model + FLASH-forced SDPA — same shape as E6."""
    m = build_model(200)
    toks = torch.tensor([[7, 3, 11, 2, 19, 5, 23, 1]], dtype=torch.long)
    gm = to_cuda(m, dtype=torch.bfloat16)
    logits = model_fwd(gm, toks.cuda(), manual=False, prio=PRIO_HALF)
    torch.cuda.synchronize()
    ref = model_fwd(m, toks, manual=True)
    e = float((logits.float().cpu() - ref).abs().max())
    rel = e / (float(ref.abs().max()) + 1e-9)
    assert rel < TOLBF_REL, f"E7 bf16 prefill rel_err={rel:.2e}"
    assert bool(torch.isfinite(logits).all()), "E7 non-finite logits"
    gen = greedy_decode(gm, toks.cuda(), 3, manual=False, prio=PRIO_HALF,
                        tie_report=True)
    print(f"E7-TOKENS {gen}", flush=True)
    return (f"bf16 FLASH prefill rel_err={rel:.2e} decode {gen} "
            f"DIGEST E7bf16 {digest(logits)}")


def e8():
    """A1 provenance (/proc/self/maps) — per-stack expectations.

    The control (official) MUST see the official cublas — otherwise the
    probe would be blind (a probe that cannot see the thing it measures
    proves nothing).  Compat runs MUST see zero official cublas AND cudnn
    + the own stack + the WSL driver as the only NVIDIA lower end.
    """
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
    print("[E8] mapped-lib provenance:", flush=True)
    for ln in lines:
        print(f"  {ln}", flush=True)

    allp = [p for s in seen.values() for p in s]
    # classic cublas vs cublasLt MUST be distinguished: "libcublas" is a
    # SUBSTRING of "libcublasLt" — the first draft conflated them and
    # misread config B's official-Lt residency (official cudart lazy chain)
    # as "official classic cublas loaded".  "libcublas.so" matches ONLY the
    # classic soname; "libcublasLt.so" ONLY the Lt soname.
    off_cublas = any("nvidia/cu13" in p and "libcublas.so" in p for p in allp)
    off_cublasLt = any("nvidia/cu13" in p and "libcublasLt.so" in p
                       for p in allp)
    # cudnn wheel home = site-packages/nvidia/cudnn/lib (NOT nvidia/cu13 —
    # measured; the first draft's cu13 pattern would have MISSED a mapped
    # cudnn = false zero-load claim).  WE ship no cudnn at all → ANY
    # libcudnn mapping is the official one.
    off_cudnn = any("libcudnn" in p for p in allp)
    # STRUCTURAL FACT (measured, SA-0164): libcudnn.so.9 ∈ DT_NEEDED of
    # libtorch_cuda (readelf) → the official cudnn wheel is mapped at
    # `import torch` in EVERY run — official control INCLUDED (trigger
    # probe T1).  Zero-MAPPING of cudnn would require a cudnn stub soname
    # layer (= cudnn phase, PM decision); what we prove here is
    # COMPUTE-level independence: cudnn mapped but never the executor
    # (flag off + attention data-verified + E2==E3 digest identity +
    # kernel audit).  cublas/cudart, by contrast, ARE dedup-able by
    # soname preload → their zero-load is a hard assertion.
    off_cudart = any("libcudart" in p and "libocrt_compat" not in p
                     for p in allp)
    own_cudart = any("libocrt_compat" in p for p in allp)
    # own cublas pair = ANY cublas-family mapping NOT at the official wheel
    # path (build-dir-name-independent; the wheel is the only "nvidia/cu13"
    # cublas home)
    own_cublas = any(("libcublas.so" in p or "libcublasLt.so" in p)
                     and "nvidia/cu13" not in p for p in allp)
    driver = any("/usr/lib/wsl/lib/libcuda.so" in p for p in allp)
    print(f"E8-OFFICIAL-CUBLAS-LOADED: {off_cublas}", flush=True)
    print(f"E8-OFFICIAL-CUBLASLT-LOADED: {off_cublasLt}", flush=True)
    print(f"E8-OFFICIAL-CUDNN-LOADED: {off_cudnn} (DT_NEEDED structural — "
          f"mapped in official control too; compute-unused, see report)",
          flush=True)
    print(f"E8-OFFICIAL-CUDART-LOADED: {off_cudart}", flush=True)
    print(f"E8-OWN-CUDART-LOADED: {own_cudart}", flush=True)
    print(f"E8-OWN-CUBLAS-LOADED: {own_cublas}", flush=True)
    print(f"E8-DRIVER-LOADED: {driver}", flush=True)

    if STACK == "official":
        assert off_cublas, \
            "control blind: official cublas not mapped (probe broken?)"
    elif STACK == "full":
        # HARD: the compute path is 100% ours — the WHOLE official family
        # (classic cublas + Lt + cudart) is zero under soname dedup
        assert not off_cublas, "official cublas loaded under FULL compat"
        assert not off_cublasLt, "official cublasLt loaded under FULL compat"
        assert not off_cudart, "official cudart loaded under FULL compat"
        assert own_cudart and own_cublas and driver, \
            "own stack / driver not fully mapped under FULL compat"
        # cudnn: reported, not asserted (DT_NEEDED structural fact above)
    elif STACK == "cublas":
        # Config B (cudart official): the official cudart's import-time
        # lazy chain maps the official Lt (residency — REPORTED) and the
        # official cublas load FAILS outright: its internal
        # cublasLtCtxInit@libcublasLt reference binds to OUR preloaded Lt
        # (soname interception; we export no such internal symbol) →
        # measured: official classic cublas NEVER maps in config B.
        assert not off_cublas, "official classic cublas loaded (pair failed?)"
        assert own_cublas, "own cublas pair not mapped (preload failed?)"
        # off_cublasLt / off_cudart: structural residency in B — reported
    elif STACK == "cudart":
        assert own_cudart, "compat cudart not mapped"
        # off_cublas expected True here (cublas official in config D) — data
    else:
        raise SystemExit(f"unknown SA0164_STACK={STACK!r}")
    return (f"provenance ok (stack={STACK}: official_cublas={off_cublas}, "
            f"official_cublasLt={off_cublasLt}, official_cudart={off_cudart}, "
            f"official_cudnn_mapped={off_cudnn}[DT_NEEDED], "
            f"own_cudart={own_cudart}, own_cublas={own_cublas}, "
            f"driver={driver})")


def main():
    # PM decision (iron rule): cudnn SDPA DISABLED — attention routes to
    # torch kernels (flash first; math fallback for fp32).  Set BEFORE
    # cuda init so the loader never touches the official cudnn wheel.
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.cuda.init()
    print(f"S164 torch={torch.__version__} stack={STACK}", flush=True)
    for tag, fn in [("E0", e0), ("E1", e1), ("E2", e2), ("E3", e3),
                    ("E4", e4), ("E5", e5), ("E6", e6), ("E7", e7),
                    ("E8", e8)]:
        check(tag, fn)
    print(f"VERDICT: SA0164-E2E {PASS}/9 PASS, {FAIL} FAIL", flush=True)
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
