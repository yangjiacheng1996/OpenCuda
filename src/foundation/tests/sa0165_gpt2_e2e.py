#!/usr/bin/env python3
"""SA-0165 — Stage 1-3: REAL framework model architecture (transformers
GPT-2, random weights) on the OWN full stack + generation chain (KV-cache +
sampling).

Scale-up of SA-0164 (hand-built transformer → real framework model class):
  LD_PRELOAD = compat libcudart + compat libcublas.so.13 + libcublasLt.so.13
  SDPA routed to TORCH kernels — cudnn DISABLED (PM iron rule, SA-0164).
  Model = transformers GPT2LMHeadModel, config-only init (RANDOM weights —
  NO download).  HONESTY LABEL: random weights → outputs are NOT meaningful
  text; this probe validates the ARCHITECTURE + COMPUTE PATH on our stack
  (GPU==CPU data-verified), NOT inference quality.  Real weights = Stage 4 /
  SA-0166.

Runs IDENTICALLY under four stack configs (env SA0165_STACK):
  official (no preload) / cublas (pair only) / cudart (compat cudart only) /
  full (BOTH — THE TARGET; E7 asserts zero official cublas/cudart load)

Checks:
  E0  config dump: versions, model geometry, attn_implementation (expect
      'sdpa' — transformers 5.27 default), cudnn-SDPA flag, RANDOM-WEIGHTS
      honesty banner
  E1  fp32 prefill forward: shape (1,SEQ,VOCAB) + finite + max_err vs CPU
      fp32 reference < TOL32 + DIGEST          [Stage 1 ①]
  E2  route independence: sdpa-routed vs eager attention (same weights,
      GPU) — max_err < TOL32 + DIGESTs        [Stage 1 ⑤ routing data proof]
  E3  KV-cache incremental decode (Stage 2): manual incremental (prefill +
      1-token steps, DynamicCache) tokens == full-recompute greedy (EXACT);
      CPU incremental == GPU incremental; last-step logits incremental vs
      recompute < TOL32; generate(use_cache) tokens == manual incremental
  E4  greedy generation (Stage 3 core, no RNG): generate(do_sample=False)
      == manual full-recompute greedy == CPU generate (EXACT)
  E5  Philox sampling probe (Stage 3): torch.rand/torch.multinomial on
      CUDA (determinism: same seed → same stream) + generate(do_sample=True,
      top_k, top_p) determinism; tokens = DATA (RNG-dependent)
  E6  fp16 + FLASH-class routing: rel-err vs CPU fp32 ref < TOL16_REL +
      3-token greedy (tokens DATA + NEAR-TIE diagnostics)
  E6b bf16 same shape
  E7  A1 provenance (/proc/self/maps): per-stack expectations (SA-0164 E8
      pattern, self-validating control)

Criteria (SA-0161 pitfall-1 / SA-0163 pitfall-9 / SA-0164 §2.5 discipline):
  - fp32: max_err vs CPU fp32 ref < 1e-2 + decode tokens EXACT == CPU;
  - half: precision-class relative tolerance (corruption → rel ≈ 1.0 still
    caught); half/sampled tokens = DATA (runner cross-compares);
  - DIGEST lines = BONUS byte-identity metric (accumulation order differs
    legitimately — SA-0163 OQ-38; reported, never forced).

Determinism: fixed seeds; no pointers/timings in output.
"""
import copy
import hashlib
import os
import sys

import torch
import transformers
from transformers import GPT2Config, GPT2LMHeadModel

PASS = 0
FAIL = 0

# Real GPT-2 vocabulary (architecture fidelity) + small depth/width (speed;
# GPT-2 family scales by config — the MODULE STRUCTURE is the real thing).
VOCAB = 50257
N_POS = 128
N_EMBD = 256
N_LAYER = 4
N_HEAD = 4
SEQ = 16          # prefill length
GEN_N = 8         # decode length
SEED = 165

STACK = os.environ.get("SA0165_STACK", "official")

# SA-0164-calibrated tolerances (random weights → O(1)-scaled activations).
TOL32 = 1e-2
TOL16_REL = 5e-2
TOLBF_REL = 1e-1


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
    # byte digest of the RESULT BITS (SA-0163 pattern)
    c = t.detach().contiguous()
    if c.dtype == torch.float32:
        b = c.view(torch.int32)
    else:
        b = c.view(torch.int16)
    return hashlib.md5(b.cpu().numpy().tobytes()).hexdigest()


def make_cfg():
    return GPT2Config(vocab_size=VOCAB, n_positions=N_POS, n_embd=N_EMBD,
                      n_layer=N_LAYER, n_head=N_HEAD)


def build(seed=SEED):
    """Deterministic random-weights GPT-2 (config-only init — NO download).
    transformers _init_weights draws from the global torch RNG → seeding
    before construction makes weights identical across copies/stacks."""
    torch.manual_seed(seed)
    return GPT2LMHeadModel(make_cfg()).eval()


def make_ids():
    g = torch.Generator().manual_seed(SEED + 1)
    return torch.randint(0, VOCAB, (1, SEQ), generator=g)


def greedy_recompute(model, ids, n):
    """Manual full-recompute greedy (SA-0164 E4 pattern — O(n²), no cache).
    Emits NEAR-TIE diagnostics (argmax top1-top2 gap) so a token flip is
    diagnosed data, not a mystery."""
    cur = ids
    gen = []
    for _ in range(n):
        logits = model(cur).logits[:, -1, :]
        nxt = int(logits.argmax(-1))
        gen.append(nxt)
        top2 = torch.topk(logits, 2)
        gap = float(top2.values[0, 0] - top2.values[0, 1])
        if gap < 1e-3:
            print(f"NEAR-TIE step={len(gen) - 1} gap={gap:.2e}", flush=True)
        cur = torch.cat([cur, cur.new_tensor([[nxt]])], dim=1)
    return gen


def e0():
    """Config dump + the PM-decision flag state + honesty banner."""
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
    cpu = build()
    n_params = sum(p.numel() for p in cpu.parameters())
    tied = (cpu.lm_head.weight is cpu.transformer.wte.weight)
    print(f"E0-TORCH {torch.__version__} cuda={torch.version.cuda} "
          f"TRANSFORMERS {transformers.__version__} dev={dev}", flush=True)
    print(f"E0-MODEL GPT2LMHeadModel vocab={VOCAB} n_layer={N_LAYER} "
          f"n_head={N_HEAD} n_embd={N_EMBD} n_positions={N_POS} "
          f"params={n_params} tied_lm_head={tied}", flush=True)
    print(f"E0-ATTN _attn_implementation="
          f"{cpu.config._attn_implementation!r} (5.27 default)", flush=True)
    print(f"E0-TF32 {tf32}", flush=True)
    for k in sorted(flags):
        print(f"E0-FLAG {k}={flags[k]}", flush=True)
    assert flags.get("cudnn_sdp_enabled") is False, \
        "cudnn SDPA must be disabled (PM decision)"
    print("E0-HONESTY RANDOM-WEIGHTS: outputs are NOT meaningful text — "
          "this run validates the real framework architecture + compute "
          "path on the own stack (GPU==CPU data-verified), NOT inference "
          "quality.  Real weights = Stage 4 / SA-0166.", flush=True)
    return (f"config ok (cudnn-sdp={flags.get('cudnn_sdp_enabled')}, "
            f"attn={cpu.config._attn_implementation}, tf32={tf32}, "
            f"params={n_params})")


def e1():
    """Stage 1 ①: fp32 prefill forward — shape + finite + vs CPU reference."""
    cpu = build()
    ids = make_ids()
    gpu = copy.deepcopy(cpu).cuda()
    with torch.no_grad():
        out = gpu(ids.cuda())
        torch.cuda.synchronize()
        ref = cpu(ids)
    lg = out.logits
    assert lg.shape == (1, SEQ, VOCAB), f"bad shape {tuple(lg.shape)}"
    assert bool(torch.isfinite(lg).all()), "non-finite logits"
    e = float((lg.cpu() - ref.logits).abs().max())
    assert e < TOL32, f"E1 fp32 prefill max_err={e:.3e}"
    return (f"fp32 prefill shape={tuple(lg.shape)} max_err={e:.2e} "
            f"DIGEST E1gpt2fp32 {digest(lg.cpu())}")


def e2():
    """Stage 1 ⑤ routing data proof: sdpa-routed vs eager attention (same
    weights, same device) — two attention implementations of the SAME model
    must agree within fp32 accumulation-order tolerance (SA-0164 E2==E3
    pattern at real-framework level)."""
    cpu = build()
    ids = make_ids()
    gpu_sdpa = copy.deepcopy(cpu).cuda()
    assert gpu_sdpa.config._attn_implementation == "sdpa", \
        "expected transformers 5.27 sdpa default"
    gpu_eager = copy.deepcopy(cpu).cuda()
    gpu_eager.config._attn_implementation = "eager"
    with torch.no_grad():
        a = gpu_sdpa(ids.cuda()).logits
        b = gpu_eager(ids.cuda()).logits
        torch.cuda.synchronize()
    e = float((a - b).abs().max())
    assert e < TOL32, f"E2 sdpa-vs-eager max_err={e:.3e}"
    same = digest(a.cpu()) == digest(b.cpu())
    return (f"sdpa-vs-eager (GPU) max_err={e:.2e} "
            f"digest-identical={same} "
            f"DIGEST E2sdpa {digest(a.cpu())} DIGEST E2eager {digest(b.cpu())}")


def e3():
    """Stage 2: KV-cache incremental decoding (O(n²)→O(n) generation).

    (a) manual incremental (prefill + 1-token steps through DynamicCache)
        tokens == manual full-recompute greedy tokens (EXACT);
    (b) CPU incremental == GPU incremental (cache path cross-device);
    (c) last-step logits: incremental vs full-recompute < TOL32 (single-token
        GEMM shape vs prefill shape — accumulation order, tolerance layer);
    (d) generate(use_cache=True) tokens == manual incremental tokens
        (the framework's own cache path agrees with the manual one)."""
    cpu = build()
    ids = make_ids()
    gpu = copy.deepcopy(cpu).cuda()
    with torch.no_grad():
        # reference: full-recompute greedy
        toks_full_gpu = greedy_recompute(gpu, ids.cuda(), GEN_N)
        toks_full_cpu = greedy_recompute(cpu, ids, GEN_N)
        assert toks_full_gpu == toks_full_cpu, \
            f"recompute cross-device mismatch gpu={toks_full_gpu} cpu={toks_full_cpu}"

        # (a) manual incremental with DynamicCache (5.27: forward(cache=...);
        #     output.past_key_values returns the cache — measured in probe 2)
        cur = ids.cuda()
        out = gpu(cur)                      # prefill
        cache = out.past_key_values
        toks_inc = [int(out.logits[:, -1, :].argmax(-1))]
        last_inc_logits = out.logits[:, -1, :].clone()
        for _ in range(GEN_N - 1):
            step = torch.tensor([[toks_inc[-1]]], device="cuda")
            out = gpu(step, cache=cache)    # in-place cache update (probe 2 Q4)
            toks_inc.append(int(out.logits[:, -1, :].argmax(-1)))
            last_inc_logits = out.logits[:, -1, :].clone()
        assert toks_inc == toks_full_gpu, \
            f"KV-cache mismatch inc={toks_inc} full={toks_full_gpu}"
        cache_len = cache.get_seq_length()

        # (b) CPU incremental (cache path on CPU torch)
        out_c = cpu(ids)
        cache_c = out_c.past_key_values
        toks_inc_cpu = [int(out_c.logits[:, -1, :].argmax(-1))]
        for _ in range(GEN_N - 1):
            step = torch.tensor([[toks_inc_cpu[-1]]])
            out_c = cpu(step, cache=cache_c)
            toks_inc_cpu.append(int(out_c.logits[:, -1, :].argmax(-1)))
        assert toks_inc_cpu == toks_inc, \
            f"cache cross-device mismatch cpu={toks_inc_cpu} gpu={toks_inc}"

        # (c) logit-level: recompute the SAME prefix, compare last logits
        prefix = torch.cat([ids.cuda()] +
                           [torch.tensor([[t]], device="cuda")
                            for t in toks_inc[:-1]],
                           dim=1)
        ref_logits = gpu(prefix).logits[:, -1, :]
        e_logit = float((last_inc_logits - ref_logits).abs().max())
        assert e_logit < TOL32, f"incremental-vs-recompute logit err={e_logit:.3e}"

        # (d) generate() (framework cache path) == manual incremental
        g = gpu.generate(ids.cuda(), max_new_tokens=GEN_N, do_sample=False,
                         pad_token_id=0)
        toks_gen = [int(t) for t in g[0, SEQ:]]
        assert toks_gen == toks_inc, \
            f"generate-vs-manual mismatch gen={toks_gen} inc={toks_inc}"
        assert g.shape == (1, SEQ + GEN_N), f"bad gen shape {tuple(g.shape)}"
    print(f"E3-TOKENS {toks_inc}", flush=True)
    return (f"KV-cache incremental == recompute == CPU ({GEN_N} tokens, "
            f"cache_seq={cache_len}); logit max_err={e_logit:.2e}; "
            f"generate==manual")


def e4():
    """Stage 3 core: greedy generation (argmax — NO RNG) — must run.

    generate(do_sample=False) == manual full-recompute greedy == CPU
    generate (EXACT — fp32; near-tie diagnostics above)."""
    cpu = build()
    ids = make_ids()
    gpu = copy.deepcopy(cpu).cuda()
    with torch.no_grad():
        g_gpu = gpu.generate(ids.cuda(), max_new_tokens=GEN_N,
                             do_sample=False, pad_token_id=0)
        g_cpu = cpu.generate(ids, max_new_tokens=GEN_N, do_sample=False,
                             pad_token_id=0)
        toks_manual = greedy_recompute(gpu, ids.cuda(), GEN_N)
    t_gpu = [int(t) for t in g_gpu[0, SEQ:]]
    t_cpu = [int(t) for t in g_cpu[0, SEQ:]]
    assert t_gpu == t_cpu, f"generate cross-device mismatch {t_gpu} vs {t_cpu}"
    assert t_gpu == toks_manual, \
        f"generate-vs-manual mismatch {t_gpu} vs {toks_manual}"
    assert g_gpu.shape == (1, SEQ + GEN_N), f"bad shape {tuple(g_gpu.shape)}"
    print(f"E4-TOKENS {t_gpu}", flush=True)
    return f"greedy generate == manual == CPU ({GEN_N} tokens) exact"


def e5():
    """Stage 3: Philox sampling probe (OQ-32 candidate touch-point).

    (a) RNG primitives on CUDA (torch.rand / torch.multinomial) — run +
        determinism (same seed → same stream);
    (b) generate(do_sample=True, top_k, top_p) — determinism (same seed →
        same tokens); tokens = DATA (RNG-dependent; the runner records them,
        cross-stack comparison is diagnostic not a hard gate).
    Gate evidence (OQ-32 symbol/global family) = the battery's gate-trace
    pass over this same script (OCRT_COMPAT_GATE_TRACE=1)."""
    cpu = build()
    ids = make_ids()
    gpu = copy.deepcopy(cpu).cuda()
    # (a) RNG primitives (multinomial with 2-D probs → 2-D output: flatten)
    torch.manual_seed(SEED + 100)
    r1 = torch.rand(2048, device="cuda")
    m1 = torch.multinomial(
        torch.softmax(torch.randn(1, 2000, device="cuda"), dim=-1),
        num_samples=16, replacement=True).view(-1)
    torch.manual_seed(SEED + 100)
    r2 = torch.rand(2048, device="cuda")
    m2 = torch.multinomial(
        torch.softmax(torch.randn(1, 2000, device="cuda"), dim=-1),
        num_samples=16, replacement=True).view(-1)
    assert torch.equal(r1, r2), "torch.rand not deterministic under seed"
    assert torch.equal(m1, m2), "torch.multinomial not deterministic under seed"
    rsum = float(r1.sum())
    # (b) sampling generation — determinism
    with torch.no_grad():
        torch.manual_seed(SEED + 200)
        g1 = gpu.generate(ids.cuda(), max_new_tokens=GEN_N, do_sample=True,
                          top_k=10, top_p=0.95, pad_token_id=0)
        torch.manual_seed(SEED + 200)
        g2 = gpu.generate(ids.cuda(), max_new_tokens=GEN_N, do_sample=True,
                          top_k=10, top_p=0.95, pad_token_id=0)
    t1 = [int(t) for t in g1[0, SEQ:]]
    t2 = [int(t) for t in g2[0, SEQ:]]
    assert t1 == t2, f"sampled generate not deterministic {t1} vs {t2}"
    print(f"E5-SAMPLE-TOKENS {t1} (DATA — RNG-dependent)", flush=True)
    print(f"E5-RNG rand_sum={rsum:.6f} multinomial16={[int(x) for x in m1[:8]]}",
          flush=True)
    return (f"Philox probe: rand/multinomial deterministic; "
            f"sampled generate deterministic ({GEN_N} tokens, DATA)")


def e6():
    """fp16 model on GPU (torch picks the best non-cudnn SDPA kernel —
    flash-class for half precision, SA-0162-promoted route): rel-err vs CPU
    fp32 reference (precision-class tolerance) + 3-token greedy (tokens
    DATA + NEAR-TIE diagnostics)."""
    cpu = build()
    ids = make_ids()
    gpu = copy.deepcopy(cpu).cuda().half()
    with torch.no_grad():
        lg = gpu(ids.cuda()).logits
        torch.cuda.synchronize()
        ref = cpu(ids).logits                    # CPU fp32 reference
    e = float((lg.float().cpu() - ref).abs().max())
    rel = e / (float(ref.abs().max()) + 1e-9)
    assert rel < TOL16_REL, f"E6 fp16 rel_err={rel:.2e}"
    assert bool(torch.isfinite(lg).all()), "E6 non-finite logits"
    with torch.no_grad():
        gen = greedy_recompute(gpu, ids.cuda(), 3)
    print(f"E6-TOKENS {gen}", flush=True)
    return (f"fp16 prefill rel_err={rel:.2e} decode {gen} "
            f"DIGEST E6fp16 {digest(lg)}")


def e6b():
    """bf16 model — same shape as E6 (wider tolerance class)."""
    cpu = build()
    ids = make_ids()
    gpu = copy.deepcopy(cpu).cuda().to(torch.bfloat16)
    with torch.no_grad():
        lg = gpu(ids.cuda()).logits
        torch.cuda.synchronize()
        ref = cpu(ids).logits
    e = float((lg.float().cpu() - ref).abs().max())
    rel = e / (float(ref.abs().max()) + 1e-9)
    assert rel < TOLBF_REL, f"E6b bf16 rel_err={rel:.2e}"
    assert bool(torch.isfinite(lg).all()), "E6b non-finite logits"
    with torch.no_grad():
        gen = greedy_recompute(gpu, ids.cuda(), 3)
    print(f"E6B-TOKENS {gen}", flush=True)
    return (f"bf16 prefill rel_err={rel:.2e} decode {gen} "
            f"DIGEST E6bbf16 {digest(lg)}")


def e7():
    """A1 provenance (/proc/self/maps) — SA-0164 E8 pattern (self-validating
    control; classic/Lt split; cudnn = DT_NEEDED structural fact — reported,
    not asserted; cublas/cudart = dedup-able → hard zero under FULL)."""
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
    print("[E7] mapped-lib provenance:", flush=True)
    for key in sorted(seen):
        for p in sorted(seen[key]):
            print(f"  {key} -> {p}", flush=True)
    allp = [p for s in seen.values() for p in s]
    off_cublas = any("nvidia/cu13" in p and "libcublas.so" in p for p in allp)
    off_cublasLt = any("nvidia/cu13" in p and "libcublasLt.so" in p
                       for p in allp)
    off_cudnn = any("libcudnn" in p for p in allp)
    off_cudart = any("libcudart" in p and "libocrt_compat" not in p
                     for p in allp)
    own_cudart = any("libocrt_compat" in p for p in allp)
    own_cublas = any(("libcublas.so" in p or "libcublasLt.so" in p)
                     and "nvidia/cu13" not in p for p in allp)
    driver = any("/usr/lib/wsl/lib/libcuda.so" in p for p in allp)
    print(f"E7-OFFICIAL-CUBLAS-LOADED: {off_cublas}", flush=True)
    print(f"E7-OFFICIAL-CUBLASLT-LOADED: {off_cublasLt}", flush=True)
    print(f"E7-OFFICIAL-CUDNN-LOADED: {off_cudnn} (DT_NEEDED structural — "
          f"mapped in official control too; compute-unused, see report)",
          flush=True)
    print(f"E7-OFFICIAL-CUDART-LOADED: {off_cudart}", flush=True)
    print(f"E7-OWN-CUDART-LOADED: {own_cudart}", flush=True)
    print(f"E7-OWN-CUBLAS-LOADED: {own_cublas}", flush=True)
    print(f"E7-DRIVER-LOADED: {driver}", flush=True)
    if STACK == "official":
        assert off_cublas, \
            "control blind: official cublas not mapped (probe broken?)"
    elif STACK == "full":
        assert not off_cublas, "official cublas loaded under FULL compat"
        assert not off_cublasLt, "official cublasLt loaded under FULL compat"
        assert not off_cudart, "official cudart loaded under FULL compat"
        assert own_cudart and own_cublas and driver, \
            "own stack / driver not fully mapped under FULL compat"
    elif STACK == "cublas":
        assert not off_cublas, "official classic cublas loaded (pair failed?)"
        assert own_cublas, "own cublas pair not mapped (preload failed?)"
    elif STACK == "cudart":
        assert own_cudart, "compat cudart not mapped"
    else:
        raise SystemExit(f"unknown SA0165_STACK={STACK!r}")
    return (f"provenance ok (stack={STACK}: official_cublas={off_cublas}, "
            f"official_cublasLt={off_cublasLt}, official_cudart={off_cudart}, "
            f"official_cudnn_mapped={off_cudnn}[DT_NEEDED], "
            f"own_cudart={own_cudart}, own_cublas={own_cublas}, "
            f"driver={driver})")


def main():
    # PM decision (iron rule, SA-0164): cudnn SDPA DISABLED — attention
    # routes to torch kernels.  Set BEFORE cuda init.
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.cuda.init()
    print(f"S165 torch={torch.__version__} transformers="
          f"{transformers.__version__} stack={STACK}", flush=True)
    for tag, fn in [("E0", e0), ("E1", e1), ("E2", e2), ("E3", e3),
                    ("E4", e4), ("E5", e5), ("E6", e6), ("E6B", e6b),
                    ("E7", e7)]:
        check(tag, fn)
    print(f"VERDICT: SA0165-E2E {PASS}/9 PASS, {FAIL} FAIL", flush=True)
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
