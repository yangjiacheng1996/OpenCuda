#!/usr/bin/env python3
"""SA-0166 — Stage 2: Qwen3.5-2B scale-up probe on the own full stack.

Qwen3.5-2B facts established by probe-first (SA-0166 micro-probes, all
read-only / black-box — no official implementation observed):
  - architecture: Qwen3_5ForConditionalGeneration — hybrid layers
    (linear_attention gated-delta-rule x18 + full_attention RoPE/SDPA x6),
    MTP head weights + vision tower weights IN the shard;
  - linear attention = transformers 5.27 PURE-TORCH path (fla NOT installed
    -> use_kernel_func_from_hub_with_fallback falls back; hub kernels not
    requested);
  - chunked prefill (seq_len>1 OR fresh-cache state read) calls
    torch.linalg.solve_triangular -> torch dlopens libcusolver.so.12 ->
    cusolver references 132 cublas symbols; our compat satisfies 28, LACKS
    104 -> dlopen EXC under FULL compat (micro-probe full_solve: official
    PASS / compat EXC).  RECORDED = SA-0167 input (cusolver coexistence
    surface);
  - decode path (seq_len==1 WITH recurrent state) + depthwise conv1d
    (aten native conv_depthwise2d_forward_kernel_generic — NOT cudnn,
    verified 4-config) need NO cusolver;
  - recurrent prefill workaround: pre-init each linear layer's cache state
    to ZEROS via the framework's OWN lazy_initialization + the same
    has_previous_state flag update_conv_state sets on first call.
    Equivalence: the chunked path itself starts from
    torch.zeros(recurrent_state_shape, fp32) when initial_state=None —
    identical initial condition, recurrent implementation instead of
    chunked (fp32 both; op-order-only difference);
  - weights: shard 4.236 GiB = language_model + visual + mtp (stats mode
    gives the exact split); text-only load excludes visual+mtp.

Modes (one per process; runner picks; GPU runs serial, idle-checked):
  stats      : weight-budget breakdown from the shard header (CPU only)
  full-load  : Qwen3_5ForConditionalGeneration bf16 -> .cuda(): record FITS
               or OOM (exact message + memory stats) — honest boundary data
               either way; exit 0 with verdict line.
  text-load  : Qwen3_5ForCausalLM (meta init) + remapped language-only
               weights (model.language_model.* -> model.*; visual/mtp
               skipped; lm_head tied) + bit-equality verification against
               the raw shard + .cuda() (FITS/OOM verdict).
  infer      : --which full|text  --prefill chunked|recurrent [--audit]
               chunked = native generate() (canonical; cusolver needed on
               GPU — expected FAIL under FULL compat, recorded);
               recurrent = manual token-by-token prefill (DynamicCache +
               zero-state pre-init) + manual greedy decode (SA-0165 R3
               pattern).  Prints tokens + decoded text + digests +
               NEAR-TIE + A1 maps (--audit = profiler kernel capture).
  cpu        : CPU fp32 oracle (text-only, native chunked generate —
               LAPACK solve works on CPU).

NO downloads (local_files_only; weights on disk, read-only). venv read-only.
"""
import argparse
import gc
import hashlib
import os
import sys

import torch
import transformers

MODEL_DIR = os.environ.get(
    "SA0166_MODEL", "/home/lucy/phase23/models/Qwen3.5-2B")
STACK = os.environ.get("SA0166_STACK", "official")
SHARD = os.path.join(MODEL_DIR,
                     "model.safetensors-00001-of-00001.safetensors")

PROMPTS = [
    "The capital of France is",
    "1 + 1 =",
]
GEN_N = 8           # generated tokens per prompt


def log(*a):
    print(*a, flush=True)


def digest(t):
    c = t.detach().contiguous()
    if c.dtype == torch.float32:
        b = c.view(torch.int32)
    else:
        b = c.view(torch.int16)
    return hashlib.md5(b.cpu().numpy().tobytes()).hexdigest()


def mem_report(tag):
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        log(f"MEM[{tag}] reserved={torch.cuda.memory_reserved()/2**20:.1f}MiB "
            f"allocated={torch.cuda.memory_allocated()/2**20:.1f}MiB "
            f"max_allocated={torch.cuda.max_memory_allocated()/2**20:.1f}MiB "
            f"device_free={free/2**20:.1f}MiB "
            f"device_total={total/2**20:.1f}MiB")


# ---------------------------------------------------------------- stats ----
def mode_stats():
    import json
    import struct
    with open(SHARD, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    es = {"F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "U8": 1}

    def nbytes(v):
        nel = 1
        for s in v["shape"]:
            nel *= s
        return nel * es[v["dtype"]]

    groups = {"language_model": 0, "visual": 0, "mtp": 0, "other": 0}
    for k, v in header.items():
        if k.startswith("model.language_model."):
            groups["language_model"] += nbytes(v)
        elif k.startswith("model.visual."):
            groups["visual"] += nbytes(v)
        elif k.startswith("mtp."):
            groups["mtp"] += nbytes(v)
        else:
            groups["other"] += nbytes(v)
    tot = sum(groups.values())
    log("WEIGHT-BUDGET (from shard header):")
    for g, b in groups.items():
        log(f"  {g}: {b/2**30:.3f} GiB ({100*b/tot:.1f}%)")
    log(f"  TOTAL: {tot/2**30:.3f} GiB")
    log("STATS-DONE")
    return 0


# ------------------------------------------------------------- loaders ----
def _text_config():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    cfg = Qwen3_5Config.from_pretrained(MODEL_DIR, local_files_only=True)
    return cfg, cfg.text_config


def _load_text_state_dict():
    """Meta-built Qwen3_5ForCausalLM + remapped language-only weights.
    Returns (model_on_cpu, sd) — caller decides dtype/device placement."""
    from transformers import Qwen3_5ForCausalLM
    from safetensors.torch import load_file
    cfg, text_cfg = _text_config()
    log(f"TEXT-LOAD config: model_type={text_cfg.model_type} "
        f"layers={text_cfg.num_hidden_layers} hidden={text_cfg.hidden_size} "
        f"vocab={text_cfg.vocab_size} head_dim={text_cfg.head_dim} "
        f"kv_heads={text_cfg.num_key_value_heads} "
        f"layer_types={sorted(set(text_cfg.layer_types))} "
        f"linear x{text_cfg.layer_types.count('linear_attention')} "
        f"full x{text_cfg.layer_types.count('full_attention')}")
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(text_cfg)
    n_meta = sum(p.numel() for p in model.parameters())
    log(f"TEXT-LOAD meta-built params={n_meta/1e9:.3f}B")

    sd = load_file(SHARD)          # full shard into RAM — transient
    remapped = {}
    skipped = {"visual": 0, "mtp": 0, "other": 0}
    for k, v in sd.items():
        if k.startswith("model.language_model."):
            remapped["model." + k[len("model.language_model."):]] = v
        elif k.startswith("model.visual."):
            skipped["visual"] += 1
        elif k.startswith("mtp."):
            skipped["mtp"] += 1
        else:
            skipped["other"] += 1
    log(f"TEXT-LOAD remap: language tensors={len(remapped)} "
        f"skipped={skipped}")
    missing, unexpected = model.load_state_dict(remapped, strict=False,
                                                assign=True)
    miss_real = [m for m in missing if "lm_head" not in m]
    log(f"TEXT-LOAD state_dict: missing={len(missing)} "
        f"(non-lm_head missing={len(miss_real)}) unexpected={len(unexpected)}")
    if miss_real:
        log(f"TEXT-LOAD FATAL missing keys sample: {miss_real[:8]}")
        return None, None
    if unexpected:
        log(f"TEXT-LOAD WARNING unexpected keys sample: {unexpected[:8]}")

    # --- verification against raw shard (calibration — SA-0164 pitfall 2
    # discipline: the probe must SEE a known-good mapping) ---
    import random
    random.seed(0)
    params = dict(model.named_parameters())
    sample = random.sample(sorted(remapped), 8)
    ok = True
    for mk in sample:
        ck = "model.language_model." + mk[len("model."):]
        ours, raw = params[mk], sd[ck]
        same = torch.equal(ours.cpu(), raw.cpu()) and ours.dtype == raw.dtype
        ok = ok and same
        log(f"TEXT-LOAD verify {ck}: bit-equal={same} dtype={raw.dtype}")
    if not ok:
        log("TEXT-LOAD FATAL verification failed")
        return None, None

    # --- materialize config-derived buffers (persistent=False -> NOT in the
    # checkpoint -> still on meta after the meta-build; e.g. rotary inv_freq).
    # Method: re-create the owning module OUTSIDE the meta context — same
    # class + same config -> the framework's own computation, bit-faithful.
    meta_bufs = [(n, tuple(b.shape)) for n, b in model.named_buffers()
                 if b.is_meta]
    if meta_bufs:
        log(f"TEXT-LOAD meta buffers to materialize: {meta_bufs}")
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5TextRotaryEmbedding)
        model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg)
        left = [n for n, b in model.named_buffers() if b.is_meta]
        if left:
            log(f"TEXT-LOAD FATAL remaining meta buffers: {left}")
            return None, None
        log("TEXT-LOAD meta buffers materialized (rotary re-created)")

    # --- re-establish the tied weight broken by the meta-build + assign
    # sequence: the tie was made during __init__ (meta embed); assign replaced
    # model.embed_tokens.weight with a REAL tensor, leaving lm_head.weight on
    # the stale meta object.  Re-bind (standard tying semantics: lm_head
    # aliases embed_tokens — checkpoint has tie_word_embeddings=True and no
    # lm_head key).
    model.lm_head.weight = model.model.embed_tokens.weight
    assert model.lm_head.weight is model.model.embed_tokens.weight
    log("TEXT-LOAD re-tied lm_head.weight <- model.embed_tokens.weight")
    meta_params = [n for n, p in model.named_parameters() if p.is_meta]
    meta_bufs_left = [n for n, b in model.named_buffers() if b.is_meta]
    if meta_params or meta_bufs_left:
        log(f"TEXT-LOAD FATAL meta tensors remain: params={meta_params} "
            f"buffers={meta_bufs_left}")
        return None, None
    return model, sd


def load_text_model_bf16_cuda():
    model, sd = _load_text_state_dict()
    if model is None:
        return None
    model = model.to(torch.bfloat16)   # dtype profile == from_pretrained(bf16)
    del sd
    gc.collect()
    mem_report("pre-cuda")
    try:
        model = model.cuda().eval()
    except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
        msg = str(e).replace("\n", " ")[:600]
        if "out of memory" in msg.lower():
            log(f"TEXT-LOAD-VERDICT OOM: {msg}")
            mem_report("oom")
            return "OOM"
        log(f"TEXT-LOAD-VERDICT LOAD-FAIL: {msg}")   # honest: NOT an OOM
        return None
    mem_report("post-cuda")
    n_gpu = sum(p.numel() for p in model.parameters())
    log(f"TEXT-LOAD-VERDICT FITS params_on_gpu={n_gpu/1e9:.3f}B "
        f"dtype={next(model.parameters()).dtype}")
    return model


def load_full_model_bf16_cuda():
    """Qwen3_5ForConditionalGeneration exactly as the checkpoint declares it
    (vision tower + language + tied lm_head; mtp = unexpected-ignored).
    Records FITS or OOM honestly."""
    from transformers import AutoModelForImageTextToText
    mem_report("pre-load")
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_DIR, dtype=torch.bfloat16, local_files_only=True)
    except (RuntimeError, ValueError, OSError) as e:
        log(f"FULL-LOAD-VERDICT LOAD-FAIL: {type(e).__name__}: "
            f"{str(e)[:500]}".replace("\n", " "))
        return "FAIL"
    mem_report("post-cpu-load")
    try:
        model = model.cuda().eval()
    except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
        msg = str(e).replace("\n", " ")[:600]
        if "out of memory" in msg.lower():
            log(f"FULL-LOAD-VERDICT OOM: {msg}")
            mem_report("oom")
            return "OOM"
        log(f"FULL-LOAD-VERDICT LOAD-FAIL: {msg}")   # honest: NOT an OOM
        return "FAIL"
    mem_report("post-cuda")
    log("FULL-LOAD-VERDICT FITS")
    return model


# ----------------------------------------------------------- inference ----
def recurrent_preinit(cache, model):
    """Zero-state pre-init for the linear-attention layers so that step-0
    (seq_len==1) takes the RECURRENT path instead of the chunked path
    (which needs solve_triangular -> cusolver; blocked under FULL compat).

    Method (framework's own APIs — cache_utils.py, read-only inspected):
      layer.lazy_initialization(recurrent_states=zeros, state_idx=0)
        -> allocates zeros_like(state), is_recurrent_states_initialized=True
      layer.has_previous_state[0] = True
        -> the same flag update_conv_state sets on the first conv update;
           gates get_recurrent_state (None => chunked path).
    Equivalence: torch_chunk_gated_delta_rule with initial_state=None starts
    from torch.zeros((B, num_v_heads, k_head_dim, v_head_dim), fp32) — the
    pre-init reproduces that exact initial condition; the recurrent
    implementation then advances it token-by-token (fp32, op-order-only
    difference vs the chunked UT-transform).
    """
    la0 = model.model.layers[0].linear_attn
    num_v = la0.value_dim // la0.head_v_dim
    state_shape = (1, num_v, la0.head_k_dim, la0.head_v_dim)
    log(f"PREINIT recurrent-state shape={state_shape} fp32 cuda "
        f"(head_k_dim={la0.head_k_dim} head_v_dim={la0.head_v_dim} "
        f"key_dim={la0.key_dim} value_dim={la0.value_dim})")
    zeros = torch.zeros(state_shape, dtype=torch.float32, device="cuda")
    n_pre = 0
    for li, ltype in enumerate(model.config.layer_types):
        if ltype == "linear_attention":
            layer = cache.layers[li]
            layer.lazy_initialization(recurrent_states=zeros, state_idx=0)
            layer.has_previous_state[0] = True
            n_pre += 1
    log(f"PREINIT done: {n_pre} linear layers pre-initialized "
        f"(zero recurrent state == chunked-path initial condition)")


def infer_recurrent(model, tok, audit=False):
    """Manual token-by-token prefill (DynamicCache + zero-state pre-init)
    + manual greedy decode (== SA-0165 R3 pattern; no generate())."""
    from transformers.cache_utils import DynamicCache
    results = []
    for pi, prompt in enumerate(PROMPTS):
        enc = tok(prompt, return_tensors="pt")
        ids = enc["input_ids"].cuda()
        seq = ids.shape[1]
        cache = DynamicCache(config=model.config)
        recurrent_preinit(cache, model)
        with torch.no_grad():
            lg = None
            for i in range(seq):
                out = model(ids[:, i:i + 1], cache=cache, use_cache=True)
                lg = out.logits[:, -1, :]
                if i == 0:
                    assert bool(torch.isfinite(lg).all()), "R1 non-finite"
            assert lg is not None and bool(torch.isfinite(lg).all())
            log(f"R1-P{pi} prefill(recurrent,{seq}-step) "
                f"shape=(1,{lg.shape[-1]}) finite=True "
                f"DIGEST R1P{pi} {digest(lg)}")
            top2 = torch.topk(lg, 2)
            gap0 = float(top2.values[0, 0] - top2.values[0, 1])
            if gap0 < 1e-2:
                log(f"NEAR-TIE P{pi} prefill gap={gap0:.2e}")
            # first generated token comes from the prefill's last logits
            toks = [int(lg.argmax(-1))]
            step = torch.tensor([toks], dtype=torch.long, device="cuda")
            for t in range(1, GEN_N):
                if audit:
                    from torch.profiler import ProfilerActivity, profile
                    with profile(activities=[ProfilerActivity.CPU,
                                             ProfilerActivity.CUDA]) as prof:
                        out = model(step, cache=cache, use_cache=True)
                        torch.cuda.synchronize()
                    aten, devk = set(), set()
                    for ev in prof.events():
                        nm = ev.name if hasattr(ev, "name") else str(ev)
                        if not nm:
                            continue
                        if nm.startswith(("aten::", "prims::")):
                            aten.add(nm)
                        elif nm.startswith(("cuda", "Activity", "USDT",
                                            "Memcpy", "Memset", "[", "geko")):
                            continue
                        else:
                            devk.add(nm)
                    log(f"AUDIT-DECODE-P{pi}-step{t} "
                        f"aten_ops={len(aten)} device_kernels={len(devk)}")
                    for nm in sorted(devk):
                        log(f"   DEVK {nm[:150]}")
                else:
                    out = model(step, cache=cache, use_cache=True)
                lg = out.logits[:, -1, :]
                top2 = torch.topk(lg, 2)
                gap = float(top2.values[0, 0] - top2.values[0, 1])
                if gap < 1e-2:
                    log(f"NEAR-TIE P{pi} step={t} gap={gap:.2e}")
                nxt = int(lg.argmax(-1))
                toks.append(nxt)
                step = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
        text = tok.decode(toks)
        log(f"R2-P{pi}-TOKENS {toks}")
        log(f"R2-P{pi}-TEXT {text!r}")
        results.append(toks)
    return results


def infer_chunked(model, tok):
    """Native generate() (canonical: chunked prefill via solve_triangular on
    GPU + recurrent decode).  Under FULL compat the chunked path is expected
    to hit the cusolver coexistence gap (solve_triangular -> dlopen
    libcusolver -> undefined cublas symbol on our surface) — recorded as a
    verdict line, not a crash (boundary data)."""
    results = []
    for pi, prompt in enumerate(PROMPTS):
        enc = tok(prompt, return_tensors="pt")
        ids = enc["input_ids"].cuda()
        try:
            with torch.no_grad():
                out = model(ids)
                lg = out.logits
                assert lg.dim() == 3 and lg.shape[0] == 1, \
                    f"R1 bad shape {tuple(lg.shape)}"
                assert bool(torch.isfinite(lg).all()), "R1 non-finite logits"
                log(f"R1-P{pi} prefill(chunked) shape={tuple(lg.shape)} "
                    f"finite=True DIGEST R1P{pi} {digest(lg)}")
            g = model.generate(ids, max_new_tokens=GEN_N, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        except (RuntimeError, ValueError, torch.cuda.OutOfMemoryError) as e:
            msg = str(e).replace("\n", " ")[:400]
            log(f"CHUNKED-VERDICT P{pi} BLOCKED: {type(e).__name__}: {msg}")
            return None
        toks = [int(t) for t in g[0, ids.shape[1]:]]
        text = tok.decode(toks)
        log(f"R2-P{pi}-TOKENS {toks}")
        log(f"R2-P{pi}-TEXT {text!r}")
        results.append(toks)
    return results


def e_maps():
    """A1 provenance (SA-0165 R4 pattern)."""
    keys = ("libcublas", "libcudnn", "libcudart", "libcuda.so",
            "libocrt_compat", "libcusolver", "libcusparse")
    seen = set()
    with open("/proc/self/maps") as fh:
        for line in fh:
            path = line.rsplit(" ", 1)[-1].strip()
            if path.startswith("/"):
                for key in keys:
                    if key in path:
                        seen.add(path)
    allp = sorted(seen)
    for p in allp:
        log(f"  R4-mapped {p}")
    off_cublas = any("nvidia/cu13" in p and "libcublas.so" in p for p in allp)
    off_cublasLt = any("nvidia/cu13" in p and "libcublasLt.so" in p
                       for p in allp)
    off_cudart = any("libcudart" in p and "libocrt_compat" not in p
                     for p in allp)
    own_cudart = any("libocrt_compat" in p for p in allp)
    own_cublas = any(("libcublas.so" in p or "libcublasLt.so" in p)
                     and "nvidia/cu13" not in p for p in allp)
    driver = any("/usr/lib/wsl/lib/libcuda.so" in p for p in allp)
    cusolver = any("libcusolver" in p for p in allp)
    log(f"R4-OFFICIAL-CUBLAS-LOADED: {off_cublas}")
    log(f"R4-OFFICIAL-CUBLASLT-LOADED: {off_cublasLt}")
    log(f"R4-OFFICIAL-CUDART-LOADED: {off_cudart}")
    log(f"R4-OWN-CUDART-LOADED: {own_cudart}")
    log(f"R4-OWN-CUBLAS-LOADED: {own_cublas}")
    log(f"R4-DRIVER-LOADED: {driver}")
    log(f"R4-CUSOLVER-MAPPED: {cusolver}")
    if STACK == "official":
        assert off_cublas, "control blind: official cublas not mapped"
    elif STACK == "full":
        assert not off_cublas and not off_cublasLt and not off_cudart, \
            "official cublas family/cudart loaded under FULL compat"
        assert own_cudart and own_cublas and driver, \
            "own stack/driver not fully mapped under FULL compat"
    return "maps ok"


def infer_chunked_cpu(model, tok):
    results = []
    for pi, prompt in enumerate(PROMPTS):
        enc = tok(prompt, return_tensors="pt")
        ids = enc["input_ids"]
        with torch.no_grad():
            out = model(ids)
            lg = out.logits
            assert lg.dim() == 3 and lg.shape[0] == 1
            assert bool(torch.isfinite(lg).all())
            log(f"R1-P{pi} prefill(cpu-chunked) shape={tuple(lg.shape)} "
                f"finite=True DIGEST R1P{pi} {digest(lg)}")
        g = model.generate(ids, max_new_tokens=GEN_N, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        toks = [int(t) for t in g[0, ids.shape[1]:]]
        log(f"R2-P{pi}-TOKENS {toks}")
        log(f"R2-P{pi}-TEXT {tok.decode(toks)!r}")
        results.append(toks)
    return results


# ---------------------------------------------------------------- main -----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode",
                    choices=["stats", "full-load", "text-load", "infer",
                             "cpu"], required=True)
    ap.add_argument("--which", choices=["full", "text"], default="text")
    ap.add_argument("--prefill", choices=["chunked", "recurrent"],
                    default="recurrent")
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()

    gpu = args.mode in ("full-load", "text-load", "infer")
    if gpu:
        torch.backends.cuda.enable_cudnn_sdp(False)   # PM iron rule (SDPA)
        torch.cuda.init()
    log(f"S166-SCALEUP torch={torch.__version__} "
        f"transformers={transformers.__version__} mode={args.mode} "
        f"which={args.which} prefill={args.prefill} stack={STACK} "
        f"model={MODEL_DIR}")

    if args.mode == "stats":
        return mode_stats()

    if args.mode == "full-load":
        r = load_full_model_bf16_cuda()
        verdict = r if isinstance(r, str) else "OK"
        log(f"VERDICT: SA0166-FULL-LOAD {verdict}")
        return 0

    if args.mode == "text-load":
        r = load_text_model_bf16_cuda()
        if r is None:
            log("VERDICT: SA0166-TEXT-LOAD FAIL")
            return 1
        if r == "OOM":
            log("VERDICT: SA0166-TEXT-LOAD OOM")
            return 0
        e_maps()
        log("VERDICT: SA0166-TEXT-LOAD OK")
        return 0

    if args.mode == "cpu":
        from transformers import AutoTokenizer
        model, sd = _load_text_state_dict()
        if model is None:
            log("VERDICT: SA0166-CPU-ORACLE FAIL")
            return 1
        model = model.float().eval()     # fp32 oracle
        del sd
        gc.collect()
        tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        results = infer_chunked_cpu(model, tok)
        log(f"REAL-TOKENS {results}")
        log("VERDICT: SA0166-CPU-ORACLE OK")
        return 0

    # infer
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    if args.which == "full":
        model = load_full_model_bf16_cuda()
        if isinstance(model, str):
            log(f"INFER-SKIP: full model load returned {model}")
            log(f"VERDICT: SA0166-INFER SKIP-{model}")
            return 0
    else:
        model = load_text_model_bf16_cuda()
        if model is None:
            log("VERDICT: SA0166-INFER SKIP-FAIL")
            return 1
        if model == "OOM":
            log("VERDICT: SA0166-INFER SKIP-OOM")
            return 0
    if args.prefill == "recurrent":
        toks = infer_recurrent(model, tok, audit=args.audit)
    else:
        toks = infer_chunked(model, tok)
    if gpu:
        e_maps()
    if toks is None:
        log("VERDICT: SA0166-INFER CHUNKED-BLOCKED (boundary recorded)")
        return 0
    log(f"REAL-TOKENS {toks}")
    log("VERDICT: SA0166-INFER OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
