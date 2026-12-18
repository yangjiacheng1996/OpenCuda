#!/usr/bin/env python3
"""SA-0165 — Stage 4: REAL-weight inference on the own full stack.

The weight scan FOUND real weights on this machine (bounded, read-only):
  /home/lucy/sa0093/models/Qwen2.5-1.5B-Instruct/  (3.1GB bf16 safetensors,
  full HF layout: config + tokenizer.json + vocab/merges + generation_config)
  (+ Qwen3.5-2B 4.55GB and MinerU2.5-Pro-1.2B — recorded; Qwen2.5-1.5B is
  the GPU-fit choice: ~3.6GB working set on the 8GB card w/ desktop resident)

This probe runs REAL inference (real weights, real tokenizer, real prompts):
  --mode gpu : bf16 on GPU (under whatever LD_PRELOAD config is active):
      R1 prefill forward — shape + finite + DIGEST
      R2 greedy generate (KV-cache) — tokens + DECODED TEXT (real-inference
         evidence: meaningful completions expected)
      R3 manual full-recompute greedy == generate tokens (cache consistency
         on the real model)
      R4 A1 provenance (/proc/self/maps) per SA0165_STACK
  --mode cpu : fp32 on CPU (independent high-precision oracle; no GPU):
      same prompts + greedy + manual — runner cross-compares TOKENS
      (confident real predictions → tokens must agree across dtypes/stacks;
      a flip is diagnosed via NEAR-TIE output, not a mystery).

NO downloads (local_files_only=True; weights already on disk).  The venv is
read-only; the model dir is read-only.
"""
import argparse
import hashlib
import os
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = os.environ.get(
    "SA0165_MODEL", "/home/lucy/sa0093/models/Qwen2.5-1.5B-Instruct")
STACK = os.environ.get("SA0165_STACK", "official")

PROMPTS = [
    "The capital of France is",
    "1 + 1 =",
]
GEN_N = 6          # generated tokens per prompt
MANUAL_N = 2       # manual-recompute cross-check tokens


def digest(t):
    c = t.detach().contiguous()
    if c.dtype == torch.float32:
        b = c.view(torch.int32)
    else:
        b = c.view(torch.int16)
    return hashlib.md5(b.cpu().numpy().tobytes()).hexdigest()


def near_tie(model, ids):
    """top1-top2 gap of the last-position logits (diagnostic)."""
    with torch.no_grad():
        lg = model(ids).logits[:, -1, :]
    top2 = torch.topk(lg, 2)
    return float(top2.values[0, 0] - top2.values[0, 1])


def run_prompts(model, tok, mode):
    """Prefill + greedy generate + manual cross-check for each prompt."""
    dev = "cuda" if mode == "gpu" else "cpu"
    results = []
    for pi, prompt in enumerate(PROMPTS):
        enc = tok(prompt, return_tensors="pt")
        ids = enc["input_ids"].to(dev)
        with torch.no_grad():
            if mode == "gpu":
                out = model(ids)
                torch.cuda.synchronize()
                lg = out.logits
                assert lg.shape == (1, ids.shape[1], model.config.vocab_size), \
                    f"R1 bad shape {tuple(lg.shape)}"
                assert bool(torch.isfinite(lg).all()), "R1 non-finite logits"
                print(f"R1-P{pi} prefill shape={tuple(lg.shape)} "
                      f"finite=True DIGEST R1P{pi} {digest(lg)}", flush=True)
            # R2 — greedy generate (framework KV-cache path)
            g = model.generate(ids, max_new_tokens=GEN_N, do_sample=False,
                               pad_token_id=tok.eos_token_id)
            toks = [int(t) for t in g[0, ids.shape[1]:]]
            text = tok.decode(toks)
            print(f"R2-P{pi}-TOKENS {toks}", flush=True)
            print(f"R2-P{pi}-TEXT {text!r}", flush=True)
            # R3 — manual full-recompute greedy (no cache) cross-check
            cur = ids
            man = []
            for _ in range(MANUAL_N):
                lg = model(cur).logits[:, -1, :]
                nxt = int(lg.argmax(-1))
                man.append(nxt)
                gap = None
                if mode == "gpu":
                    top2 = torch.topk(lg, 2)
                    gap = float(top2.values[0, 0] - top2.values[0, 1])
                if gap is not None and gap < 1e-2:
                    print(f"NEAR-TIE P{pi} step={len(man)-1} gap={gap:.2e}",
                          flush=True)
                cur = torch.cat([cur, cur.new_tensor([[nxt]])], dim=1)
            assert man == toks[:MANUAL_N], \
                f"R3 manual-vs-generate mismatch man={man} gen={toks[:MANUAL_N]}"
            print(f"R3-P{pi}-TOKENS {man} (== generate[:{MANUAL_N}])",
                  flush=True)
            results.append(toks)
    return results


def e_maps():
    """R4 — A1 provenance (SA-0164 E8 / SA-0165 E7 pattern)."""
    keys = ("libcublas", "libcudnn", "libcudart", "libcuda.so",
            "libocrt_compat")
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
        print(f"  R4-mapped {p}", flush=True)
    off_cublas = any("nvidia/cu13" in p and "libcublas.so" in p for p in allp)
    off_cublasLt = any("nvidia/cu13" in p and "libcublasLt.so" in p
                       for p in allp)
    off_cudart = any("libcudart" in p and "libocrt_compat" not in p
                     for p in allp)
    own_cudart = any("libocrt_compat" in p for p in allp)
    own_cublas = any(("libcublas.so" in p or "libcublasLt.so" in p)
                     and "nvidia/cu13" not in p for p in allp)
    driver = any("/usr/lib/wsl/lib/libcuda.so" in p for p in allp)
    print(f"R4-OFFICIAL-CUBLAS-LOADED: {off_cublas}", flush=True)
    print(f"R4-OFFICIAL-CUBLASLT-LOADED: {off_cublasLt}", flush=True)
    print(f"R4-OFFICIAL-CUDART-LOADED: {off_cudart}", flush=True)
    print(f"R4-OWN-CUDART-LOADED: {own_cudart}", flush=True)
    print(f"R4-OWN-CUBLAS-LOADED: {own_cublas}", flush=True)
    print(f"R4-DRIVER-LOADED: {driver}", flush=True)
    if STACK == "official":
        assert off_cublas, "control blind: official cublas not mapped"
    elif STACK == "full":
        assert not off_cublas and not off_cublasLt and not off_cudart, \
            "official cublas family/cudart loaded under FULL compat"
        assert own_cudart and own_cublas and driver, \
            "own stack/driver not fully mapped under FULL compat"
    elif STACK in ("cublas", "cudart"):
        pass  # isolation configs — reported, not asserted here
    else:
        raise SystemExit(f"unknown SA0165_STACK={STACK!r}")
    return "maps ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gpu", "cpu"], required=True)
    args = ap.parse_args()

    if args.mode == "gpu":
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.cuda.init()
    print(f"S165-REAL torch={torch.__version__} "
          f"transformers={transformers.__version__} mode={args.mode} "
          f"stack={STACK} model={MODEL_DIR}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    if args.mode == "gpu":
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, dtype=torch.bfloat16, local_files_only=True)
        model = model.cuda().eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, dtype=torch.float32, local_files_only=True).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded: {type(model).__name__} params={n_params} "
          f"dtype={next(model.parameters()).dtype} "
          f"dev={next(model.parameters()).device}", flush=True)

    toks = run_prompts(model, tok, args.mode)
    if args.mode == "gpu":
        e_maps()
    print(f"REAL-TOKENS {toks}", flush=True)
    print("VERDICT: SA0165-REAL-MODEL OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
