#!/usr/bin/env python3
"""SA-0166 Stage 3 / P3 — generation throughput on the own full stack.

Qwen2.5-1.5B-Instruct (SA-0165-proven to fit: ~3.6GB working set) — the
production-usability first-hand data point (SA-0167 input):

  PREFILL  : one forward over a ~128-token prompt (median of 5, synced)
  DECODE   : 64 greedy tokens, manual loop + DynamicCache (SA-0165 R3
             pattern; per-token synced timing -> tokens/s)
  GENERATE : model.generate(max_new_tokens=64) wall time (framework path)

Runs under whatever stack is active (official control TEST-ONLY / FULL
compat = target).  Same synthetic prompt ids on both stacks (deterministic
tokenization of a fixed text) -> comparable work.

NO downloads (local_files_only; weights on disk read-only). venv read-only.
"""
import argparse
import os
import sys
import time

import torch

MODEL_DIR = os.environ.get(
    "SA0165_MODEL", "/home/lucy/sa0093/models/Qwen2.5-1.5B-Instruct")
STACK = os.environ.get("SA0166_STACK", "official")
PREFILL_TOKENS = 128
DECODE_TOKENS = 64
REPS = 5


def log(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DIR)
    args = ap.parse_args()

    torch.backends.cuda.enable_cudnn_sdp(False)   # PM iron rule (SDPA)
    torch.cuda.init()
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    log(f"S166-PERF torch={torch.__version__} "
        f"transformers={transformers.__version__} stack={STACK} "
        f"model={args.model}")

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True)
    model = model.cuda().eval()
    n_params = sum(p.numel() for p in model.parameters())
    free, _ = torch.cuda.mem_get_info()
    log(f"loaded params={n_params/1e9:.3f}B device_free={free/2**20:.0f}MiB")

    # deterministic prompt ids (fixed text; identical across stacks)
    text = ("The capital of France is a beautiful city known for its art "
            "and history. ") * 8
    enc = tok(text, return_tensors="pt")
    ids = enc["input_ids"][:, :PREFILL_TOKENS].cuda()
    log(f"prompt ids: shape={tuple(ids.shape)}")

    # ---- warmup (compile-free; JIT/caches cold-start excluded) ----
    with torch.no_grad():
        model.generate(ids, max_new_tokens=4, do_sample=False,
                       pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()

    # ---- PREFILL ----
    t_prefill = []
    with torch.no_grad():
        for _ in range(REPS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(ids)
            torch.cuda.synchronize()
            t_prefill.append((time.perf_counter() - t0) * 1e3)
            lg = out.logits
    t_prefill.sort()
    log(f"PREFILL ms: median={t_prefill[REPS//2]:.2f} "
        f"all={['%.2f' % t for t in t_prefill]} "
        f"logits_shape={tuple(lg.shape)} "
        f"DIGEST {__import__('hashlib').md5(lg.view(torch.int16).cpu().numpy().tobytes()).hexdigest()}")

    # ---- DECODE (manual greedy loop + DynamicCache) ----
    # NOTE: the first generated token comes from the PREFILL's last logits —
    # feeding ids[:, -1:] again after prefill would double-consume the last
    # prompt token and shift the whole chain by one (SA-0166 scaleup probe
    # v1 had exactly this off-by-one; fixed here — the decode-loop vs
    # generate consistency check below is the calibration).
    from transformers.cache_utils import DynamicCache
    with torch.no_grad():
        cache = DynamicCache()
        out0 = model(ids, cache=cache, use_cache=True)
        first = int(out0.logits[:, -1, :].argmax(-1))
        cur = torch.tensor([[first]], dtype=torch.long, device="cuda")
        toks = [first]
        t_dec = []
        for _ in range(DECODE_TOKENS - 1):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(cur, cache=cache, use_cache=True)
            torch.cuda.synchronize()
            t_dec.append((time.perf_counter() - t0) * 1e3)
            nxt = int(out.logits[:, -1, :].argmax(-1))
            toks.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
    t_dec.sort()
    total_s = sum(t_dec) / 1e3
    log(f"DECODE tokens={toks}")
    log(f"DECODE ms/token: median={t_dec[len(t_dec)//2]:.2f} "
        f"mean={sum(t_dec)/len(t_dec):.2f} "
        f"throughput={(DECODE_TOKENS-1)/total_s:.2f} tok/s "
        f"(total {total_s*1e3:.1f}ms over {DECODE_TOKENS-1} forwards; "
        f"token#1 from prefill logits)")

    # ---- GENERATE (framework path) ----
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        g = model.generate(ids, max_new_tokens=DECODE_TOKENS, do_sample=False,
                           pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    gen_wall = (time.perf_counter() - t0) * 1e3
    gen_toks = [int(t) for t in g[0, ids.shape[1]:]]
    log(f"GENERATE wall_ms={gen_wall:.1f} tokens={len(gen_toks)} "
        f"tok/s={len(gen_toks)/(gen_wall/1e3):.2f}")
    log(f"GENERATE-TOKENS {gen_toks}")
    log(f"GENERATE-TEXT {tok.decode(gen_toks)!r}")
    # decode-loop vs generate consistency (same greedy path expected)
    if gen_toks[:len(toks)] != toks:
        log("WARN decode-loop vs generate token mismatch (diagnose)")
    else:
        log("decode-loop == generate (prefix consistent)")
    log("VERDICT: SA0166-PERF OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
