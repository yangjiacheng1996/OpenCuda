#!/usr/bin/env python3
"""SA-0165 — transformers 5.27 GPT-2 API-surface probe (CPU-only, no GPU).

Purpose: establish the API surface BEFORE writing the E2E (Edison probe-first
discipline — public API introspection only, no guessing):
  P1 GPT2Config defaults + custom small config
  P2 GPT2LMHeadModel(config) random-weights construction (no download)
  P3 attn_implementation options (eager / sdpa) — which does 5.27 default to
  P4 forward signature + outputs (logits shape, past_key_values type)
  P5 Cache API (DynamicCache) — manual incremental decoding surface
  P6 generate() signature — do_sample / top_k / top_p / use_cache surface
"""
import inspect
import sys

import torch
import transformers

print(f"P0 versions: torch={torch.__version__} transformers={transformers.__version__}")

from transformers import GPT2Config, GPT2LMHeadModel  # noqa: E402

# P1 — config defaults + custom small config (defensive: 5.x dropped some attrs)
cfg = GPT2Config()
defaults = {k: v for k, v in cfg.to_dict().items()
            if k in ("vocab_size", "n_positions", "n_embd", "n_layer", "n_head",
                     "activation_function", "resid_p", "attn_p", "emb_p",
                     "layer_norm_epsilon", "initializer_range", "scale_attn_weights")}
print(f"P1 defaults: {defaults}")
extra = {k: v for k, v in cfg.to_dict().items()
         if "p_" in k or "dropout" in k or "scale" in k}
print(f"P1 dropout/scale attrs: {extra}")
small = GPT2Config(vocab_size=99, n_positions=64, n_embd=64, n_layer=2, n_head=2)
print(f"P1 small: vocab={small.vocab_size} n_layer={small.n_layer} n_embd={small.n_embd}")

# P2 — random-weights construction (config-only; NO download)
model = GPT2LMHeadModel(small)
n_params = sum(p.numel() for p in model.parameters())
print(f"P2 constructed: {type(model).__name__} params={n_params} "
      f"dtype={next(model.parameters()).dtype} dev={next(model.parameters()).device}")
print(f"P2 modules: {sorted({type(m).__name__ for m in model.modules()})}")

# P3 — attn_implementation surface
print(f"P3 config._attn_implementation={getattr(model.config, '_attn_implementation', None)!r}")
print(f"P3 config.attn_implementation={getattr(model.config, 'attn_implementation', None)!r}")
try:
    model2 = GPT2LMHeadModel(small, attn_implementation="sdpa")
    print(f"P3 sdpa-ctor ok: _attn={model2.config._attn_implementation!r}")
    print(f"P3 attn impl class: {type(model2.transformer.h[0].attn).__name__}")
except Exception as exc:  # noqa: BLE001
    print(f"P3 sdpa-ctor EXC: {type(exc).__name__}: {exc}")
try:
    model3 = GPT2LMHeadModel(small, attn_implementation="eager")
    print(f"P3 eager-ctor ok: _attn={model3.config._attn_implementation!r}")
except Exception as exc:  # noqa: BLE001
    print(f"P3 eager-ctor EXC: {type(exc).__name__}: {exc}")

# P4 — forward surface
sig = inspect.signature(model.forward)
print(f"P4 forward sig: {list(sig.parameters)}")
ids = torch.randint(0, 99, (1, 8))
with torch.no_grad():
    out = model(ids)
print(f"P4 out type={type(out).__name__} logits={tuple(out.logits.shape)}")
pkv = getattr(out, "past_key_values", None)
print(f"P4 past_key_values type={type(pkv).__name__ if pkv is not None else None}")

# P5 — Cache API surface
try:
    from transformers.cache_utils import Cache, DynamicCache
    print(f"P5 cache_utils ok: Cache={Cache.__name__} DynamicCache={DynamicCache.__name__}")
    dc = DynamicCache()
    print(f"P5 DynamicCache methods: {sorted(m for m in dir(dc) if not m.startswith('_'))[:24]}")
except Exception as exc:  # noqa: BLE002
    print(f"P5 cache_utils EXC: {type(exc).__name__}: {exc}")

# P6 — generate surface
gen_sig = inspect.signature(model.generate)
params = list(gen_sig.parameters)
print(f"P6 generate params ({len(params)}): {params}")
for want in ("do_sample", "top_k", "top_p", "use_cache", "max_new_tokens",
             "num_return_sequences", "temperature", "penalty_alpha"):
    print(f"P6 generate has {want}: {want in params}")

# P7 — generate() smoke (CPU, tiny) — does the 5.27 generate path work at all
with torch.no_grad():
    g = model.generate(ids, max_new_tokens=4, do_sample=False,
                       pad_token_id=0)
print(f"P7 generate greedy ok: out={tuple(g.shape)}")
print("PROBE-DONE")
