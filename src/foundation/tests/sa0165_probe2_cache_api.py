#!/usr/bin/env python3
"""SA-0165 — probe 2: attn_implementation control + manual incremental
decoding (cache) surface + generate() kwargs surface. CPU-only."""
import torch
import transformers
from transformers import GPT2Config, GPT2LMHeadModel

print(f"P0 torch={torch.__version__} tf={transformers.__version__}")

def mkcfg():
    return GPT2Config(vocab_size=99, n_positions=64, n_embd=64, n_layer=2,
                      n_head=2)

# Q1 — how to control attn_implementation in 5.27
cfg = mkcfg()
try:
    cfg2 = GPT2Config(vocab_size=99, n_positions=64, n_embd=64, n_layer=2,
                      n_head=2, attn_implementation="eager")
    print(f"Q1 cfg-kwarg ok: _attn={cfg2._attn_implementation!r}")
except Exception as exc:  # noqa: BLE001
    print(f"Q1 cfg-kwarg EXC: {type(exc).__name__}: {exc}")

m = GPT2LMHeadModel(mkcfg())
print(f"Q1 default _attn={m.config._attn_implementation!r}")
try:
    m.config._attn_implementation = "eager"
    ids = torch.randint(0, 99, (1, 5))
    with torch.no_grad():
        o = m(ids)
    print(f"Q1 post-set eager fwd ok logits={tuple(o.logits.shape)} "
          f"_attn={m.config._attn_implementation!r}")
except Exception as exc:  # noqa: BLE001
    print(f"Q1 post-set EXC: {type(exc).__name__}: {exc}")

# Q2 — Conv1D provenance (weight layout / forward path)
from transformers.models.gpt2.modeling_gpt2 import Conv1D  # noqa: E402
import inspect  # noqa: E402
c = Conv1D(4, 3)
print(f"Q2 Conv1D weight={tuple(c.weight.shape)} bias={None if c.bias is None else tuple(c.bias.shape)}")
print(f"Q2 Conv1D fwd: {inspect.getsource(Conv1D.forward)}")

# Q3 — manual incremental decoding with cache (5.27 API)
torch.manual_seed(7)
m2 = GPT2LMHeadModel(mkcfg()).eval()
ids = torch.tensor([[3, 1, 4, 1, 5]])
with torch.no_grad():
    out0 = m2(ids)                      # no cache → DynamicCache returned?
    ii = getattr(out0.past_key_values, "is_initialized", None)
    print(f"Q3 out0 pkv type={type(out0.past_key_values).__name__} "
          f"initialized={ii if not callable(ii) else ii()}")
    cache = out0.past_key_values
    # step 1: feed next token with cache
    nxt = out0.logits[:, -1, :].argmax(-1, keepdim=True)
    out1 = m2(nxt, cache=cache)
    print(f"Q3 step1 logits={tuple(out1.logits.shape)} cache-seq={cache.get_seq_length() if hasattr(cache, 'get_seq_length') else '?'}")
    # full recompute reference
    out_ref = m2(torch.cat([ids, nxt], dim=1))
    d = (out1.logits[:, -1, :] - out_ref.logits[:, -1, :]).abs().max()
    print(f"Q3 incremental-vs-recompute last-logit max_err={float(d):.3e}")
    # step 2
    nxt2 = out1.logits[:, -1, :].argmax(-1, keepdim=True)
    out2 = m2(nxt2, cache=cache)
    out_ref2 = m2(torch.cat([ids, nxt, nxt2], dim=1))
    d2 = (out2.logits[:, -1, :] - out_ref2.logits[:, -1, :]).abs().max()
    print(f"Q3 step2 max_err={float(d2):.3e}")

# Q4 — does forward mutate the passed cache in place, or return a new one?
with torch.no_grad():
    cache_a = m2(ids).past_key_values
    seq_before = cache_a.get_seq_length() if hasattr(cache_a, "get_seq_length") else None
    out_b = m2(ids, cache=cache_a)     # feed same ids again with same cache
    print(f"Q4 in-place? same-object={out_b.past_key_values is cache_a} "
          f"seq {seq_before} -> {cache_a.get_seq_length() if hasattr(cache_a, 'get_seq_length') else '?'}")

# Q5 — generate() with kwargs (greedy vs sample) — CPU smoke
with torch.no_grad():
    g1 = m2.generate(ids, max_new_tokens=3, do_sample=False, pad_token_id=0)
    print(f"Q5 greedy ok shape={tuple(g1.shape)} tokens={g1[0].tolist()}")
try:
    torch.manual_seed(3)
    g2 = m2.generate(ids, max_new_tokens=3, do_sample=True, top_k=5,
                     pad_token_id=0)
    print(f"Q5 sample-topk ok shape={tuple(g2.shape)}")
except Exception as exc:  # noqa: BLE001
    print(f"Q5 sample-topk EXC: {type(exc).__name__}: {exc}")

# Q6 — use_cache=False path (full recompute inside generate)
with torch.no_grad():
    g3 = m2.generate(ids, max_new_tokens=3, do_sample=False,
                     use_cache=False, pad_token_id=0)
    same = torch.equal(g1, g3)
    print(f"Q6 use_cache=False ok same-tokens-as-cached={same}")

print("PROBE2-DONE")
