#!/usr/bin/env python3
"""SA-0165 — Stage 4 probe: real-weight load API surface (Qwen2.5-1.5B)."""
import inspect
import json

import transformers

print("tf", transformers.__version__)
try:
    import safetensors
    print("safetensors OK", safetensors.__version__)
except Exception as e:  # noqa: BLE001
    print("safetensors EXC", type(e).__name__, e)
try:
    import accelerate
    print("accelerate OK", accelerate.__version__)
except Exception as e:  # noqa: BLE001
    print("accelerate EXC", type(e).__name__)

cfg = json.load(open("/home/lucy/sa0093/models/Qwen2.5-1.5B-Instruct/config.json"))
print("qwen cfg:", {k: cfg.get(k) for k in
                    ("model_type", "hidden_size", "num_hidden_layers",
                     "num_attention_heads", "num_key_value_heads",
                     "vocab_size", "torch_dtype", "dtype")})

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
ps = list(sig.parameters)
print("from_pretrained has dtype:", "dtype" in ps,
      "| torch_dtype:", "torch_dtype" in ps,
      "| device_map:", "device_map" in ps,
      "| local_files_only:", "local_files_only" in ps)

# tokenizer load (CPU, no GPU)
tok = AutoTokenizer.from_pretrained(
    "/home/lucy/sa0093/models/Qwen2.5-1.5B-Instruct",
    local_files_only=True)
print("tokenizer:", type(tok).__name__, "vocab:", tok.vocab_size)
enc = tok("The capital of France is", return_tensors="pt")
print("encode:", {k: tuple(v.shape) for k, v in enc.items()})
print("PROBE-REAL-DONE")
