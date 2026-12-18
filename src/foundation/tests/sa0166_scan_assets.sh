#!/usr/bin/env bash
# SA-0166 Stage 1 — model-asset + compat-artifact scan (READ-ONLY).
# No writes anywhere; enumerates what exists, sizes, and config summary.
set -uo pipefail

say() { echo "$@"; }

say "== GPU state =="
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu \
    --format=csv
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv || true
echo

say "== model assets (read-only scan) =="
for d in /home/lucy/phase23/models/*/ /home/lucy/sa0093/models/*/; do
    [[ -d "$d" ]] || continue
    sz=$(du -sb "$d" 2>/dev/null | cut -f1)
    say "DIR $d  bytes=$sz"
    # list weight shards + key config files
    ls -la "$d" 2>/dev/null | grep -E 'safetensors|\.bin|\.jinja|config\.json|tokenizer' \
        | awk '{print "   ", $5, $9}' || true
done
echo

say "== config summary (model_type / sizes) =="
for cfg in /home/lucy/phase23/models/*/config.json /home/lucy/sa0093/models/*/config.json; do
    [[ -f "$cfg" ]] || continue
    say "--- $cfg"
    python3 - "$cfg" <<'PYEOF'
import json, sys
with open(sys.argv[1]) as f:
    c = json.load(f)
keys = ["model_type", "architectures", "hidden_size", "intermediate_size",
        "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "vocab_size", "max_position_embeddings", "torch_dtype",
        "tie_word_embeddings", "sliding_window", "use_sliding_window",
        "rope_theta", "head_dim", "linear_attention", "full_attention_interval",
        "layer_types"]
for k in keys:
    if k in c:
        print(f"   {k} = {c[k]}")
tc = c.get("text_config") or c.get("llm_config") or {}
if tc:
    print(f"   [nested config: {list(tc.keys())[:8]}...]")
    for k in keys:
        if k in tc:
            print(f"   nested.{k} = {tc[k]}")
PYEOF
done
echo

say "== compat artifacts =="
ls -la "$HOME/ocrt-compat-build/libocrt_compat.so" \
       "$HOME/ocrt-cublas163-build/libcublas.so.13" \
       "$HOME/ocrt-cublas163-build/libcublasLt.so.13" 2>/dev/null
md5sum "$HOME/ocrt-compat-build/libocrt_compat.so" \
       "$HOME/ocrt-cublas163-build/libcublas.so.13" \
       "$HOME/ocrt-cublas163-build/libcublasLt.so.13" 2>/dev/null
echo

say "== venv versions =="
"$HOME/opencuda-venv-manual/bin/python" -c \
    'import torch, transformers; print("torch", torch.__version__, "| transformers", transformers.__version__)'
echo
say "SCAN DONE"
