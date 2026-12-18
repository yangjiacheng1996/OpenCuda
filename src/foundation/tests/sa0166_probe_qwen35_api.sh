#!/usr/bin/env bash
# SA-0166 Stage-2 probe-first: Qwen3.5 API surface + kernel-integration
# semantics in the INSTALLED transformers (read-only; no GPU, no downloads).
set -uo pipefail
PY="$HOME/opencuda-venv-manual/bin/python"
TFM="$HOME/opencuda-venv-manual/lib/python3.12/site-packages/transformers"

echo "== 1. fla / kernels packages installed? =="
"$PY" - <<'PYEOF'
import importlib.util
for name in ("fla", "kernels", "triton", "accelerate"):
    print(f"  {name}: installed={importlib.util.find_spec(name) is not None}")
PYEOF
echo

echo "== 2. qwen3_5 public classes + auto-map =="
"$PY" - <<'PYEOF'
import transformers
from transformers.models import qwen3_5
names = [n for n in dir(qwen3_5) if n.startswith("Qwen3_5")]
print("  qwen3_5 module classes:", names)
from transformers.models.auto.modeling_auto import (
    MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
    MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
)
print("  auto causal-lm  qwen3_5 ->",
      MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get("qwen3_5"))
print("  auto it2it       qwen3_5 ->",
      MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES.get("qwen3_5"))
PYEOF
echo

echo "== 3. use_kernel_func_from_hub_with_fallback semantics =="
grep -rn "def use_kernel_func_from_hub_with_fallback" "$TFM/integrations/" | head -5
F=$(grep -rln "def use_kernel_func_from_hub_with_fallback" "$TFM/integrations/" | head -1)
if [[ -n "$F" ]]; then
    echo "--- from $F"
    grep -n "def use_kernel_func_from_hub_with_fallback" -A 45 "$F" | head -60
fi
echo

echo "== 4. attention dispatch in qwen3_5 (chunk vs recurrent) =="
grep -n "torch_chunk_gated_delta_rule\|torch_recurrent_gated_delta_rule\|chunk_gated_delta_rule\|fused_recurrent" \
    "$TFM/models/qwen3_5/modeling_qwen3_5.py" | head -20
echo

echo "== 5. Qwen3_5ForCausalLM / ConditionalGeneration classes =="
grep -n "^class Qwen3_5" "$TFM/models/qwen3_5/modeling_qwen3_5.py"
echo

echo "== 6. checkpoint conversion mapping (cond-gen -> causal-lm)? =="
grep -n "_checkpoint_conversion_mapping\|_no_split_modules\|modal" \
    "$TFM/models/qwen3_5/modeling_qwen3_5.py" | head -10
echo

echo "== 7. weight shard key layout (first keys, read-only header) =="
"$PY" - <<'PYEOF'
import json
p = "/home/lucy/phase23/models/Qwen3.5-2B/model.safetensors.index.json"
with open(p) as f:
    idx = json.load(f)
wm = idx.get("weight_map", {})
keys = sorted(wm)
print(f"  total tensors: {len(keys)}")
prefixes = {}
for k in keys:
    pre = k.split(".")[0]
    prefixes[pre] = prefixes.get(pre, 0) + 1
print("  top-level prefixes:", prefixes)
# show a few representative keys per prefix
seen = set()
for k in keys:
    pre = k.split(".")[0]
    if pre not in seen:
        seen.add(pre)
        print(f"    [{pre}] e.g. {k}")
# linear/full attention related
attn = [k for k in keys if "self_attn" in k][:12]
print("  attention keys sample:", attn)
PYEOF
echo
echo "PROBE-QWEN35-API DONE"
