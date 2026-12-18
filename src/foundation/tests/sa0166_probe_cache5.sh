#!/usr/bin/env bash
# SA-0166 — read-only: exact lazy_initialization / update_recurrent_state /
# has_previous_state semantics (cache_utils.py 1420-1540) + the dynamic
# linear-attention layer class + DYNAMIC_LAYER_TYPE_MAPPING.
set -uo pipefail
TFM="$HOME/opencuda-venv-manual/lib/python3.12/site-packages/transformers"

echo "== cache_utils.py 1420-1545 =="
sed -n '1420,1545p' "$TFM/cache_utils.py"
echo

echo "== DYNAMIC_LAYER_TYPE_MAPPING =="
grep -n "DYNAMIC_LAYER_TYPE_MAPPING" "$TFM/cache_utils.py" | head -4
M=$(grep -n "DYNAMIC_LAYER_TYPE_MAPPING = \|DYNAMIC_LAYER_TYPE_MAPPING: " "$TFM/cache_utils.py" | head -1 | cut -d: -f1)
[[ -n "$M" ]] && sed -n "${M},$((M+15))p" "$TFM/cache_utils.py"
echo

echo "== get_layer_types_and_kwargs (linear layer kwargs) =="
G=$(grep -rn "def get_layer_types_and_kwargs" "$TFM" --include="*.py" | head -1)
echo "$G"
F=${G%%:*}; L=${G##*:}
[[ -n "$F" && -n "$L" ]] && sed -n "${L},$((L+40))p" "$F"
echo CACHE5-DONE
