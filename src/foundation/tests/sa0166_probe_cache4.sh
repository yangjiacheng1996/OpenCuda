#!/usr/bin/env bash
# SA-0166 — read-only: LinearAttentionCacheLayerMixin + DynamicCache layer
# creation / state allocation (shape+dtype+device of recurrent/conv states),
# so a probe-level zero-state pre-init can mirror it EXACTLY (equivalence:
# the chunked path itself starts from zeros when initial_state=None).
set -uo pipefail
TFM="$HOME/opencuda-venv-manual/lib/python3.12/site-packages/transformers"

echo "== LinearAttentionCacheLayerMixin =="
grep -n "class LinearAttentionCacheLayerMixin" "$TFM/cache_utils.py"
L=$(grep -n "class LinearAttentionCacheLayerMixin" "$TFM/cache_utils.py" | cut -d: -f1)
sed -n "${L},$((L+80))p" "$TFM/cache_utils.py"
echo

echo "== DynamicCache class body (layer creation from config) =="
sed -n '2277,2420p' "$TFM/cache_utils.py" | grep -n "def \|layer\|config\|zeros\|recurrent\|conv" | head -40
echo

echo "== recurrent_states allocation sites =="
grep -n "recurrent_states\s*=\|recurrent_states\[" "$TFM/cache_utils.py" | head -12
grep -n "has_previous_state" "$TFM/cache_utils.py" | head -12
echo

echo "== DynamicCache update for linear layers (state alloc on first update) =="
grep -n "def update" "$TFM/cache_utils.py" | head -8
D=$(grep -n "class DynamicCache" "$TFM/cache_utils.py" | cut -d: -f1)
sed -n "${D},$((D+150))p" "$TFM/cache_utils.py" | grep -n "def update\|zeros\|recurrent\|conv\|layer_type\|linear" | head -20
echo CACHE4-DONE
