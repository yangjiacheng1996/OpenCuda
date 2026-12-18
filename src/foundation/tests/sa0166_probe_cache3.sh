#!/usr/bin/env bash
# SA-0166 — read-only: DynamicCache hybrid init semantics in cache_utils.py
# (does get_recurrent_state return zeros or None before first update?).
set -uo pipefail
TFM="$HOME/opencuda-venv-manual/lib/python3.12/site-packages/transformers"

echo "== DynamicCache class + config-aware init =="
grep -n "class DynamicCache" "$TFM/cache_utils.py"
awk '/class DynamicCache/,/^class [A-Z]/' "$TFM/cache_utils.py" | grep -n "def \|layer_types\|recurrent\|conv\|linear\|zeros\|initialize" | head -50
echo

echo "== get_recurrent_state / get_conv_state / is_recording_past bodies =="
grep -n "def get_recurrent_state" -A 12 "$TFM/cache_utils.py" | head -30
grep -n "def is_recording_past" -A 8 "$TFM/cache_utils.py" | head -14
grep -n "def get_conv_state" -A 12 "$TFM/cache_utils.py" | head -30
echo

echo "== how layers update conv/recurrent state (update path) =="
grep -n "def update\b\|def update_conv_state\|def update_recurrent_state" "$TFM/cache_utils.py" | head -10
echo CACHE3-DONE
