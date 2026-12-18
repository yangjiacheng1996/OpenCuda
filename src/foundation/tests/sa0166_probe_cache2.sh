#!/usr/bin/env bash
# SA-0166 — read-only: Qwen3_5TextModel.forward signature (cache_position?)
# + DynamicCache hybrid-state API location.
set -uo pipefail
TFM="$HOME/opencuda-venv-manual/lib/python3.12/site-packages/transformers"

echo "== Qwen3_5TextModel.forward (1284-1374) =="
sed -n '1284,1374p' "$TFM/models/qwen3_5/modeling_qwen3_5.py"
echo

echo "== cache utils files =="
ls "$TFM" | grep -i cache
echo

echo "== who defines get_recurrent_state / is_recording_past =="
grep -rln "def get_recurrent_state" "$TFM" --include="*.py" 2>/dev/null | head -3
grep -rln "def is_recording_past" "$TFM" --include="*.py" 2>/dev/null | head -3
echo CACHE2-DONE
