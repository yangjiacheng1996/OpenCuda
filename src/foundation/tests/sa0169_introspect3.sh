#!/usr/bin/env bash
# SA-0169 prep introspection #3 — exact calling conventions.
set -uo pipefail
SP="$(ls -d "$HOME"/opencuda-venv-manual/lib/python3*/site-packages | head -1)"
Q2VL="$SP/transformers/models/qwen2_vl/modeling_qwen2_vl.py"
Q35="$SP/transformers/models/qwen3_5/modeling_qwen3_5.py"

echo "== qwen2_vl lines 642-712 (vision model) =="
sed -n '642,712p' "$Q2VL"

echo
echo "== qwen2_vl: visual( call sites in Qwen2VLModel =="
grep -n "visual(" "$Q2VL" | head
grep -n "get_image_pos_ids\|image_grid_thw" "$Q2VL" | head -20

echo
echo "== qwen3_5 lines 1198-1284 (vision model) =="
sed -n '1198,1284p' "$Q35"

echo
echo "== qwen3_5: visual call site in Qwen3_5Model =="
grep -n "self.visual(\|get_vision" "$Q35" | head -10

echo
echo "== qwen3_5 ForConditionalGeneration get_input_embeddings / mm inputs =="
sed -n '1816,1900p' "$Q35" | grep -n "def \|pixel_values\|image_grid" | head -20