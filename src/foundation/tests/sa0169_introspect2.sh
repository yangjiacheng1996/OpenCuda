#!/usr/bin/env bash
# SA-0169 prep introspection #2 — visual forward calling conventions.
set -uo pipefail
SP="$(ls -d "$HOME"/opencuda-venv-manual/lib/python3*/site-packages | head -1)"
Q2VL="$SP/transformers/models/qwen2_vl/modeling_qwen2_vl.py"
Q35="$SP/transformers/models/qwen3_5/modeling_qwen3_5.py"

echo "== qwen2_vl: vision model classes =="
grep -nE "^class " "$Q2VL" | head -30

echo
echo "== qwen2_vl: vision model forward (patch_embed call site) =="
grep -n "patch_embed" "$Q2VL" | head
grep -n "class Qwen2VisionModel\|class Qwen2VLVisionModel\|class Qwen2_5VisionModel" "$Q2VL"

echo
echo "== qwen2_vl: forward defs with pixel_values =="
grep -n "def forward" "$Q2VL" | head -20

echo
echo "== qwen3_5: vision classes + patch embed =="
grep -nE "^class " "$Q35" | head -40
grep -n "patch_embed\|PatchEmbed\|Conv3d" "$Q35" | head -20

echo
echo "== qwen3_5: visual forward region (get_rope / grid_thw handling) =="
grep -n "grid_thw\|image_grid_thw" "$Q35" | head -20

echo
echo "== qwen3_5: image processor fast/slow availability =="
ls "$SP/transformers/models/qwen2_vl/" | grep -i image
ls "$SP/transformers/models/qwen3_vl/" 2>/dev/null | head

echo
echo "== qwen2_vl image processor class choice =="
grep -rn "Qwen2VLImageProcessorFast" "$SP/transformers/models/auto/image_processing_auto.py" 2>/dev/null | head -5