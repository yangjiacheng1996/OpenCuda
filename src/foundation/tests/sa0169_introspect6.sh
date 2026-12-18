#!/usr/bin/env bash
# SA-0169 prep introspection #6 — last look for the per-element loop:
# get_vision_position_ids + Qwen3_5VisionRotaryEmbedding + rotate_half.
set -uo pipefail
SP="$(ls -d "$HOME"/opencuda-venv-manual/lib/python3*/site-packages | head -1)"
VU="$SP/transformers/vision_utils.py"
Q35="$SP/transformers/models/qwen3_5/modeling_qwen3_5.py"

echo "== vision_utils.py: get_vision_position_ids =="
grep -n "def get_vision_position_ids" "$VU"
awk '/def get_vision_position_ids/,/^def [a-z_]+\(/' "$VU" | head -80

echo
echo "== Qwen3_5VisionRotaryEmbedding (modeling 71-128) =="
sed -n '71,127p' "$Q35"

echo
echo "== rotate_half =="
grep -n "def rotate_half" -A 8 "$Q35" | head -12