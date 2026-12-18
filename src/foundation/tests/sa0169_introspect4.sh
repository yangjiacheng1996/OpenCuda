#!/usr/bin/env bash
# SA-0169 prep introspection #4 — qwen3_5 vision block/attention structure
# (why is tower forward ~2s?  read-only framework source).
set -uo pipefail
SP="$(ls -d "$HOME"/opencuda-venv-manual/lib/python3*/site-packages | head -1)"
Q35="$SP/transformers/models/qwen3_5/modeling_qwen3_5.py"
COMMON="$SP/transformers/utils"

echo "== Qwen3_5VisionBlock (1168-1198) =="
sed -n '1168,1198p' "$Q35"

echo
echo "== Qwen3_5VisionAttention (1085-1168) =="
sed -n '1085,1167p' "$Q35"

echo
echo "== get_vision_interpolation_indices_and_weights location =="
grep -rn "def get_vision_interpolation_indices_and_weights" "$SP/transformers/" 2>/dev/null | head -3

echo
echo "== vision position ids / seqlens helpers =="
grep -rn "def get_vision_attention_seqlens" "$SP/transformers/" 2>/dev/null | head -3