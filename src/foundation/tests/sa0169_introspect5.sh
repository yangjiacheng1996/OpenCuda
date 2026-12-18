#!/usr/bin/env bash
# SA-0169 prep introspection #5 — locate the per-element Python hot path
# in the qwen3_5 vision tower (786K aten ops/forward: as_strided x525607,
# copy_ x262332, fill_ x262146 = 256*1024+2).  Read-only framework source.
set -uo pipefail
SP="$(ls -d "$HOME"/opencuda-venv-manual/lib/python3*/site-packages | head -1)"
VU="$SP/transformers/vision_utils.py"
Q35="$SP/transformers/models/qwen3_5/modeling_qwen3_5.py"

echo "== vision_utils.py: get_vision_interpolation_indices_and_weights =="
sed -n '200,320p' "$VU"

echo
echo "== Qwen3_5VisionPatchMerger (1055-1085) =="
sed -n '1055,1085p' "$Q35"

echo
echo "== Qwen3_5VisionPatchEmbed (1035-1055) =="
sed -n '1035,1055p' "$Q35"

echo
echo "== Qwen3_5VisionMLP (1022-1035) =="
sed -n '1022,1035p' "$Q35"