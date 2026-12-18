#!/usr/bin/env bash
set -uo pipefail
SP="$(ls -d "$HOME"/opencuda-venv-manual/lib/python3*/site-packages | head -1)"
VU="$SP/transformers/vision_utils.py"
echo "== vision_utils.py lines 60-180 =="
sed -n '60,180p' "$VU"