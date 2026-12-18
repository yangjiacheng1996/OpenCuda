#!/usr/bin/env bash
# SA-0166 smoke: stats (CPU) + text-load on the OFFICIAL stack (TEST-ONLY).
# Catches probe bugs before the compat battery (SA-0164/0165 discipline).
set -uo pipefail
REPO=/mnt/d/workspace/github/OpenCuda
PY="$HOME/opencuda-venv-manual/bin/python"
PROBE="$REPO/src/foundation/tests/sa0166_qwen35_scaleup.py"
MODEL="${SA0166_MODEL:-/home/lucy/phase23/models/Qwen3.5-2B}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
echo "== stats =="
SA0166_MODEL="$MODEL" "$PY" "$PROBE" --mode stats
echo "rc=$?"
echo "== text-load official (smoke) =="
SA0166_STACK=official SA0166_MODEL="$MODEL" "$PY" "$PROBE" --mode text-load
echo "rc=$?"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
echo SMOKE-DONE
