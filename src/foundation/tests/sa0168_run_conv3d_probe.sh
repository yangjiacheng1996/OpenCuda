#!/usr/bin/env bash
# SA-0168 probe runner — conv3d micro-probe on plain vs FULL compat stack.
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/tests/sa0168_run_conv3d_probe.sh
set -uo pipefail
REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0168_WORK:-$HOME/sa0168-work}"
LOGDIR="$WORK/probe/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOGDIR"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

echo "== nvidia-smi (idle check) =="
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader

echo "== plain stack (observation) =="
"$VENV_PY" "$TESTS/sa0168_probe_conv3d.py" > "$LOGDIR/conv3d_plain.log" 2>&1
echo "rc=$?"
grep -E '^\[|VERDICT' "$LOGDIR/conv3d_plain.log" | sed 's/^/   /'

echo "== FULL compat stack =="
LD_PRELOAD="$PRELOAD" "$VENV_PY" "$TESTS/sa0168_probe_conv3d.py" --full \
    > "$LOGDIR/conv3d_full.log" 2>&1
echo "rc=$?"
grep -E '^\[|VERDICT' "$LOGDIR/conv3d_full.log" | sed 's/^/   /'

echo "== logs: $LOGDIR =="
