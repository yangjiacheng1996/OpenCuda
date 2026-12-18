#!/usr/bin/env bash
# SA-0168 — FULL-compat single smoke (digit infer, cudnn off = zero-cudnn
# target config).  Usage: bash src/foundation/tests/sa0168_smoke_full.sh
set -uo pipefail
REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0168_WORK:-$HOME/sa0168-work}"
LOGDIR="$WORK/smoke/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOGDIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader

LD_PRELOAD="$PRELOAD" SA0168_STACK=full timeout 1200 \
    "$VENV_PY" "$TESTS/sa0168_vision_scaleup.py" \
    --mode infer --image digit --cudnn off \
    > "$LOGDIR/smoke_full_digit.log" 2>&1
echo "rc=$?"
grep -vE 'Warning|warning|Loading weights|^\[' "$LOGDIR/smoke_full_digit.log" | tail -45
echo "== logs: $LOGDIR =="
