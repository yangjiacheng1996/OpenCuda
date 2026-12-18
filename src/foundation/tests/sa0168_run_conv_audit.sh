#!/usr/bin/env bash
# SA-0168 — vision-tower conv executor identification probe runner
# (FULL compat; cudnn off = zero-cudnn target config).
# Usage: bash src/foundation/tests/sa0168_run_conv_audit.sh
set -uo pipefail
REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0168_WORK:-$HOME/sa0168-work}"
LOGDIR="$WORK/convaudit/$(date +%Y%m%d-%H%M%S)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$LOGDIR"

nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader

echo "== FULL compat, cudnn off =="
LD_PRELOAD="$PRELOAD" SA0168_STACK=full timeout 900 \
    "$VENV_PY" "$TESTS/sa0168_audit_vision_conv.py" --cudnn off \
    > "$LOGDIR/convaudit_full.log" 2>&1
echo "rc=$?"
grep -E 'CATALOG|DEVK|VERDICT|LOAD-VERDICT|EXC' "$LOGDIR/convaudit_full.log" | head -80
echo "== logs: $LOGDIR =="
