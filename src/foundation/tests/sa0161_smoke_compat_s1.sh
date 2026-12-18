#!/usr/bin/env bash
set -uo pipefail
TESTS=/mnt/d/workspace/github/OpenCuda/src/foundation/tests
PY=$HOME/opencuda-venv-manual/bin/python
COMPAT=$HOME/ocrt-compat-build/libocrt_compat.so
echo "== stage1 GEMM under COMPAT (the critical single point) =="
LD_PRELOAD="$COMPAT" "$PY" "$TESTS/sa0161_stage1_gemm.py" 2>&1 | tail -25
echo "rc=$?"
