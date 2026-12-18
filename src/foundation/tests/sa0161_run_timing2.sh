#!/usr/bin/env bash
# SA-0161: refined timing decomposition — official vs compat side by side.
set -uo pipefail
TESTS=/mnt/d/workspace/github/OpenCuda/src/foundation/tests
PY=$HOME/opencuda-venv-manual/bin/python
COMPAT=$HOME/ocrt-compat-build/libocrt_compat.so
echo "== timing2 official =="
"$PY" "$TESTS/sa0161_timing2.py" 3000
echo
echo "== timing2 compat =="
LD_PRELOAD="$COMPAT" "$PY" "$TESTS/sa0161_timing2.py" 3000
