#!/usr/bin/env bash
set -uo pipefail
TESTS=/mnt/d/workspace/github/OpenCuda/src/foundation/tests
PY=$HOME/opencuda-venv-manual/bin/python
"$PY" "$TESTS/sa0161_stage4_e2e.py" 2>&1 | tail -30
echo "rc=$?"
