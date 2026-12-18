#!/usr/bin/env bash
# SA-0161 smoke test: official (no preload) side of every stage script —
# catches python-layer bugs before the full compat-vs-official battery.
set -uo pipefail
TESTS=/mnt/d/workspace/github/OpenCuda/src/foundation/tests
PY=$HOME/opencuda-venv-manual/bin/python

echo "== stage2 official =="
"$PY" "$TESTS/sa0161_stage2_backend.py" 2>&1 | tail -22
echo "rc=$?"
echo
for b in manual default math flash mem_efficient cudnn; do
    echo "== stage3 $b official =="
    "$PY" "$TESTS/sa0161_stage3_attention.py" "$b" 2>&1 | tail -4
    echo "rc=$?"
done
echo
echo "== stage4 official =="
"$PY" "$TESTS/sa0161_stage4_e2e.py" 2>&1 | tail -20
echo "rc=$?"
