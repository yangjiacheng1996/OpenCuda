#!/usr/bin/env bash
# SA-0161 forensic: WHICH gated symbol does the flash-attention path hit?
# (the one functional gap the battery found: s3 flash → 801 not-supported)
set -uo pipefail
TESTS=/mnt/d/workspace/github/OpenCuda/src/foundation/tests
PY=$HOME/opencuda-venv-manual/bin/python
COMPAT=$HOME/ocrt-compat-build/libocrt_compat.so
WORK=$HOME/sa0161-work
OUT=$WORK/flash_gate_trace.log

{
  echo "== flash probe under compat + OCRT_COMPAT_GATE_TRACE=1 =="
  OCRT_COMPAT_GATE_TRACE=1 LD_PRELOAD="$COMPAT" \
      "$PY" "$TESTS/sa0161_stage3_attention.py" flash 2>&1
  echo "rc=$?"
} > "$OUT" 2>&1
cat "$OUT"
