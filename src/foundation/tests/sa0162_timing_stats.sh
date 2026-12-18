#!/usr/bin/env bash
# SA-0162: OQ-33 timing statistics — sa0161_timing2.py x3 per side.
# SA-0161 "before" reference (llm-feasibility-probe.md §2.4, single run):
#   compat-vs-official per-iter delta: fill +25.5us / softmax +8.4us /
#   add ~0 / cublas ~0 / allocator ~0 (position-dependent O(n) scan).
# This run measures the "after" (registry hash) — 3 runs per side to see
# through timing noise. Informational (not a diff gate).
set -uo pipefail
TESTS="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}/src/foundation/tests"
PY="$HOME/opencuda-venv-manual/bin/python"
COMPAT="$HOME/ocrt-compat-build/libocrt_compat.so"
OUT="$HOME/sa0162-work"
mkdir -p "$OUT"

echo "== nvidia-smi =="
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv

for i in 1 2 3; do
    echo "== timing2 official run $i =="
    "$PY" "$TESTS/sa0161_timing2.py" 3000 > "$OUT/timing2_official_$i.log" 2>&1
    echo "   rc=$?"
    echo "== timing2 compat run $i =="
    LD_PRELOAD="$COMPAT" "$PY" "$TESTS/sa0161_timing2.py" 3000 \
        > "$OUT/timing2_compat_$i.log" 2>&1
    echo "   rc=$?"
done

echo "== delta summary (compat - official, us/iter) =="
for i in 1 2 3; do
    echo "-- run $i"
    paste \
      <(grep per_iter_us "$OUT/timing2_official_$i.log" | awk '{v=$NF; sub("per_iter_us=","",v); print $1, $2, v}') \
      <(grep per_iter_us "$OUT/timing2_compat_$i.log"   | awk '{v=$NF; sub("per_iter_us=","",v); print v}') \
      | awk '{printf "   %-26s off=%6s com=%6s delta=%+6.1f\n", $1" "$2, $3, $4, $4-$3}'
done
echo "== SA-0161 before-reference: fill +25.5 / softmax +8.4 / add ~0 / mm ~0 / empty ~0 =="
