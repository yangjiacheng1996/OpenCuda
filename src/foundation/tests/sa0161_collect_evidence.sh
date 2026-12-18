#!/usr/bin/env bash
# SA-0161: collect log md5s + key evidence excerpts for the report.
set -uo pipefail
WORK=$HOME/sa0161-work
RUN1=$WORK/runs/20261218-163926   # full battery
RUN2=$WORK/runs/20261218-164448   # stage1b final
OUT=$WORK/evidence_summary.txt
{
    echo "== battery run: $RUN1 =="
    md5sum "$RUN1"/*.log 2>/dev/null
    echo
    echo "== stage1b run: $RUN2 =="
    md5sum "$RUN2"/*.log 2>/dev/null
    echo
    echo "== s4_compat E5 provenance (cudnn_graph under compat?) =="
    grep -A12 '\[E5\]' "$RUN1/s4_e2e_compat.log"
    echo
    echo "== s3 default backend note: which routes mapped cudnn_graph =="
    grep -l 'cudnn_graph' "$RUN1"/*.log 2>/dev/null || echo "(none in battery logs)"
    echo
    echo "== timing logs =="
    cat "$RUN1/timing_official.log"
    echo "---"
    cat "$RUN1/timing_compat.log"
    echo
    echo "== flash gate trace (the one functional gap) =="
    grep -E 'GATE|AcceleratorError|cudaFuncSetAttribute' "$WORK/flash_gate_trace.log"
    echo
    echo "== compat .so md5 =="
    md5sum "$HOME/ocrt-compat-build/libocrt_compat.so"
} > "$OUT" 2>&1
cat "$OUT"
