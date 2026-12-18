#!/usr/bin/env bash
# SA-0161: stage1b (LLM-scale shapes) official-vs-compat + cublasLt logging
# attempt (the cublas API-trace fallback — CUBLAS_LOGINFO_DBG was empty).
set -uo pipefail
TESTS=/mnt/d/workspace/github/OpenCuda/src/foundation/tests
PY=$HOME/opencuda-venv-manual/bin/python
COMPAT=$HOME/ocrt-compat-build/libocrt_compat.so
WORK=$HOME/sa0161-work
RUN=$WORK/runs/$(date +%Y%m%d-%H%M%S)
mkdir -p "$RUN"
echo "== run dir: $RUN =="

echo "== stage1b official =="
"$PY" "$TESTS/sa0161_stage1b_llm_shapes.py" > "$RUN/s1b_official.log" 2>&1
echo "rc=$?"
echo "== stage1b compat =="
LD_PRELOAD="$COMPAT" "$PY" "$TESTS/sa0161_stage1b_llm_shapes.py" \
    > "$RUN/s1b_compat.log" 2>&1
echo "rc=$?"
if diff "$RUN/s1b_official.log" "$RUN/s1b_compat.log" \
    > "$RUN/s1b_diff.txt" 2>&1; then
    echo "stage1b DIFF: IDENTICAL"
else
    echo "stage1b DIFF: DIVERGENCE"
    cat "$RUN/s1b_diff.txt"
fi
echo "--- stage1b verdicts ---"
grep -hE 'VERDICT|EXC' "$RUN"/s1b_*.log | sort | uniq -c

echo
echo "== cublasLt logging attempt (CUBLASLT_LOG_*) =="
( CUBLASLT_LOG_LEVEL=5 CUBLASLT_LOG_MASK=32 CUBLASLT_LOG_FILE="$RUN/cublaslt_trace.log" \
    "$PY" "$TESTS/sa0161_stage1_gemm.py" > "$RUN/lt_trace_run.log" 2>&1 )
echo "rc=$?"
if [[ -s "$RUN/cublaslt_trace.log" ]]; then
    echo "cublasLt trace lines: $(wc -l < "$RUN/cublaslt_trace.log")"
    head -20 "$RUN/cublaslt_trace.log"
else
    echo "(empty — CUBLASLT_LOG_* not active in this wheel build)"
fi
