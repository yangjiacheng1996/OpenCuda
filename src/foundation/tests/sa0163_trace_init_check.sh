#!/usr/bin/env bash
set -uo pipefail
W="${SA0163_WORK:-$HOME/sa0163-work}"
T="$W/trace_stderr.log"
echo "== was cublasLtCreate / LtDestroy / LtGetVersion / SetPointerMode / SmCountTarget / GetVersion_v2 / SgemmEx called at all? =="
for s in cublasLtCreate cublasLtDestroy cublasLtGetVersion cublasSetPointerMode_v2 cublasGetPointerMode_v2 cublasSetSmCountTarget cublasGetSmCountTarget cublasGetVersion_v2 cublasSgemmEx cublasDestroy_v2 cublasGetStream_v2; do
    n=$(grep -c "SA0163-TRACE ${s}[ ]" "$T" || true)
    echo "$s: $n"
done
echo
echo "== init phase (lines before the first SECTION marker) =="
awk '/^=== SECTION/{exit} /SA0163-TRACE/{print}' "$T"
echo
echo "== GetMathMode call sites (context: what precedes) =="
grep -B2 'SA0163-TRACE cublasGetMathMode' "$T" | head -12
echo
echo "== first 6 lines after init (first op) =="
awk '/^=== SECTION mm_fp32 ===/{found=1} found&&/SA0163-TRACE/{print; n++} n>=6{exit}' "$T"
