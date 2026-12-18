#!/usr/bin/env bash
# SA-0163: extract the decisive argument patterns from the raw trace.
set -uo pipefail
W="${SA0163_WORK:-$HOME/sa0163-work}"
T="$W/trace_stderr.log"

echo "== GemmEx argument patterns (compute/Atype/Btype/Ctype) =="
grep 'SA0163-TRACE cublasGemmEx handle' "$T" \
    | sed 's/A=0x[0-9a-f]*/A=P/; s/B=0x[0-9a-f]*/B=P/; s/C=0x[0-9a-f]*/C=P/; s/handle=0x[0-9a-f]*/handle=H/' \
    | sort | uniq -c | sort -rn

echo
echo "== GemmStridedBatchedEx argument patterns =="
grep 'SA0163-TRACE cublasGemmStridedBatchedEx handle' "$T" \
    | sed 's/A=0x[0-9a-f]*/A=P/; s/B=0x[0-9a-f]*/B=P/; s/C=0x[0-9a-f]*/C=P/; s/handle=0x[0-9a-f]*/handle=H/' \
    | sort | uniq -c | sort -rn

echo
echo "== Lt DescCreate patterns (compute/scale) =="
grep 'SA0163-TRACE cublasLtMatmulDescCreate' "$T" \
    | sed 's/desc=0x[0-9a-f]*/desc=D/' | sort | uniq -c

echo
echo "== Lt LayoutCreate patterns (type/rows/cols/ld) =="
grep 'SA0163-TRACE cublasLtMatrixLayoutCreate' "$T" \
    | sed 's/layout=0x[0-9a-f]*/layout=L/' | sort | uniq -c

echo
echo "== Lt desc attr values seen (per attr) =="
grep -E 'SA0163-TRACE   desc-attr' "$T" \
    | sed 's/obj=0x[0-9a-f]*/obj=D/; s/ptr=0x[0-9a-f]*/ptr=P/' | sort | uniq -c

echo
echo "== Sgemm_v2 patterns (fp32) =="
grep 'SA0163-TRACE cublasSgemm_v2 handle' "$T" \
    | sed 's/A=0x[0-9a-f]*/A=P/; s/B=0x[0-9a-f]*/B=P/; s/C=0x[0-9a-f]*/C=P/; s/handle=0x[0-9a-f]*/handle=H/' \
    | sort | uniq -c

echo
echo "== SgemmStridedBatched patterns =="
grep 'SA0163-TRACE cublasSgemmStridedBatched handle' "$T" \
    | sed 's/handle=0x[0-9a-f]*/handle=H/' | sort | uniq -c

echo
echo "== MathMode / guard traffic =="
grep -cE 'SA0163-TRACE cublasSetMathMode' "$T"
grep -cE 'SA0163-TRACE cublasGetMathMode' "$T"
grep -E 'SA0163-TRACE cublasSetMathMode' "$T" | sed 's/handle=0x[0-9a-f]*/handle=H/' | sort | uniq -c
echo "-- workspace sizes --"
grep -E 'SA0163-TRACE cublasSetWorkspace_v2' "$T" | grep -o 'bytes=[0-9]*' | sort | uniq -c
echo "-- streams seen --"
grep -E 'SA0163-TRACE cublasSetStream_v2' "$T" | grep -o 'stream=([^)]*)' | sort | uniq -c

echo
echo "== LtMatmul wsBytes + algo patterns =="
grep 'SA0163-TRACE cublasLtMatmul handle' "$T" \
    | sed 's/handle=0x[0-9a-f]*/handle=H/; s/desc=0x[0-9a-f]*/desc=D/; s/A=0x[0-9a-f]*/A=P/; s/Adesc=0x[0-9a-f]*/Ad=L/; s/B=0x[0-9a-f]*/B=P/; s/Bdesc=0x[0-9a-f]*/Bd=L/; s/C=0x[0-9a-f]*/C=P/; s/Cdesc=0x[0-9a-f]*/Cd=L/; s/D=0x[0-9a-f]*/Dp=P/; s/Ddesc=0x[0-9a-f]*/Dd=L/; s/ws=0x[0-9a-f]*/ws=W/; s/stream=([^ ]*)/stream=S/' \
    | sort | uniq -c

echo
echo "== heuristic results =="
grep 'heur\[0\]' "$T" | sort | uniq -c

echo
echo "== GemmEx return codes (all zero?) =="
grep -E 'SA0163-TRACE cublasGemmEx -> ' "$T" | sort | uniq -c
grep -E 'SA0163-TRACE cublasLtMatmul -> ' "$T" | sort | uniq -c
