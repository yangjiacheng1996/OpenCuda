#!/usr/bin/env bash
# SA-0163 Stage-1 trace runner (TEST-ONLY observation):
#   build the trace shim, run the workload against the OFFICIAL cublas stack
#   under LD_PRELOAD, slice the per-op call trace, summarize classic vs Lt.
#
# Usage (inside WSL Ubuntu-24.04):  bash sa0163_run_trace.sh
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
WORK="${SA0163_WORK:-$HOME/sa0163-work}"
TESTS="$REPO/src/foundation/tests"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
SP="$(ls -d "$HOME"/opencuda-venv-manual/lib/python3*/site-packages | head -1)"
# the shim dlopens the OFFICIAL wheel libs by path (RTLD_NEXT cannot see
# them — they live in libtorch_cuda's RTLD_LOCAL group; measured)
export SA0163_WHEEL_LIBDIR="$SP/nvidia/cu13/lib"
mkdir -p "$WORK"

echo "== build trace shim (TEST-ONLY; versioned defs — torch refs are @-versioned) =="
gcc -std=gnu11 -Wall -Wextra -O2 -fPIC -shared \
    -Wl,--version-script="$TESTS/sa0163_trace_shim.map" \
    -o "$WORK/libsa0163_trace_shim.so" "$TESTS/sa0163_trace_shim.c" \
    -ldl -pthread || exit 2
echo "shim: $WORK/libsa0163_trace_shim.so"
readelf -V "$WORK/libsa0163_trace_shim.so" | grep -A3 'Version definition\|Name: libcublas' | head -12

echo "== nvidia-smi (GPU idle check) =="
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv

echo "== run workload under trace shim (OFFICIAL cublas — TEST-ONLY) =="
( LD_PRELOAD="$WORK/libsa0163_trace_shim.so" \
    "$VENV_PY" "$TESTS/sa0163_trace_workload.py" \
    > "$WORK/trace_stdout.log" 2> "$WORK/trace_stderr.log" )
rc=$?
echo "rc=$rc"
tail -3 "$WORK/trace_stdout.log"

echo
echo "== per-section symbol histogram (call lines only; skip '-> ret' echoes) =="
awk '
    /^=== SECTION/ { sec=$3 }
    /SA0163-TRACE/ {
        line=$0
        sub(/^SA0163-TRACE /,"",line)
        if (line ~ /^ /) next            /* continuation lines */
        sym=line; sub(/ .*/,"",sym)
        nxt=line; sub(/^[^ ]* */,"",nxt); split(nxt,b," ")
        if (b[1] == "->") next           /* return echo of a call line */
        count[sec "|" sym]++
    }
    END {
        for (k in count) { split(k,a,"|"); printf "%-22s %-38s %d\n", a[1], a[2], count[k] }
    }' "$WORK/trace_stderr.log" | sort

echo
echo "== global symbol counts (call lines only) =="
awk '/SA0163-TRACE/ {
        line=$0; sub(/^SA0163-TRACE /,"",line)
        if (line ~ /^ /) next
        sym=line; sub(/ .*/,"",sym)
        nxt=line; sub(/^[^ ]* */,"",nxt); split(nxt,b," ")
        if (b[1] == "->") next
        print sym
     }' "$WORK/trace_stderr.log" | sort | uniq -c | sort -rn

echo
echo "== classic vs Lt verdict inputs =="
for pat in cublasGemmEx cublasLtMatmul cublasSgemm cublasGemmStridedBatchedEx; do
    n=$(grep -c "SA0163-TRACE ${pat} " "$WORK/trace_stderr.log" || true)
    echo "$pat calls: $n"
done
