#!/usr/bin/env bash
# SA-0167 Stage 2 runner — prefill GEMM efficiency root cause (bounded).
#
#   official (TEST-ONLY, no preload)  vs  FULL compat (LD_PRELOAD trio)
#   on the model-faithful prefill shapes + scaling series + attn bmm +
#   kernel-name audit.  Output = side-by-side device-time table + ratio
#   (the root-cause evidence for the SA-0168 plan; NOT closing the gap).
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0167_WORK:-$HOME/sa0167-work}"
LOGDIR="$WORK/prefill/$(date +%Y%m%d-%H%M%S)"
PROBE="$TESTS/sa0167_probe_prefill_gemm.py"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$LOGDIR"
rc=0
fail() { rc=1; echo "** $1 **"; }
say()  { echo "$@"; }

say "== nvidia-smi (GPU idle check) =="
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv \
    | tee "$LOGDIR/nvidia-smi.csv"
echo

say "== official (TEST-ONLY control) =="
( "$VENV_PY" "$PROBE" --suite all > "$LOGDIR/prefill_official.log" 2>&1 )
say "rc=$?"
grep -cE '^PGEMM' "$LOGDIR/prefill_official.log" | sed 's/^/   PGEMM lines: /' || true
grep -E 'SANITY|S167-PREFILL-DONE' "$LOGDIR/prefill_official.log" | sed 's/^/   /' || true
grep -q 'S167-PREFILL-DONE' "$LOGDIR/prefill_official.log" || fail "official incomplete"
echo

say "== FULL compat =="
( LD_PRELOAD="$PRELOAD" "$VENV_PY" "$PROBE" --suite all \
    > "$LOGDIR/prefill_compat.log" 2>&1 )
say "rc=$?"
grep -cE '^PGEMM' "$LOGDIR/prefill_compat.log" | sed 's/^/   PGEMM lines: /' || true
grep -E 'SANITY|S167-PREFILL-DONE' "$LOGDIR/prefill_compat.log" | sed 's/^/   /' || true
grep -q 'S167-PREFILL-DONE' "$LOGDIR/prefill_compat.log" || fail "compat incomplete"
echo

# ---- side-by-side table ------------------------------------------------------
# PGEMM line: $1=PGEMM $2=family $3=dtype $4=route $5=m= $6=n= $7=k=
#             $8=dev_us= $9=tflops=
# join key = single pipe-joined field (family|dtype|route|m|n|k)
say "== device-time table (official | compat | ratio) =="
tab() { # $1=log -> "key us" (sorted by key)
    grep -E '^PGEMM' "$1" | awk '{
        us=$8; sub(/dev_us=/,"",us);
        print $2"|"$3"|"$4"|"$5"|"$6"|"$7, us}' | sort
}
tab "$LOGDIR/prefill_official.log" > "$LOGDIR/tab_official.txt"
tab "$LOGDIR/prefill_compat.log"   > "$LOGDIR/tab_compat.txt"
join "$LOGDIR/tab_official.txt" "$LOGDIR/tab_compat.txt" \
    | awk '{k=$1; gsub(/\|/," ",k); ratio=$3/$2;
            printf "%-46s off=%9.1fus  compat=%9.1fus  ratio=%6.2fx\n", k, $2, $3, ratio}' \
    | tee "$LOGDIR/table.txt"
echo

say "== TFLOPS achieved (official | compat) =="
tfl() { grep -E '^PGEMM' "$1" | awk '{tf=$9; sub(/tflops=/,"",tf);
        print $2"|"$3"|"$4"|"$5"|"$6"|"$7, tf}' | sort; }
join <(tfl "$LOGDIR/prefill_official.log") \
     <(tfl "$LOGDIR/prefill_compat.log") \
    | awk '{k=$1; gsub(/\|/," ",k);
            printf "%-46s off=%8.2f  compat=%8.2f TFLOPS\n", k, $2, $3}' \
    | tee "$LOGDIR/tflops.txt"
echo

say "== kernel names (compat side) =="
grep -A20 'PROF kernel/aten events' "$LOGDIR/prefill_compat.log" | sed 's/^/   /' || true
echo
say "== kernel names (official side; may be empty = OQ-46 family) =="
grep -A20 'PROF kernel/aten events' "$LOGDIR/prefill_official.log" | sed 's/^/   /' || true
echo

say "== SUMMARY =="
say "logs: $LOGDIR"
say "table: $LOGDIR/table.txt"
if [[ $rc -eq 0 ]]; then
    say "VERDICT: SA0167-PREFILL DATA CAPTURED (root-cause evidence for SA-0168)"
else
    say "VERDICT: SA0167-PREFILL FAIL (see ** lines)"
fi
exit $rc
