#!/usr/bin/env bash
# SA-0170 runner — pipelined GEMM A/B bit-identity + admission-gate
# kernel audit.  Three processes (the env switch is cached per process):
#   OCRT_C163_PIPE=0  inherited kernel (SA-0163 behavior)
#   OCRT_C163_PIPE=2  pipe-64 only (small dispatch OFF)
#   OCRT_C163_PIPE=1  pipe + small dispatch (default, unset-equivalent)
# Verdicts: (a) digest identity across the three modes per case = the
# pipelined kernel is BIT-IDENTICAL to the inherited one; (b) rel vs CPU
# reference within tolerance (no FAIL lines); (c) profiler kernel names
# prove the admission gate (aligned -> c163_gemm_pipe_*, small -> *_32,
# unaligned -> inherited fallback).
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0170_WORK:-$HOME/sa0170-work}"
LOGDIR="$WORK/pipeab/$(date +%Y%m%d-%H%M%S)"
PROBE="$TESTS/sa0170_probe_pipe_ab.py"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$LOGDIR"
rc=0
fail() { rc=1; echo "** $1 **"; }
say()  { echo "$@"; }

say "== nvidia-smi (GPU idle check) =="
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv \
    | tee "$LOGDIR/nvidia-smi.csv"
echo
say "== artifacts (md5) =="
md5sum "$CUDART_COMPAT" "$CUBLAS163/libcublas.so.13" \
       "$CUBLAS163/libcublasLt.so.13" \
       "$CUBLAS163/kernels163/gemm163_pipe.cubin" | tee "$LOGDIR/artifacts.md5"
echo

for mode in 0 2 1; do
    say "== run OCRT_C163_PIPE=$mode (FULL compat) =="
    ( env OCRT_C163_PIPE="$mode" LD_PRELOAD="$PRELOAD" \
        "$VENV_PY" "$PROBE" --suite ab > "$LOGDIR/pipeab_mode$mode.log" 2>&1 )
    r=$?
    say "   rc=$r"
    grep -E 'SANITY|FAIL|S170-PIPEAB-DONE' "$LOGDIR/pipeab_mode$mode.log" \
        | sed 's/^/   /' || true
    grep -q 'S170-PIPEAB-DONE' "$LOGDIR/pipeab_mode$mode.log" \
        || fail "mode$mode incomplete"
    grep -c ' FAIL' "$LOGDIR/pipeab_mode$mode.log" | sed 's/^/   FAIL lines: /'
    [[ "$(grep -c ' FAIL' "$LOGDIR/pipeab_mode$mode.log")" == "0" ]] \
        || fail "mode$mode has FAIL cases"
done
echo

# ---- digest identity across modes -------------------------------------------
say "== digest identity (mode0 | mode2 | mode1) =="
dtab() { grep -E '^ABPIPE ' "$1" | awk '{
        key=$2"|"$3"|"$4"|"$5"|"$6"|"$7;
        d=$8; sub(/digest=/,"",d);
        print key, d}' | sort; }
dtab "$LOGDIR/pipeab_mode0.log" > "$LOGDIR/dig0.txt"
dtab "$LOGDIR/pipeab_mode2.log" > "$LOGDIR/dig2.txt"
dtab "$LOGDIR/pipeab_mode1.log" > "$LOGDIR/dig1.txt"
n_cases="$(wc -l < "$LOGDIR/dig0.txt")"
same_02="$(comm -12 "$LOGDIR/dig0.txt" "$LOGDIR/dig2.txt" | wc -l)"
same_01="$(comm -12 "$LOGDIR/dig0.txt" "$LOGDIR/dig1.txt" | wc -l)"
say "cases: $n_cases   mode0==mode2: $same_02/$n_cases   mode0==mode1: $same_01/$n_cases"
if [[ "$same_02" == "$n_cases" && "$same_01" == "$n_cases" ]]; then
    say "VERDICT-A: BIT-IDENTICAL (pipe == inherited, all modes, all cases)"
else
    fail "digest divergence between modes"
    diff "$LOGDIR/dig0.txt" "$LOGDIR/dig1.txt" | head -20
fi
echo

# ---- admission-gate kernel audit --------------------------------------------
say "== admission-gate kernel audit (PIPE unset = default ON) =="
( LD_PRELOAD="$PRELOAD" "$VENV_PY" "$PROBE" --suite kernels \
    > "$LOGDIR/pipeab_kernels.log" 2>&1 )
say "   rc=$?"
grep -E 'ABPIPE-KERNELS' "$LOGDIR/pipeab_kernels.log" | sed 's/^/   /' || true

k_has() { # k_has <caseclass> <substring>
    grep -E "^ABPIPE-KERNELS $1 " "$LOGDIR/pipeab_kernels.log" \
        | grep -q "$2"
}
k_has aligned-tn      "c163_gemm_pipe_bf16_64" \
    && say "  aligned-tn      -> pipe64  OK" \
    || fail "aligned-tn did not use pipe64"
k_has small-dispatch  "c163_gemm_pipe_bf16_32" \
    && say "  small-dispatch  -> pipe32  OK" \
    || fail "small-dispatch did not use pipe32"
k_has unaligned-reject "gemm_bf16_f32acc" \
    && say "  unaligned-reject -> inherited fallback  OK" \
    || fail "unaligned case did not fall back to inherited kernel"
if grep -E "^ABPIPE-KERNELS unaligned-reject " "$LOGDIR/pipeab_kernels.log" \
     | grep -q "c163_gemm_pipe"; then
    fail "unaligned case used a pipe kernel (admission gate leak)"
fi
echo

say "== SUMMARY =="
say "logs: $LOGDIR"
if [[ $rc -eq 0 ]]; then
    say "VERDICT: SA0170-PIPEAB PASS (bit-identity + tolerance + admission gate)"
else
    say "VERDICT: SA0170-PIPEAB FAIL (see ** lines)"
fi
exit $rc
