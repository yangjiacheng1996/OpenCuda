#!/usr/bin/env bash
# SA-0173 — deep-opt variant A/B battery: bit-identity across ALL pipe
# modes + kernel census + the SA-0170 32-case battery re-run verbatim on
# the new modes (regression gate).
#
# Modes: OCRT_C163_PIPE = 0 (inherited) / 1 (pipe64+small, default) /
# 2 (pipe64) / 3 (pipe3 3-stage) / 4 (pipeL 128x64 large tile).
# Every mode is a SEPARATE process (the env is cached per process).
#
# Gates:
#   G1: sa0173 deep-AB digests IDENTICAL across modes 0/1/2/3/4 + rel OK;
#   G2: sa0170 32-case digests IDENTICAL across modes 0/1/2/3/4 + rel OK
#       (the SA-0170 regression battery, verbatim, extended to new modes);
#   G3: kernel census — mode 0 -> inherited gemm_*_f32acc; mode 1/2 ->
#       c163_gemm_pipe_*_64; mode 3 -> c163_gemm_pipe3_*_64; mode 4 ->
#       c163_gemm_pipeL_*_128x64; small-grid -> pipe_*_32 (modes 1/3/4);
#       unaligned -> inherited (admission reject).
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0173_WORK:-$HOME/sa0173-work}"
RUN="$WORK/deepab/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

say() { echo "$@" | tee -a "$RUN/runner_console.log"; }

say "== SA-0173 deep-AB battery — modes 0/1/2/3/4 =="
say "run dir: $RUN"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv | tee "$RUN/nvidia-smi.csv"
md5sum "$CUBLAS163/libcublas.so.13" "$CUBLAS163/libcublasLt.so.13" \
       "$CUBLAS163/kernels163/gemm163_pipe.cubin" | tee "$RUN/artifacts.md5"
echo

rc=0
# ---- G1 + G2: digest batteries per mode (ab suites of both probes) ----
# NOTE: OK-line counts via command substitution — xargs CANNOT call the
# shell function `say` (first-run defect, fixed post-run; gates were
# unaffected: they compute via grep/diff directly).
for mode in 0 1 2 3 4; do
    say "-- mode $mode: sa0173 deep-AB --"
    ( LD_PRELOAD="$PRELOAD" OCRT_C163_PIPE=$mode \
        "$VENV_PY" "$TESTS/sa0173_probe_deep_ab.py" --suite ab \
      > "$RUN/deepab_mode${mode}.log" 2>&1 ) || { say "   !! rc!=0"; rc=1; }
    n_deep="$(grep -c ' OK$' "$RUN/deepab_mode${mode}.log")"
    say "   OK lines: $n_deep"
    grep -v ' OK$' "$RUN/deepab_mode${mode}.log" | grep '^ABDEEP ' | head -3 | sed 's/^/   BAD: /'

    say "-- mode $mode: sa0170 32-case battery (verbatim) --"
    ( LD_PRELOAD="$PRELOAD" OCRT_C163_PIPE=$mode \
        "$VENV_PY" "$TESTS/sa0170_probe_pipe_ab.py" --suite ab \
      > "$RUN/pipeab_mode${mode}.log" 2>&1 ) || { say "   !! rc!=0"; rc=1; }
    n_pipe="$(grep -c ' OK$' "$RUN/pipeab_mode${mode}.log")"
    say "   OK lines: $n_pipe"
    grep -v ' OK$' "$RUN/pipeab_mode${mode}.log" | grep '^ABPIPE ' | head -3 | sed 's/^/   BAD: /'
done

say ""
say "== G1: sa0173 digest identity across modes =="
# line format: ABDEEP <case> <dtype> <route> m= n= k= digest=<h> rel=<r> OK
# -> compare ($2 case, $8 digest)
for mode in 1 2 3 4; do
    grep '^ABDEEP ' "$RUN/deepab_mode0.log" | awk '{print $2, $8}' | sort > "$RUN/g1_mode0.txt"
    grep '^ABDEEP ' "$RUN/deepab_mode${mode}.log" | awk '{print $2, $8}' | sort > "$RUN/g1_mode${mode}.txt"
    if diff -q "$RUN/g1_mode0.txt" "$RUN/g1_mode${mode}.txt" > /dev/null; then
        say "   mode0 == mode${mode}: PASS"
    else
        say "   mode0 != mode${mode}: FAIL"
        diff "$RUN/g1_mode0.txt" "$RUN/g1_mode${mode}.txt" | head -6 | sed 's/^/     /'
        rc=1
    fi
done

say "== G2: sa0170 32-case digest identity across modes =="
for mode in 1 2 3 4; do
    grep '^ABPIPE ' "$RUN/pipeab_mode0.log" | awk '{print $2, $8}' | sort > "$RUN/g2_mode0.txt"
    grep '^ABPIPE ' "$RUN/pipeab_mode${mode}.log" | awk '{print $2, $8}' | sort > "$RUN/g2_mode${mode}.txt"
    if diff -q "$RUN/g2_mode0.txt" "$RUN/g2_mode${mode}.txt" > /dev/null; then
        say "   mode0 == mode${mode}: PASS"
    else
        say "   mode0 != mode${mode}: FAIL"
        diff "$RUN/g2_mode0.txt" "$RUN/g2_mode${mode}.txt" | head -6 | sed 's/^/     /'
        rc=1
    fi
done

say "== G2b: sa0170 case count (expect 32 OK per mode) =="
for mode in 0 1 2 3 4; do
    n_ok="$(grep -c ' OK$' "$RUN/pipeab_mode${mode}.log")"
    if [[ "$n_ok" == "32" ]]; then
        say "   mode${mode}: 32/32 OK"
    else
        say "   mode${mode}: $n_ok/32 — FAIL"
        rc=1
    fi
done

# ---- G3: kernel census per mode ----
say "== G3: kernel census (profiler names per mode) =="
for mode in 0 1 2 3 4; do
    ( LD_PRELOAD="$PRELOAD" OCRT_C163_PIPE=$mode \
        "$VENV_PY" "$TESTS/sa0173_probe_deep_ab.py" --suite kernels \
      > "$RUN/census_mode${mode}.log" 2>&1 ) || { say "   !! census mode${mode} rc!=0"; rc=1; }
    say "-- mode $mode --"
    grep '^ABDEEP-KERNELS' "$RUN/census_mode${mode}.log" | sed 's/^/   /'
done

# census assertions
census_check() { # census_check <mode> <caseclass> <expected-substring>
    local mode="$1" cls="$2" expect="$3"
    if grep "^ABDEEP-KERNELS ${cls} " "$RUN/census_mode${mode}.log" | grep -q "$expect"; then
        say "   census mode${mode} ${cls} contains '${expect}': PASS"
    else
        say "   census mode${mode} ${cls} MISSING '${expect}': FAIL"
        rc=1
    fi
}
census_check 0 big-grid "gemm_bf16_f32acc"
census_check 1 big-grid "c163_gemm_pipe_bf16_64"
census_check 2 big-grid "c163_gemm_pipe_bf16_64"
census_check 3 big-grid "c163_gemm_pipe3_bf16_64"
census_check 4 big-grid "c163_gemm_pipeL_bf16_128x64"
census_check 1 small-grid "c163_gemm_pipe_bf16_32"
census_check 3 small-grid "c163_gemm_pipe_bf16_32"
census_check 4 small-grid "c163_gemm_pipe_bf16_32"
census_check 4 unaligned-reject "gemm_bf16_f32acc"

say ""
if [[ $rc -eq 0 ]]; then
    say "VERDICT: SA0173-DEEPAB PASS"
else
    say "VERDICT: SA0173-DEEPAB FAIL"
fi
say "logs: $RUN"
exit $rc
