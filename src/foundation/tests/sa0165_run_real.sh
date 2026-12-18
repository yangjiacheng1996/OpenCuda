#!/usr/bin/env bash
# SA-0165 Stage 4 runner — REAL-weight inference (Qwen2.5-1.5B-Instruct,
# local weights — NO download) on the own full stack.
#
# Runs: official control (TEST-ONLY) / FULL compat (THE TARGET) / CPU fp32
# oracle / gate-trace under FULL — then cross-compares:
#   - REAL tokens: official == compat == cpu (confident real predictions;
#     a flip is diagnosed, not a mystery);
#   - R1 prefill digests: official vs compat (bf16 rounding absorbs fp32
#     accumulation-order noise — bit-identity expected, reported honestly);
#   - A1 maps: compat run zero official cublas/cudart + own stack + driver;
#   - gate trace: zero GATE hits on the Qwen2 path (RoPE/RMSNorm/SiLU/GQA/
#     SDPA — new op families beyond the GPT-2 battery).
#
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/tests/sa0165_run_real.sh
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
CB_SO="$CUBLAS163/libcublas.so.13"
CLT_SO="$CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0165_WORK:-$HOME/sa0165-work}"
LOGDIR="$WORK/real/$(date +%Y%m%d-%H%M%S)"
REAL="$TESTS/sa0165_real_model.py"

mkdir -p "$LOGDIR"
rc=0
fail() { rc=1; echo "** $1 **"; }
say()  { echo "$@"; }

say "== nvidia-smi (confirm GPU idle before running) =="
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv \
    | tee "$LOGDIR/nvidia-smi.csv"
echo
say "== artifacts (md5) =="
md5sum "$CUDART_COMPAT" "$CB_SO" "$CLT_SO" | tee "$LOGDIR/artifacts.md5"
echo

say "== run 1: official control (TEST-ONLY; no preload) =="
( SA0165_STACK=official "$VENV_PY" "$REAL" --mode gpu \
    > "$LOGDIR/real_official.log" 2>&1 )
rco=$?
say "rc=$rco"
grep -E 'R2-P[01]-TEXT|VERDICT' "$LOGDIR/real_official.log" | sed 's/^/   /' || true
[[ $rco -ne 0 ]] && fail "official run non-zero exit"
echo

say "== run 2: FULL compat (THE TARGET) =="
( SA0165_STACK=full LD_PRELOAD="$CUDART_COMPAT $CB_SO $CLT_SO" \
    "$VENV_PY" "$REAL" --mode gpu > "$LOGDIR/real_full.log" 2>&1 )
rcf=$?
say "rc=$rcf"
grep -E 'R2-P[01]-TEXT|R4-OFFICIAL|R4-OWN|R4-DRIVER|VERDICT' \
    "$LOGDIR/real_full.log" | sed 's/^/   /' || true
[[ $rcf -ne 0 ]] && fail "FULL-compat run non-zero exit"
echo

say "== run 3: CPU fp32 oracle (no GPU compute; no preload) =="
( SA0165_STACK=official "$VENV_PY" "$REAL" --mode cpu \
    > "$LOGDIR/real_cpu.log" 2>&1 )
rcc=$?
say "rc=$rcc"
grep -E 'R2-P[01]-TEXT|VERDICT' "$LOGDIR/real_cpu.log" | sed 's/^/   /' || true
[[ $rcc -ne 0 ]] && fail "CPU oracle run non-zero exit"
echo

say "== run 4: gate trace under FULL compat (expect ZERO gate hits) =="
( SA0165_STACK=full OCRT_COMPAT_GATE_TRACE=1 \
    LD_PRELOAD="$CUDART_COMPAT $CB_SO $CLT_SO" \
    "$VENV_PY" "$REAL" --mode gpu > "$LOGDIR/real_full_gatetrace.log" 2>&1 )
rcg=$?
say "rc=$rcg"
if grep -qE 'GATE' "$LOGDIR/real_full_gatetrace.log"; then
    grep -E 'GATE' "$LOGDIR/real_full_gatetrace.log" | head -10 | sed 's/^/   /' || true
    fail "gate trace: gate hit(s) on the Qwen2 real-model path"
else
    say "gate trace: ZERO gate hits (Qwen2 path fully covered)"
fi
grep -E 'VERDICT' "$LOGDIR/real_full_gatetrace.log" | sed 's/^/   /' || true
echo

say "== comparison =="
tokline() { grep -h 'REAL-TOKENS' "$1" | sort; }
if diff <(tokline "$LOGDIR/real_official.log") \
       <(tokline "$LOGDIR/real_full.log")  > /dev/null 2>&1 \
   && diff <(tokline "$LOGDIR/real_official.log") \
           <(tokline "$LOGDIR/real_cpu.log")    > /dev/null 2>&1; then
    say "REAL tokens: IDENTICAL across official / FULL-compat / CPU-fp32"
    tokline "$LOGDIR/real_official.log" | sed 's/^/   /'
else
    fail "REAL tokens DIVERGE (see real_*.log)"
fi
d_off="$(grep -h 'DIGEST R1P' "$LOGDIR/real_official.log" | sort)"
d_full="$(grep -h 'DIGEST R1P' "$LOGDIR/real_full.log" | sort)"
if [[ "$d_off" == "$d_full" ]]; then
    say "R1 prefill digests: official == FULL-compat (bit-identical bf16 —"
    say "   coarse bf16 rounding absorbs fp32 accumulation-order noise;"
    say "   reported as bonus, tolerance layer is the gate)"
else
    say "R1 prefill digests: official != FULL-compat (last-bit bf16 flips —"
    say "   DATA, within tolerance layer; near-tie diagnostics above)"
    diff <(echo "$d_off") <(echo "$d_full") | sed 's/^/   /' || true
fi
echo

say "== SUMMARY =="
say "logs: $LOGDIR"
if [[ $rc -eq 0 ]]; then
    say "VERDICT: SA0165-REAL-MODEL BATTERY PASS"
else
    say "VERDICT: SA0165-REAL-MODEL BATTERY FAIL (see ** lines above)"
fi
exit $rc
