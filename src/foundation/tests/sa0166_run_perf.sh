#!/usr/bin/env bash
# SA-0166 Stage 3 runner — production-usability performance axis (bounded:
# first-hand probe data, NO deep optimization — SA-0167+).
#
#   P1 GEMM host-call overhead at real LLM shapes (ctypes, no torch):
#      ours (compat cublas pair + compat cudart) vs official wheel (TEST-ONLY)
#   P3 generation throughput on Qwen2.5-1.5B (SA-0165-proven fit):
#      official (TEST-ONLY) vs FULL compat (target)
#
#   P2 (batched single-launch, OQ-39) data already captured by
#   sa0166_run_newops.sh (bmm host/device timing + kernel names + trace-shim
#   entry points) — summarized here from those logs for one-page reading.
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0166_WORK:-$HOME/sa0166-work}"
LOGDIR="$WORK/perf/$(date +%Y%m%d-%H%M%S)"
SP="$(ls -d "$HOME"/opencuda-venv-manual/lib/python3*/site-packages | head -1)"
WHEEL="$SP/nvidia/cu13/lib"
QWEN25="${SA0165_MODEL:-/home/lucy/sa0093/models/Qwen2.5-1.5B-Instruct}"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$LOGDIR"
rc=0
fail() { rc=1; echo "** $1 **"; }
say()  { echo "$@"; }

say "== nvidia-smi (GPU idle check) =="
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv \
    | tee "$LOGDIR/nvidia-smi.csv"
echo

say "== P1: GEMM host-call overhead (ctypes; ours vs official TEST-ONLY) =="
( "$VENV_PY" "$TESTS/sa0166_probe_gemm_host.py" \
    --lt "$CUBLAS163/libcublasLt.so.13" \
    --cublas "$CUBLAS163/libcublas.so.13" \
    --cudart "$CUDART_COMPAT" --tag OURS \
    > "$LOGDIR/p1_gemm_host_ours.log" 2>&1 )
say "ours rc=$?"
grep -E 'CLASSIC|LTENCH|DONE' "$LOGDIR/p1_gemm_host_ours.log" | sed 's/^/   /' || true
( "$VENV_PY" "$TESTS/sa0166_probe_gemm_host.py" \
    --lt "$WHEEL/libcublasLt.so.13" \
    --cublas "$WHEEL/libcublas.so.13" \
    --cudart "$WHEEL/libcudart.so.13" --tag OFFICIAL \
    > "$LOGDIR/p1_gemm_host_official.log" 2>&1 )
say "official rc=$?"
grep -E 'CLASSIC|LTENCH|DONE' "$LOGDIR/p1_gemm_host_official.log" | sed 's/^/   /' || true
[[ -s "$LOGDIR/p1_gemm_host_ours.log" ]] || fail "P1 ours log empty"
grep -q 'GEMM-HOST-TIMING-DONE' "$LOGDIR/p1_gemm_host_ours.log" \
    || fail "P1 ours did not complete"
grep -q 'GEMM-HOST-TIMING-DONE' "$LOGDIR/p1_gemm_host_official.log" \
    || fail "P1 official did not complete"
echo

say "== P3: generation throughput (Qwen2.5-1.5B; official vs FULL compat) =="
( SA0166_STACK=official SA0165_MODEL="$QWEN25" \
    "$VENV_PY" "$TESTS/sa0166_probe_throughput.py" \
    > "$LOGDIR/p3_throughput_official.log" 2>&1 )
say "official rc=$?"
grep -E 'PREFILL|DECODE|GENERATE|loaded|VERDICT' \
    "$LOGDIR/p3_throughput_official.log" | sed 's/^/   /' || true
grep -q 'SA0166-PERF OK' "$LOGDIR/p3_throughput_official.log" \
    || fail "P3 official incomplete"
( SA0166_STACK=full LD_PRELOAD="$PRELOAD" SA0165_MODEL="$QWEN25" \
    "$VENV_PY" "$TESTS/sa0166_probe_throughput.py" \
    > "$LOGDIR/p3_throughput_full.log" 2>&1 )
say "full rc=$?"
grep -E 'PREFILL|DECODE|GENERATE|loaded|VERDICT' \
    "$LOGDIR/p3_throughput_full.log" | sed 's/^/   /' || true
grep -q 'SA0166-PERF OK' "$LOGDIR/p3_throughput_full.log" \
    || fail "P3 full-compat incomplete"
echo

say "== P2 recap (OQ-39 batched launch — from newops battery) =="
NEWOPS="$(ls -dt "$WORK"/newops/*/ 2>/dev/null | head -1)"
if [[ -n "$NEWOPS" ]]; then
    say "   newops logs: $NEWOPS"
    grep -h 'BMM ' "$NEWOPS"/official_bmm.log "$NEWOPS"/full_bmm.log 2>/dev/null \
        | sed 's/^/   /' || true
    grep -hA4 'bmm-fp32-count' "$NEWOPS"/official_bmm.log "$NEWOPS"/full_bmm.log \
        2>/dev/null | grep -E 'gemm_|ampere_|sgemm' | sed 's/^/   kernel: /' || true
else
    say "   (no newops logs found — run sa0166_run_newops.sh first)"
fi
echo

say "== SUMMARY =="
say "logs: $LOGDIR"
if [[ $rc -eq 0 ]]; then
    say "VERDICT: SA0166-PERF BATTERY PASS (data captured)"
else
    say "VERDICT: SA0166-PERF BATTERY FAIL (see ** lines)"
fi
exit $rc
