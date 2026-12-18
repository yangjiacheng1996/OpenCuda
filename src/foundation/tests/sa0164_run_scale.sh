#!/usr/bin/env bash
# SA-0164 Stage C battery — FULLER LLM load on the own full stack (stretch).
#
# Same four-config layer isolation as Stage A (A official / B cublas-pair /
# C FULL / D cudart), applied to the scaled hand-built transformer
# (4 layers, DIM=256, FFN=1024, 24-token fp32 greedy decode; fp16/bf16
# FLASH variants) + A1 dual-criteria + gate trace.
#
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/tests/sa0164_run_scale.sh
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
CB_SO="$CUBLAS163/libcublas.so.13"
CLT_SO="$CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0164_WORK:-$HOME/sa0164-work}"
LOGDIR="$WORK/runs/$(date +%Y%m%d-%H%M%S)"
E2E="$TESTS/sa0164_e2e_scale.py"

mkdir -p "$LOGDIR"
rc=0
fail() { rc=1; echo "** $1 **"; }
say()  { echo "$@"; }

for f in "$CUDART_COMPAT" "$CB_SO" "$CLT_SO"; do
    if [[ ! -f "$f" ]]; then
        echo "MISSING artifact: $f" >&2
        exit 2
    fi
done

say "== nvidia-smi (confirm GPU idle before running) =="
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv \
    | tee "$LOGDIR/nvidia-smi.csv"
echo

say "== Stage C runs (A official / B cublas-pair / C FULL / D cudart) =="
run_cfg() { # <tag> <stack-name> <preload-or-empty>
    local tag="$1" stack="$2" preload="$3"
    echo "-- config $tag (stack=$stack) --"
    if [[ -n "$preload" ]]; then
        ( SA0164_STACK="$stack" LD_PRELOAD="$preload" \
            "$VENV_PY" "$E2E" > "$LOGDIR/${tag}.log" 2>&1 )
    else
        ( SA0164_STACK="$stack" \
            "$VENV_PY" "$E2E" > "$LOGDIR/${tag}.log" 2>&1 )
    fi
    local rcx=$?
    echo "   rc=$rcx"
    grep -E 'VERDICT|S5-' "$LOGDIR/${tag}.log" | sed 's/^/   /' || true
    if [[ $rcx -ne 0 ]]; then
        fail "config $tag non-zero exit"
    fi
    local npass
    npass="$(grep -c '] OK' "$LOGDIR/${tag}.log" || true)"
    if [[ "$npass" != "6" ]]; then
        fail "config $tag PASS count=$npass (expect 6)"
    fi
}
run_cfg A official ""
run_cfg B cublas "$CB_SO $CLT_SO"
run_cfg C full "$CUDART_COMPAT $CB_SO $CLT_SO"
run_cfg D cudart "$CUDART_COMPAT"
echo

say "== A1-LDDEBUG under FULL compat (Stage C) =="
( SA0164_STACK=full LD_PRELOAD="$CUDART_COMPAT $CB_SO $CLT_SO" LD_DEBUG=libs \
    "$VENV_PY" "$E2E" > "$LOGDIR/C_lddebug.log" 2>&1 ) \
    || echo "   (LD_DEBUG run exited non-zero — verdicts below)"
# HARD checks: the dedup-able official family must not appear AT ALL (not
# even as search attempts — soname dedup satisfies the NEEDED before any
# search).  cudnn is REPORT-ONLY: DT_NEEDED structural (mapped in every
# run incl. the official control — SA-0164 finding); its "trying file"
# lines under nvidia/cu13 are RUNPATH search attempts for the dlopen'd
# cudnn_graph (file absent there — the successful init is under
# nvidia/cudnn/lib), NOT a cu13 load.  First-draft hard-fail on cudnn was
# a FALSE RED (SA-0162 pitfall-8 class: verdict logic is also a testee —
# fixed at the root, not hand-waved green).
if grep -q 'nvidia/cu13/lib/libcublas' "$LOGDIR/C_lddebug.log"; then
    grep 'nvidia/cu13/lib/libcublas' "$LOGDIR/C_lddebug.log" | head -5
    fail "A1-LDDEBUG: official cublas path in the loader log"
else
    say "A1-LDDEBUG: no official cublas path in the loader log (soname dedup confirmed)"
fi
if grep -q 'nvidia/cu13/lib/libcudart' "$LOGDIR/C_lddebug.log"; then
    grep 'nvidia/cu13/lib/libcudart' "$LOGDIR/C_lddebug.log" | head -5
    fail "A1-LDDEBUG: official cudart path in the loader log"
else
    say "A1-LDDEBUG: no official cudart path in the loader log (soname dedup confirmed)"
fi
say "cudnn in the loader log (STRUCTURAL — torch DT_NEEDED, report-only):"
say "  successful init lines:"
grep -E 'calling init.*libcudnn' "$LOGDIR/C_lddebug.log" | sed 's/^/    /' || true
say "  'trying file' search attempts under nvidia/cu13 (harmless — absent there):"
grep -E 'trying file.*nvidia/cu13/lib/libcudnn' "$LOGDIR/C_lddebug.log" | head -3 | sed 's/^/    /' || true
echo

say "== gate trace under FULL compat (Stage C; expect ZERO gate hits) =="
( SA0164_STACK=full OCRT_COMPAT_GATE_TRACE=1 \
    LD_PRELOAD="$CUDART_COMPAT $CB_SO $CLT_SO" \
    "$VENV_PY" "$E2E" > "$LOGDIR/C_gatetrace.log" 2>&1 ) \
    || echo "   (gatetrace run exited non-zero — verdicts below)"
if grep -qE 'GATE' "$LOGDIR/C_gatetrace.log"; then
    grep -E 'GATE' "$LOGDIR/C_gatetrace.log" | head -10 | sed 's/^/   /' || true
    fail "gate trace: gate hit(s) on the Stage-C LLM path"
else
    say "gate trace: ZERO gate hits"
fi
echo

say "== cross-run token comparison (Stage C) =="
for tag in A B C D; do
    grep -h 'S2-TOKENS\|S3-TOKENS\|S4-TOKENS' "$LOGDIR/${tag}.log" \
        > "$LOGDIR/tok_${tag}.txt" 2>/dev/null || true
done
if diff -q "$LOGDIR/tok_A.txt" "$LOGDIR/tok_B.txt" > /dev/null 2>&1 \
   && diff -q "$LOGDIR/tok_A.txt" "$LOGDIR/tok_C.txt" > /dev/null 2>&1 \
   && diff -q "$LOGDIR/tok_A.txt" "$LOGDIR/tok_D.txt" > /dev/null 2>&1; then
    say "tokens (S2 fp32-24 / S3 fp16 / S4 bf16): IDENTICAL across A/B/C/D"
    sed 's/^/   /' "$LOGDIR/tok_A.txt" | head -4
else
    fail "tokens DIVERGE across configs (see tok_*.txt + NEAR-TIE diagnostics)"
fi
echo

say "== SUMMARY =="
say "logs: $LOGDIR"
if [[ $rc -eq 0 ]]; then
    say "VERDICT: SA0164-STAGE-C BATTERY PASS"
else
    say "VERDICT: SA0164-STAGE-C BATTERY FAIL (see ** lines above)"
fi
exit $rc
