#!/usr/bin/env bash
# SA-0166 Stage 2 runner — Qwen3.5-2B scale-up on the own full stack.
#
# Run matrix (serial; GPU idle-checked; each run a fresh process):
#   1 stats                      weight budget (CPU)
#   2 full-load official         Qwen3_5ForConditionalGeneration as-is: FITS/OOM
#   3 full-load FULL-compat      same under our stack: FITS/OOM
#   4 text-load official         language-only remap: FITS/OOM + verify
#   5 text-load FULL-compat      same under our stack: FITS/OOM + verify
#   6 infer official full+chunked   canonical generate (cusolver chunked path)
#   7 infer official text+chunked   class-isolation canonical
#   7b infer official text+recurrent path-isolation (chunked-vs-recurrent)
#   8  infer FULL text+recurrent    THE TARGET (our full stack) + A1 maps
#   9  infer FULL text+recurrent + gate trace (OCRT_COMPAT_GATE_TRACE=1)
#   10 infer FULL text+recurrent + kernel audit (--audit)
#   11 cpu oracle (fp32, native chunked)
# Then: REAL-TOKENS comparison across 7 / 7b / 8 / 11 (+6 if it ran).
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0166_WORK:-$HOME/sa0166-work}"
LOGDIR="$WORK/scaleup/$(date +%Y%m%d-%H%M%S)"
PROBE="$TESTS/sa0166_qwen35_scaleup.py"
MODEL="${SA0166_MODEL:-/home/lucy/phase23/models/Qwen3.5-2B}"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # no network; weights on disk

mkdir -p "$LOGDIR"
rc=0
fail() { rc=1; echo "** $1 **"; }
say()  { echo "$@"; }
gpu_state() {
    nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu \
        --format=csv,noheader | sed 's/^/   gpu: /'
}

say "== nvidia-smi (GPU idle check) =="
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu \
    --format=csv | tee "$LOGDIR/nvidia-smi-start.csv"
echo
say "== artifacts (md5) =="
md5sum "$CUDART_COMPAT" "$CUBLAS163/libcublas.so.13" \
       "$CUBLAS163/libcublasLt.so.13" | tee "$LOGDIR/artifacts.md5"
echo

run() { # run <name> <stack> <preload> <extra-env...> -- <probe-args...>
    local name="$1" stack="$2" preload="$3"; shift 3
    local envs=()
    while [[ $# -gt 0 && "$1" != "--" ]]; do envs+=("$1"); shift; done
    [[ "${1:-}" == "--" ]] && shift
    say "-- run: $name"
    gpu_state
    if [[ -n "$preload" ]]; then
        ( env "${envs[@]}" SA0166_STACK="$stack" SA0166_MODEL="$MODEL" \
            LD_PRELOAD="$preload" \
            "$VENV_PY" "$PROBE" "$@" > "$LOGDIR/$name.log" 2>&1 )
    else
        ( env "${envs[@]}" SA0166_STACK="$stack" SA0166_MODEL="$MODEL" \
            "$VENV_PY" "$PROBE" "$@" > "$LOGDIR/$name.log" 2>&1 )
    fi
    local r=$?
    say "   rc=$r"
    grep -E 'VERDICT|OOM|FITS|WEIGHT-BUDGET|GiB|R2-P[01]-TEXT|REAL-TOKENS|PREINIT|EXC' \
        "$LOGDIR/$name.log" | grep -vE 'DIGEST R1P' | head -14 | sed 's/^/   /' || true
    [[ $r -ne 0 ]] && fail "$name non-zero exit (probe bug or hard failure)"
    gpu_state
    echo
}

run r1_stats        official ""       -- --mode stats
run r2_fullload_off official ""       -- --mode full-load
run r3_fullload_full full   "$PRELOAD" -- --mode full-load
run r4_textload_off official ""       -- --mode text-load
run r5_textload_full full   "$PRELOAD" -- --mode text-load
run r6_infer_full_chunked official "" -- --mode infer --which full --prefill chunked
run r6b_infer_full_chunked_full full "$PRELOAD" -- --mode infer --which full --prefill chunked
run r7_infer_text_chunked official "" -- --mode infer --which text --prefill chunked
run r7b_infer_text_recurrent official "" -- --mode infer --which text --prefill recurrent
run r8_infer_text_recurrent_full full "$PRELOAD" -- --mode infer --which text --prefill recurrent
run r9_gatetrace full "$PRELOAD" OCRT_COMPAT_GATE_TRACE=1 -- --mode infer --which text --prefill recurrent
run r10_audit full "$PRELOAD" -- --mode infer --which text --prefill recurrent --audit
run r11_cpu_oracle official "" -- --mode cpu

say "== gate trace (r9): GATE lines =="
if grep -qE 'GATE' "$LOGDIR/r9_gatetrace.log"; then
    grep -E 'GATE' "$LOGDIR/r9_gatetrace.log" | head -10 | sed 's/^/   /'
    say "   (gate hits recorded — SA-0167 input)"
else
    say "   ZERO gate hits on the Qwen3.5 recurrent path"
fi
echo

say "== A1 maps (r8 = FULL compat target) =="
grep -E 'R4-OFFICIAL|R4-OWN|R4-DRIVER|R4-CUSOLVER' \
    "$LOGDIR/r8_infer_text_recurrent_full.log" | sed 's/^/   /' || true
echo

say "== kernel audit highlights (r10) =="
grep -E 'gemm_|conv_depthwise|flash|fmha|cudnn' \
    "$LOGDIR/r10_audit.log" | grep -v AUDIT | head -8 | sed 's/^/   /' || true
grep -oE '(gemm_[a-z0-9_]+|conv_depthwise2d_forward_kernel_generic[^ <(]*|pytorch_flash::[a-z_]+|fmha_[A-Za-z0-9_]+)' \
    "$LOGDIR/r10_audit.log" | sort | uniq -c | sort -rn | head -12 | sed 's/^/   /' || true
echo

say "== REAL-TOKENS comparison =="
tokline() { grep -h 'REAL-TOKENS' "$1" 2>/dev/null | sort; }
t7="$(tokline "$LOGDIR/r7_infer_text_chunked.log")"
t7b="$(tokline "$LOGDIR/r7b_infer_text_recurrent.log")"
t8="$(tokline "$LOGDIR/r8_infer_text_recurrent_full.log")"
t11="$(tokline "$LOGDIR/r11_cpu_oracle.log")"
t6="$(tokline "$LOGDIR/r6_infer_full_chunked.log")"
for pair in "r7-official-text-chunked:$t7" "r7b-official-text-recurrent:$t7b" \
            "r8-FULL-text-recurrent:$t8" "r11-cpu-oracle:$t11"; do
    name="${pair%%:*}"; body="${pair#*:}"
    [[ -n "$body" ]] && say "  $name -> $body" || say "  $name -> (no tokens)"
done
[[ -n "$t6" ]] && say "  r6-official-full-chunked -> $t6"
verdict_ok=1
[[ -n "$t7" && "$t7" == "$t7b" ]] || { say "  MISMATCH official chunked vs recurrent (path difference — see NEAR-TIE)"; verdict_ok=0; }
[[ -n "$t8" && "$t8" == "$t7b" ]] || { say "  MISMATCH FULL-compat vs official-recurrent"; verdict_ok=0; }
[[ -n "$t11" && "$t11" == "$t7b" ]] || { say "  MISMATCH cpu-oracle vs official-recurrent"; verdict_ok=0; }
echo

say "== SUMMARY =="
say "logs: $LOGDIR"
grep -h 'VERDICT' "$LOGDIR"/r*.log | sed 's/^/   /' || true
if [[ $verdict_ok -eq 1 && $rc -eq 0 ]]; then
    say "VERDICT: SA0166-SCALEUP BATTERY PASS (tokens agree across runs that produced them)"
else
    say "VERDICT: SA0166-SCALEUP BATTERY REVIEW (see lines above — mismatches/OOM are DATA)"
fi
exit 0   # boundary recordings (OOM/gaps) are data, not runner failure; rc via VERDICT lines
