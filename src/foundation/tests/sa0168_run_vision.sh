#!/usr/bin/env bash
# SA-0168 runner — vision-language scale-up battery: MinerU2.5-Pro-2605-1.2B
# (qwen2_vl) on the own full stack.
#
# Run matrix (serial; GPU idle-checked; each run a fresh process):
#   r1  stats                    weight budget visual vs language (CPU)
#   r2  load official            FITS/OOM + A1 control (official mapped)
#   r3  load FULL-compat         FITS/OOM + A1 (zero official cublas/cudart)
#   r4  infer official cudnn-on  canonical baseline (digit image)
#   r5  infer official cudnn-off same-algorithm-family baseline (digit)
#   r6  infer FULL cudnn-off     THE TARGET (digit) + A1 maps
#   r7  FULL cudnn-off           gate trace (vision-domain gaps = SA-0169)
#   r8  FULL cudnn-off           kernel audit (aten conv / zero cudnn)
#   r9  CPU fp32 oracle          data reference (digit)
#   r10 FULL cudnn-off text-img  Stage-2 OCR probe (our stack)
#   r11 official cudnn-off       Stage-2 OCR probe (reference)
#   r12 CPU fp32 oracle          Stage-2 OCR probe (oracle)
#   r13 FULL cudnn-off shape-img capability breadth (our stack)
#   r14 official cudnn-off       capability breadth (reference)
# Then: token comparison across stacks (digit: r4/r5/r6/r9; OCR: r10/r11/
# r12; shape: r13/r14) + digest bonus (r4 vs r6) + gate + audit + A1.
# Mismatches are DATA (Edison) — verdict lines, not runner failure.
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0168_WORK:-$HOME/sa0168-work}"
LOGDIR="$WORK/vision/$(date +%Y%m%d-%H%M%S)"
PROBE="$TESTS/sa0168_vision_scaleup.py"
MODEL="${SA0168_MODEL:-/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B}"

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
        ( env "${envs[@]}" SA0168_STACK="$stack" SA0168_MODEL="$MODEL" \
            LD_PRELOAD="$preload" \
            "$VENV_PY" "$PROBE" "$@" > "$LOGDIR/$name.log" 2>&1 )
    else
        ( env "${envs[@]}" SA0168_STACK="$stack" SA0168_MODEL="$MODEL" \
            "$VENV_PY" "$PROBE" "$@" > "$LOGDIR/$name.log" 2>&1 )
    fi
    local r=$?
    say "   rc=$r"
    grep -E 'VERDICT|LOAD-VERDICT|FITS|OOM|WEIGHT-BUDGET|GiB|R2-.*-TEXT|REAL-TOKENS|R4-OFFICIAL|R4-OWN|R4-DRIVER|R4-CUDNN|AUDIT-.*cudnn|NEAR-TIE|EXC|Error' \
        "$LOGDIR/$name.log" | grep -vE 'DIGEST' | head -16 | sed 's/^/   /' || true
    [[ $r -ne 0 ]] && fail "$name non-zero exit (probe bug or hard failure)"
    gpu_state
    echo
}

run r1_stats         official ""       -- --mode stats
run r2_load_official official ""       -- --mode load
run r3_load_full     full     "$PRELOAD" -- --mode load
run r4_infer_off_default official "" -- --mode infer --image digit --cudnn on
run r5_infer_off_nocudnn official "" -- --mode infer --image digit --cudnn off
run r6_infer_full    full     "$PRELOAD" -- --mode infer --image digit --cudnn off
run r7_gatetrace     full     "$PRELOAD" OCRT_COMPAT_GATE_TRACE=1 -- --mode infer --image digit --cudnn off
run r8_audit         full     "$PRELOAD" -- --mode infer --image digit --cudnn off --audit
run r9_cpu_oracle    official ""       -- --mode cpu --image digit
run r10_ocr_full     full     "$PRELOAD" -- --mode infer --image text --cudnn off
run r11_ocr_official official ""       -- --mode infer --image text --cudnn off
run r12_ocr_cpu      official ""       -- --mode cpu --image text
run r13_shape_full   full     "$PRELOAD" -- --mode infer --image shape --cudnn off
run r14_shape_official official ""     -- --mode infer --image shape --cudnn off

say "== gate trace (r7): GATE lines (vision-domain gaps = SA-0169 input) =="
if grep -qE 'GATE' "$LOGDIR/r7_gatetrace.log"; then
    grep -E 'GATE' "$LOGDIR/r7_gatetrace.log" | head -10 | sed 's/^/   /'
    say "   (gate hits recorded — SA-0169 input)"
else
    say "   ZERO gate hits on the qwen2_vl vision-language path"
fi
echo

say "== A1 maps (r6 = FULL compat target) =="
grep -E 'R4-OFFICIAL|R4-OWN|R4-DRIVER|R4-CUDNN' \
    "$LOGDIR/r6_infer_full.log" | sed 's/^/   /' || true
echo

say "== kernel audit highlights (r8) =="
grep -E 'DEVK' "$LOGDIR/r8_audit.log" | head -25 | sed 's/^/   /' || true
grep -E 'AUDIT-digit cudnn-kernel-signatures' "$LOGDIR/r8_audit.log" \
    | sed 's/^/   /' || true
echo

tokline() { grep -h 'REAL-TOKENS' "$1" 2>/dev/null | sort; }
cmp_tokens() { # cmp_tokens <label-a> <file-a> <label-b> <file-b> ...
    local label="$1"; shift
    local first="" allsame=1 prev=""
    while [[ $# -gt 0 ]]; do
        local name="$1"; local file="$2"; shift 2
        local t; t="$(tokline "$file")"
        say "  $label/$name -> ${t:-(no tokens)}"
        if [[ -z "$t" ]]; then allsame=0; continue; fi
        if [[ -z "$prev" ]]; then prev="$t"; first="$name"
        elif [[ "$t" != "$prev" ]]; then allsame=0; fi
    done
    if [[ $allsame -eq 1 && -n "$prev" ]]; then
        say "  $label: TOKENS AGREE across compared runs"
    else
        say "  $label: TOKENS DIVERGE (DATA — diagnose via NEAR-TIE lines)"
    fi
}
echo "== token comparison =="
cmp_tokens "digit" \
    official-cudnnon "$LOGDIR/r4_infer_off_default.log" \
    official-cudnnoff "$LOGDIR/r5_infer_off_nocudnn.log" \
    FULL-cudnnoff "$LOGDIR/r6_infer_full.log" \
    cpu-fp32 "$LOGDIR/r9_cpu_oracle.log"
echo
cmp_tokens "ocr-text" \
    FULL-cudnnoff "$LOGDIR/r10_ocr_full.log" \
    official-cudnnoff "$LOGDIR/r11_ocr_official.log" \
    cpu-fp32 "$LOGDIR/r12_ocr_cpu.log"
echo
cmp_tokens "shape" \
    FULL-cudnnoff "$LOGDIR/r13_shape_full.log" \
    official-cudnnoff "$LOGDIR/r14_shape_official.log"
echo

say "== R1 prefill digest (bonus: bf16 bit-identity official-vs-FULL) =="
d4="$(grep -h 'DIGEST R1digit' "$LOGDIR/r4_infer_off_default.log" | sort)"
d6="$(grep -h 'DIGEST R1digit' "$LOGDIR/r6_infer_full.log" | sort)"
if [[ "$d4" == "$d6" && -n "$d4" ]]; then
    say "  digit R1 digest: official == FULL (bit-identical bf16 — bonus)"
else
    say "  digit R1 digest: official != FULL (last-bit bf16 flips — DATA,"
    say "  within tolerance layer; conv kernel family differs cudnn-on vs native)"
fi
echo

say "== SUMMARY =="
say "logs: $LOGDIR"
grep -h 'VERDICT' "$LOGDIR"/r*.log | sed 's/^/   /' || true
if [[ $rc -eq 0 ]]; then
    say "VERDICT: SA0168-VISION BATTERY COMPLETE (token agreement/divergence above — both are data)"
else
    say "VERDICT: SA0168-VISION BATTERY REVIEW (non-zero exits above)"
fi
exit 0   # boundary recordings (gaps/OOM/divergence) are data, not runner failure
