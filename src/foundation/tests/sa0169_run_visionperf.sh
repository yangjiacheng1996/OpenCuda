#!/usr/bin/env bash
# SA-0169 runner — VISION performance axis (OQ-57) + qwen3_5 vision
# exploration (OQ-55).  Serial; GPU idle-checked; fresh process per run.
#
# Section A — MinerU qwen2_vl vision performance (SA-0168 model):
#   A1  official (TEST-ONLY control, no preload)   sa0169_vision_perf.py
#   A2  FULL compat (LD_PRELOAD dual)              sa0169_vision_perf.py
#   -> side-by-side extraction: S1 conv micro (host/device), S2 vision
#      tower, S3 prefill wall (first-token), S3b CPU preproc, S4 generate,
#      S5 decode, S6a multi-image single-call, S6b sequential pages.
#   -> token agreement gates (REAL-TOKENS / S6a-TOKENS / S5-CONSISTENT).
# Section B — qwen3_5 vision-tower exploration (OQ-55):
#   B1  stats (CPU header read)
#   B2  tower official (TEST-ONLY control)
#   B3  tower FULL compat (THE QUESTION: does the qwen3_5 vision-tower
#       compute path run on the own full stack with zero new gaps?)
#   -> digest comparison + CPU fp32 oracle relative-error data gates.
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0169_WORK:-$HOME/sa0169-work}"
LOGDIR="$WORK/visionperf/$(date +%Y%m%d-%H%M%S)"
PROBE="$TESTS/sa0169_vision_perf.py"
Q35PROBE="$TESTS/sa0169_qwen35_vision.py"
MODEL="${SA0169_MODEL:-/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B}"
Q35MODEL="${SA0169_Q35_MODEL:-/home/lucy/phase23/models/Qwen3.5-2B}"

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

run() { # run <name> <stack> <preload> -- <probe-args...>
    local name="$1" stack="$2" preload="$3"; shift 3
    local envs=()
    while [[ $# -gt 0 && "$1" != "--" ]]; do envs+=("$1"); shift; done
    [[ "${1:-}" == "--" ]] && shift
    say "-- run: $name"
    gpu_state
    if [[ -n "$preload" ]]; then
        ( env "${envs[@]}" SA0169_STACK="$stack" \
            LD_PRELOAD="$preload" \
            "$VENV_PY" "$PROBE" "$@" > "$LOGDIR/$name.log" 2>&1 )
    else
        ( env "${envs[@]}" SA0169_STACK="$stack" \
            "$VENV_PY" "$PROBE" "$@" > "$LOGDIR/$name.log" 2>&1 )
    fi
    local r=$?
    say "   rc=$r"
    [[ $r -ne 0 ]] && { fail "$name non-zero exit"; tail -25 "$LOGDIR/$name.log" | sed 's/^/   /'; }
    gpu_state
    echo
}

run_q35() { # same but different probe + model env
    local name="$1" stack="$2" preload="$3"; shift 3
    local envs=()
    while [[ $# -gt 0 && "$1" != "--" ]]; do envs+=("$1"); shift; done
    [[ "${1:-}" == "--" ]] && shift
    say "-- run: $name"
    gpu_state
    if [[ -n "$preload" ]]; then
        ( env "${envs[@]}" SA0169_STACK="$stack" SA0169_Q35_MODEL="$Q35MODEL" \
            LD_PRELOAD="$preload" \
            "$VENV_PY" "$Q35PROBE" "$@" > "$LOGDIR/$name.log" 2>&1 )
    else
        ( env "${envs[@]}" SA0169_STACK="$stack" SA0169_Q35_MODEL="$Q35MODEL" \
            "$VENV_PY" "$Q35PROBE" "$@" > "$LOGDIR/$name.log" 2>&1 )
    fi
    local r=$?
    say "   rc=$r"
    [[ $r -ne 0 ]] && { fail "$name non-zero exit"; tail -25 "$LOGDIR/$name.log" | sed 's/^/   /'; }
    gpu_state
    echo
}

# ============================== Section A ================================
say "================ Section A: MinerU qwen2_vl vision perf (OQ-57) ================"
run A1_perf_official official ""    --
run A2_perf_full     full     "$PRELOAD" --

A_OFF="$LOGDIR/A1_perf_official.log"
A_FULL="$LOGDIR/A2_perf_full.log"

say "== Section A: side-by-side (official | FULL compat) =="
cmp_line() { # cmp_line <label> <grep-pattern>
    local label="$1" pat="$2"
    local a b
    a="$(grep -E "$pat" "$A_OFF" 2>/dev/null | head -1)"
    b="$(grep -E "$pat" "$A_FULL" 2>/dev/null | head -1)"
    say "  $label"
    say "    official: ${a:-(missing)}"
    say "    FULL    : ${b:-(missing)}"
    [[ -z "$a" || -z "$b" ]] && fail "$label missing in one stack"
}
cmp_line "S1 conv micro (host enqueue / device)" '^S1-CONV-MICRO'
cmp_line "S1b conv kernel census"               '^S1b-CONV-CENSUS'
cmp_line "S2 vision tower"                      '^S2-VISION-TOWER'
cmp_line "S3 prefill wall (first-token)"        '^S3-PREFILL'
cmp_line "S3b CPU preprocessing"                '^S3b-CPU-PREPROC'
cmp_line "S4 generate rep0"                     '^S4-GENERATE rep=0'
cmp_line "S5 decode throughput"                 '^S5-DECODE'
cmp_line "S6a prefill 4-image"                  '^S6a-PREFILL4'
cmp_line "S6a generate rep0"                    '^S6a-GENERATE rep=0'
cmp_line "S6b sequential pages summary"         '^S6b-SUMMARY'
echo

say "== Section A: kernel census S1b (conv executors per stack) =="
grep -E '^   S1b-KERNEL' "$A_OFF" 2>/dev/null | sed 's/^/   official: /' | head -12
grep -E '^   S1b-KERNEL' "$A_FULL" 2>/dev/null | sed 's/^/   FULL    : /' | head -12
echo

say "== Section A: token agreement gates =="
tok_cmp() { # tok_cmp <label> <pattern>
    local label="$1" pat="$2"
    local a b
    a="$(grep -E "$pat" "$A_OFF" 2>/dev/null | head -1)"
    b="$(grep -E "$pat" "$A_FULL" 2>/dev/null | head -1)"
    if [[ -n "$a" && "$a" == "$b" ]]; then
        say "  $label: AGREE  ${a:0:150}"
    else
        say "  $label: COMPARE MANUALLY"
        say "    official: ${a:-(missing)}"
        say "    FULL    : ${b:-(missing)}"
        fail "$label token divergence (DATA — diagnose)"
    fi
}
tok_cmp "REAL-TOKENS (OCR HELLO)" '^REAL-TOKENS'
tok_cmp "S4-TEXT"                 '^S4-TEXT'
tok_cmp "S6a-TOKENS (4-image)"    '^S6a-TOKENS'
c_off="$(grep -E '^S5-CONSISTENT' "$A_OFF" 2>/dev/null | head -1)"
c_full="$(grep -E '^S5-CONSISTENT' "$A_FULL" 2>/dev/null | head -1)"
say "  S5 manual-loop consistency: official: ${c_off:-(missing)}"
say "                             FULL    : ${c_full:-(missing)}"
echo

say "== Section A: A1 maps (stack assertions inside probes) =="
grep -E 'R4-OFFICIAL-CUBLAS-LOADED|R4-OFFICIAL-CUDART-LOADED|R4-OWN-CUDART|R4-OWN-CUBLAS|R4-DRIVER' \
    "$A_OFF" | head -5 | sed 's/^/   official: /'
grep -E 'R4-OFFICIAL-CUBLAS-LOADED|R4-OFFICIAL-CUDART-LOADED|R4-OWN-CUDART|R4-OWN-CUBLAS|R4-DRIVER' \
    "$A_FULL" | head -5 | sed 's/^/   FULL    : /'
echo

# ============================== Section B ================================
say "================ Section B: qwen3_5 vision tower (OQ-55) ================"
run_q35 B1_q35_stats official "" -- stats
run_q35 B2_q35_tower_official official "" -- tower
run_q35 B3_q35_tower_full full "$PRELOAD" -- tower
run_q35 B4_q35_tower2 official "" -- tower2

B2="$LOGDIR/B2_q35_tower_official.log"
B3="$LOGDIR/B3_q35_tower_full.log"
say "== Section B: visual weights (stats) =="
grep -E 'VIS-TENSOR-STATS' "$LOGDIR/B1_q35_stats.log" | sed 's/^/   /' || true
echo
say "== Section B: tower results (official | FULL) =="
for pat in '^VISION-CONFIG' '^VIS-WEIGHTS' '^LOAD-STATE' '^TOWER-official shape' \
           '^TOWER-official DIGEST' '^TOWER-full DIGEST' \
           '^TOWER-official cudnn' '^TOWER-full cudnn' \
           '^DATA official' '^DATA full' '^VERDICT'; do
    a="$(grep -E "$pat" "$B2" 2>/dev/null | head -1)"
    b="$(grep -E "$pat" "$B3" 2>/dev/null | head -1)"
    [[ -n "$a$a$b" ]] || continue
    say "  $pat"
    [[ -n "$a" ]] && say "    official: ${a:0:160}"
    [[ -n "$b" ]] && say "    FULL    : ${b:0:160}"
done
echo
say "== Section B: kernel census (conv executor of qwen3_5 patch-embed) =="
grep -E 'TOWER-(official|full)-DEVK' "$B2" 2>/dev/null | sed 's/^/   official: /' | head -18
grep -E 'TOWER-(official|full)-DEVK' "$B3" 2>/dev/null | sed 's/^/   FULL    : /' | head -18
echo

# digest comparison official vs FULL (bonus; bf16 accumulation-order class)
d2="$(grep -oE 'DIGEST hs=[0-9a-f]+ pooled=[0-9a-f]+' "$B2" | head -1)"
d3="$(grep -oE 'DIGEST hs=[0-9a-f]+ pooled=[0-9a-f]+' "$B3" | head -1)"
if [[ -n "$d2" && "$d2" == "$d3" ]]; then
    say "qwen3_5 tower digest: official == FULL (bit-identical — bonus)"
else
    say "qwen3_5 tower digest: official != FULL (accumulation-order class —"
    say "data gate = DATA lines vs CPU fp32 oracle above)"
fi
echo
say "== Section B4: tower2 structural-vs-dtype isolation (T2-DATA) =="
grep -E '^T2-DATA|^T2\[' "$LOGDIR/B4_q35_tower2.log" 2>/dev/null | sed 's/^/   /' || true
grep -q 'SA0169-Q35-TOWER2 OK' "$LOGDIR/B4_q35_tower2.log" 2>/dev/null \
    || fail "B4 tower2 incomplete"
echo

say "== SUMMARY =="
say "logs: $LOGDIR"
grep -h 'VERDICT' "$LOGDIR"/A*.log "$LOGDIR"/B*.log 2>/dev/null | sed 's/^/   /' || true
if [[ $rc -eq 0 ]]; then
    say "VERDICT: SA0169-VISIONPERF BATTERY COMPLETE (perf data + token gates; divergence = DATA)"
else
    say "VERDICT: SA0169-VISIONPERF BATTERY REVIEW (non-zero exits / missing lines above)"
fi
exit 0   # boundary recordings are data, not runner failure