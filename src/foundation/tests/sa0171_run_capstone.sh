#!/usr/bin/env bash
# SA-0171 capstone runner — FINAL ACCEPTANCE: one coherent run of the whole
# foundation (SA-0154..0170), all models x all axes, serial, GPU idle-checked.
#
# Phases (each a fresh subprocess; a failing phase is RECORDED, not fixed —
# this taskbook is acceptance-only, zero product-code changes):
#   p01_rt_foundation  build_and_run.sh --run        SA-0154~0156 runtime
#   p02_compat162      build_compat162.sh --run     rebuild libcudart (106 sym)
#                                                    + SA-0157~0162 battery
#                                                    (mem/ext/mt/x159/E2E/wall/
#                                                     stage3 + funcattr/flash)
#   p03_compat163      build_compat163_cublas.sh --run
#                                                    rebuild cublas pair +
#                                                    SA-0163 33/33 + A1 + repro
#   p04_q25_real       sa0165_run_real.sh   Qwen2.5-1.5B three-way + A1 + gate
#   p05_q35_scaleup    sa0166_run_scaleup.sh Qwen3.5-2B five-way + A1 + audit
#   p06_mineru_vision  sa0168_run_vision.sh MinerU qwen2_vl correctness
#                                           (digit / OCR 'HELLO' / shape)
#   p07_text_perf      sa0166_run_perf.sh   Qwen2.5-1.5B prefill/decode/generate
#   p08_vision_perf    sa0169_run_visionperf.sh MinerU vision perf (A) +
#                                           qwen3_5 vision tower (B)
#   p09_pipe_ab        sa0170_run_pipe_ab.sh bit-identity + tolerance + admission
#   p10_matrix         sa0171_matrix.py     -> final acceptance matrix
#
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/tests/sa0171_run_capstone.sh
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0171_WORK:-$HOME/sa0171-work}"
RUN="$WORK/capstone/$(date +%Y%m%d-%H%M%S)"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
CB162_LOGS="$HOME/ocrt-compat-build/logs"
CB163_LOGS="$CUBLAS163/logs"

mkdir -p "$RUN"
PHASES="$RUN/phases.tsv"     # name \t rc \t logfile \t sublogdir
: > "$PHASES"

say() { echo "$@" | tee -a "$RUN/capstone_console.log"; }

say "== SA-0171 CAPSTONE — final foundation acceptance =="
say "run dir: $RUN"
say "git branch: $(git -C "$REPO" branch --show-current 2>/dev/null || echo '?')"
git -C "$REPO" status --porcelain > "$RUN/git_status_before.txt" 2>&1 || true
say ""
say "== nvidia-smi (GPU idle check before starting) =="
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu \
    --format=csv | tee "$RUN/nvidia-smi-start.csv"
echo

phase() { # phase <name> <command...>
    local name="$1"; shift
    say ""
    say "################ PHASE $name ################"
    local t0 t1
    t0=$(date +%s)
    ( "$@" ) > "$RUN/phase_$name.log" 2>&1
    local r=$?
    t1=$(date +%s)
    # locate the sub-runner's own log dir (convention: last "logs: <dir>" line)
    local sub
    sub="$(grep -m1 '^logs: ' "$RUN/phase_$name.log" 2>/dev/null | awk '{print $2}')"
    printf '%s\t%s\t%s\t%s\n' "$name" "$r" "$RUN/phase_$name.log" "$sub" \
        >> "$PHASES"
    say "phase $name: rc=$r  duration=$((t1-t0))s  log=$RUN/phase_$name.log"
    [[ -n "$sub" ]] && say "phase $name: sublogdir=$sub"
    # echo the phase's own verdict lines for console readability
    grep -E 'VERDICT|BATTERY|\*\* ' "$RUN/phase_$name.log" 2>/dev/null \
        | tail -8 | sed 's/^/   | /' || true
}

# ---- Phase 1-3: rebuild both compat layers + regression batteries -----------
phase p01_rt_foundation bash "$TESTS/build_and_run.sh" --run
phase p02_compat162     bash "$REPO/src/foundation/compat/build_compat162.sh" --run
phase p03_compat163     bash "$REPO/src/foundation/compat/cublas/build_compat163_cublas.sh" --run

# ---- Phase 4-6: model correctness -------------------------------------------
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # no network; weights on disk
phase p04_q25_real      bash "$TESTS/sa0165_run_real.sh"
phase p05_q35_scaleup   bash "$TESTS/sa0166_run_scaleup.sh"
phase p06_mineru_vision bash "$TESTS/sa0168_run_vision.sh"

# ---- Phase 7-9: performance axes + bit-identity -----------------------------
phase p07_text_perf     bash "$TESTS/sa0166_run_perf.sh"
phase p08_vision_perf   bash "$TESTS/sa0169_run_visionperf.sh"
phase p09_pipe_ab       bash "$TESTS/sa0170_run_pipe_ab.sh"

# ---- Phase 10: acceptance matrix --------------------------------------------
git -C "$REPO" status --porcelain > "$RUN/git_status_after.txt" 2>&1 || true
say ""
say "== artifacts (md5, post-run) =="
md5sum "$CUDART_COMPAT" "$CUBLAS163/libcublas.so.13" \
       "$CUBLAS163/libcublasLt.so.13" \
       "$CUBLAS163/kernels163/gemm163_pipe.cubin" 2>/dev/null \
    | tee "$RUN/artifacts_final.md5" || true
echo

phase p10_matrix "$VENV_PY" "$TESTS/sa0171_matrix.py" --rundir "$RUN"

say ""
say "== PHASE SUMMARY =="
while IFS=$'\t' read -r name rc log sub; do
    say "  $name  rc=$rc"
done < "$PHASES"
say ""
say "logs: $RUN"
say "VERDICT: SA0171-CAPSTONE RUN COMPLETE (matrix above — green/review per gate)"
