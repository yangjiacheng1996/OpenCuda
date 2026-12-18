#!/usr/bin/env bash
# SA-0161 (T-foundation-llm-feasibility-probe) — staged probe runner.
#
# Runs each stage probe BOTH ways and diffs:
#   official = no preload (baseline + correctness control)
#   compat   = LD_PRELOAD=$HOME/ocrt-compat-build/libocrt_compat.so
# Stage 3 runs ONE backend per process (loud-wall aborts are uncatchable —
# process isolation turns an abort into per-backend gap evidence).
#
# Forensic add-ons (not diffed, recorded):
#   - cublas API trace (CUBLAS_LOGINFO_DBG/LOGDEST — public cublas logging):
#     which cublas APIs each stage-2 op actually calls (the "who calls" map)
#   - gate trace (OCRT_COMPAT_GATE_TRACE=1) on stage 4 under compat: which
#     T3 gates the LLM path touches (the "libcudart 收尾阻塞?" question)
#   - timing probe (OQ-33 per-launch overhead, compat vs official)
#
# Usage (inside WSL Ubuntu-24.04):  bash sa0161_run_probes.sh
# Logs: $HOME/sa0161-work/runs/<timestamp>/  (repo-outside, per taskbook)
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
TESTS="$REPO/src/foundation/tests"
COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
WORK="${SA0161_WORK:-$HOME/sa0161-work}"
RUN="$WORK/runs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN"

echo "== SA-0161 probe run → $RUN =="
echo "compat .so: $COMPAT"
md5sum "$COMPAT" | tee "$RUN/compat_md5.txt"
echo "python: $VENV_PY"
"$VENV_PY" -c "import torch; print('torch', torch.__version__)" \
    | tee "$RUN/torch_version.txt"
echo
echo "== nvidia-smi (GPU idle check) =="
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv \
    | tee "$RUN/nvidia-smi.csv"
echo

rc_total=0

run_both() { # <tag> <script.py> [grep-filter-expr for the diff (optional)]
    local tag="$1" script="$2" filt="${3:-}"
    echo "== $tag : official (no preload) =="
    "$VENV_PY" "$TESTS/$script" > "$RUN/${tag}_official.log" 2>&1
    local rc_off=$?
    echo "   rc=$rc_off" | tee -a "$RUN/${tag}_rc.txt"
    echo "== $tag : compat (LD_PRELOAD) =="
    LD_PRELOAD="$COMPAT" "$VENV_PY" "$TESTS/$script" \
        > "$RUN/${tag}_compat.log" 2>&1
    local rc_com=$?
    echo "   rc=$rc_com" | tee -a "$RUN/${tag}_rc.txt"
    if [[ -n "$filt" ]]; then
        # e.g. stage-4 E5 provenance lines differ BY DESIGN (compat_loaded) —
        # filter them out of the diff; they are recorded, not compared.
        grep -vE "$filt" "$RUN/${tag}_official.log" \
            > "$RUN/${tag}_official.filt"
        grep -vE "$filt" "$RUN/${tag}_compat.log" > "$RUN/${tag}_compat.filt"
        if diff "$RUN/${tag}_official.filt" "$RUN/${tag}_compat.filt" \
            > "$RUN/${tag}_diff.txt" 2>&1; then
            echo "   DIFF: IDENTICAL (filtered: $filt)" \
                | tee -a "$RUN/${tag}_diff.txt"
        else
            echo "   DIFF: DIVERGENCE (see ${tag}_diff.txt)"
            rc_total=1
        fi
    else
        if diff "$RUN/${tag}_official.log" "$RUN/${tag}_compat.log" \
            > "$RUN/${tag}_diff.txt" 2>&1; then
            echo "   DIFF: IDENTICAL" | tee -a "$RUN/${tag}_diff.txt"
        else
            echo "   DIFF: DIVERGENCE (see ${tag}_diff.txt)"
            rc_total=1
        fi
    fi
    echo
}

# ---- Stage 1: GEMM -------------------------------------------------------
run_both s1_gemm sa0161_stage1_gemm.py

# ---- Stage 2: backend dispatch -------------------------------------------
run_both s2_backend sa0161_stage2_backend.py

# ---- Stage 3: attention (one backend per process) -------------------------
for b in manual default math flash mem_efficient cudnn; do
    echo "== s3_attn_${b} : official =="
    "$VENV_PY" "$TESTS/sa0161_stage3_attention.py" "$b" \
        > "$RUN/s3_attn_${b}_official.log" 2>&1
    rc_off=$?
    echo "   rc=$rc_off" | tee "$RUN/s3_attn_${b}_rc.txt"
    echo "== s3_attn_${b} : compat =="
    LD_PRELOAD="$COMPAT" "$VENV_PY" "$TESTS/sa0161_stage3_attention.py" "$b" \
        > "$RUN/s3_attn_${b}_compat.log" 2>&1
    rc_com=$?
    echo "   rc=$rc_com" | tee -a "$RUN/s3_attn_${b}_rc.txt"
    if diff "$RUN/s3_attn_${b}_official.log" "$RUN/s3_attn_${b}_compat.log" \
        > "$RUN/s3_attn_${b}_diff.txt" 2>&1; then
        echo "   DIFF: IDENTICAL" | tee -a "$RUN/s3_attn_${b}_diff.txt"
    else
        echo "   DIFF: DIVERGENCE (see s3_attn_${b}_diff.txt)"
        rc_total=1
    fi
    echo
done

# ---- Stage 4: end-to-end ---------------------------------------------------
# E5 provenance lines differ BY DESIGN (compat_loaded True vs False) — they
# are recorded in both logs, filtered out of the byte-identity diff.
run_both s4_e2e sa0161_stage4_e2e.py '^(\[E5\]|E5 compat_loaded|  [A-Za-z]+ -> )'

# ---- Timing (OQ-33 pre-warning; informational — logs NOT diffed) ----------
echo "== timing (OQ-33): official =="
"$VENV_PY" "$TESTS/sa0161_timing.py" > "$RUN/timing_official.log" 2>&1
echo "   rc=$?"
echo "== timing (OQ-33): compat =="
LD_PRELOAD="$COMPAT" "$VENV_PY" "$TESTS/sa0161_timing.py" \
    > "$RUN/timing_compat.log" 2>&1
echo "   rc=$?"
sed 's/^/   off| /' "$RUN/timing_official.log"
sed 's/^/   com| /' "$RUN/timing_compat.log"
echo

# ---- Forensic F2: cublas API trace (public cublas logging env vars) -------
echo "== cublas_api_trace: stage2 under official with CUBLAS_LOGINFO_DBG =="
( CUBLAS_LOGINFO_DBG=1 CUBLAS_LOGDEST_DBG="$RUN/cublas_trace_official.log" \
    "$VENV_PY" "$TESTS/sa0161_stage2_backend.py" \
    > "$RUN/s2_backend_cublas_trace_run.log" 2>&1 )
echo "   rc=$?"
if [[ -s "$RUN/cublas_trace_official.log" ]]; then
    echo "   trace lines: $(wc -l < "$RUN/cublas_trace_official.log")"
else
    echo "   (empty — CUBLAS_LOGINFO_DBG may not be active in cublas 13;"
    echo "    fallback: torch profiler or manual nm mapping)"
fi
echo

# ---- Forensic F6: gate trace (which T3 gates the LLM path touches) --------
echo "== gate_trace: stage4 under compat with OCRT_COMPAT_GATE_TRACE=1 =="
( OCRT_COMPAT_GATE_TRACE=1 LD_PRELOAD="$COMPAT" \
    "$VENV_PY" "$TESTS/sa0161_stage4_e2e.py" \
    > "$RUN/s4_e2e_gatetrace.log" 2>&1 )
echo "   rc=$?"
grep -cE 'GATE|gate' "$RUN/s4_e2e_gatetrace.log" 2>/dev/null \
    | sed 's/^/   gate-lines: /' || true
echo

echo "== SUMMARY =="
echo "run dir: $RUN"
grep -h "VERDICT" "$RUN"/s*_official.log "$RUN"/s*_compat.log 2>/dev/null \
    | sort | uniq -c | sort -rn | tee "$RUN/verdict_summary.txt"
exit $rc_total
