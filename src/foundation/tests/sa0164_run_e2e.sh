#!/usr/bin/env bash
# SA-0164 Stage A battery — LLM-path E2E on the OWN full stack.
#
# Configs (SA-0163 layer-isolation pattern):
#   A official   (no preload)                — control (A1 cublas flag True
#                                              BY DESIGN; E8 self-validates
#                                              the probe sees it)
#   B cublas pair only (cudart official)     — isolates the cublas layer
#   C FULL compat (cudart + cublas pair)     — THE TARGET (zero official
#                                              cublas/cudart load)
#   D compat cudart only (cublas official)   — isolates the cudart layer
#
# Verdict layers (SA-0161 pitfall-1 / SA-0163 pitfall-9 discipline):
#   1. every config exits 0 with 9/9 PASS (own data-verified criteria);
#   2. fp32 decode tokens E4/E5 identical across A/B/C/D (each run also
#      asserts == CPU internally);
#   3. half-precision tokens E6/E7: stack-independence = official tokens ==
#      compat tokens (NEAR-TIE diagnostics attribute any flip);
#   4. A1 dual-criteria on C: /proc/self/maps (E8 flags) + LD_DEBUG=libs:
#      HARD — no official cublas/cudart paths (soname dedup);
#      STRUCTURAL — libcudnn.so.9 ∈ DT_NEEDED(libtorch_cuda) → mapped at
#      import in EVERY run incl. the official control (measured; trigger
#      probe sa0164_cudnn_trigger.py) — cudnn is REPORTED (mapped, never
#      the executor: flag off + digest + kernel audit), not zero-mapped;
#      literal zero-MAPPING of cudnn would need a cudnn stub soname layer
#      = cudnn phase (SA-0165, PM decision);
#   5. kernel audit (torch profiler under C): our GEMM kernel names ran
#      (gemm_sgemm_fp32 / half variants), SDPA routed to the math/flash
#      torch path, ZERO cudnn kernels;
#   6. gate trace on C: zero GATE hits on the LLM path;
#   7. DIGEST identical-subset report (BONUS — accumulation order differs
#      legitimately; tolerance layer is the gate, byte-identity reported).
#
# SDPA: cudnn DISABLED in-process (PM decision); availability matrix runs
# first with process isolation (SA-0161 stage-3 pattern — an uncovered
# launch path on the compat foundation LOUD-ABORTs, one cell per process).
#
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/tests/sa0164_run_e2e.sh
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
E2E="$TESTS/sa0164_e2e_ownstack.py"
MATRIX="$TESTS/sa0164_sdpa_matrix.py"
AUDIT="$TESTS/sa0164_kernel_audit.py"

mkdir -p "$LOGDIR"
rc=0
fail() { rc=1; echo "** $1 **"; }
say()  { echo "$@"; }

for f in "$CUDART_COMPAT" "$CB_SO" "$CLT_SO"; do
    if [[ ! -f "$f" ]]; then
        echo "MISSING artifact: $f" >&2
        echo "(run build_compat162.sh + build_compat163_cublas.sh first)" >&2
        exit 2
    fi
done

say "== nvidia-smi (confirm GPU idle before running) =="
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv \
    | tee "$LOGDIR/nvidia-smi.csv"
echo
say "== artifacts (md5 — must match the SA-0162/0163 records) =="
md5sum "$CUDART_COMPAT" "$CB_SO" "$CLT_SO" | tee "$LOGDIR/artifacts.md5"
echo

# ----------------------------------------------------------------------
# Part 1 — SDPA backend availability matrix (process isolation):
# backend × dtype on official and on FULL compat.  UNAVAILABLE cells are
# torch dispatch facts (recorded, NOT failures); non-zero exits or missing
# VERDICT lines are gap evidence.
# ----------------------------------------------------------------------
say "== Part 1: SDPA backend availability matrix (cudnn disabled by design) =="
: > "$LOGDIR/matrix_table.txt"
for b in flash mem_efficient math; do
    for d in fp32 fp16 bf16; do
        ( "$VENV_PY" "$MATRIX" "$b" "$d" \
            > "$LOGDIR/mx_${b}_${d}_official.log" 2>&1 )
        rco=$?
        ( SA0164_STACK=full LD_PRELOAD="$CUDART_COMPAT $CB_SO $CLT_SO" \
            "$VENV_PY" "$MATRIX" "$b" "$d" \
            > "$LOGDIR/mx_${b}_${d}_full.log" 2>&1 )
        rcf=$?
        vo="$(grep -h 'VERDICT' "$LOGDIR/mx_${b}_${d}_official.log" | tail -1)"
        vf="$(grep -h 'VERDICT' "$LOGDIR/mx_${b}_${d}_full.log" | tail -1)"
        echo "  ${b}/${d}: official rc=$rco [${vo:-NO-VERDICT}] | full rc=$rcf [${vf:-NO-VERDICT}]" \
            | tee -a "$LOGDIR/matrix_table.txt"
        if [[ $rco -ne 0 || $rcf -ne 0 ]]; then
            fail "matrix $b/$d non-zero exit (rc_off=$rco rc_full=$rcf)"
        fi
        if [[ -z "$vo" || -z "$vf" ]]; then
            fail "matrix $b/$d missing VERDICT (process died? gap evidence)"
        fi
    done
done
echo

# ----------------------------------------------------------------------
# Part 2 — the four stack configs (the E2E proper)
# ----------------------------------------------------------------------
say "== Part 2: E2E runs (A official / B cublas-pair / C FULL / D cudart) =="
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
    grep -E 'VERDICT|E8-' "$LOGDIR/${tag}.log" | sed 's/^/   /' || true
    if [[ $rcx -ne 0 ]]; then
        fail "config $tag non-zero exit"
    fi
    local npass
    npass="$(grep -c '] OK' "$LOGDIR/${tag}.log" || true)"
    if [[ "$npass" != "9" ]]; then
        fail "config $tag PASS count=$npass (expect 9)"
    fi
}
run_cfg A official ""
run_cfg B cublas "$CB_SO $CLT_SO"
run_cfg C full "$CUDART_COMPAT $CB_SO $CLT_SO"
run_cfg D cudart "$CUDART_COMPAT"
echo

# ----------------------------------------------------------------------
# Part 3 — A1 dual-criteria, part b: LD_DEBUG=libs under FULL compat.
# (part a = /proc/self/maps, inside each run's E8 — self-validating.)
# HARD checks: official cublas/cudart paths must NOT appear (soname dedup).
# cudnn: REPORTED (DT_NEEDED structural — see header; mapped in the
# official control too, so it is not evidence against compute independence).
# NOTE: grep -q direct verdicts (SA-0162 pitfall-8: no grep -c | grep -q
# under pipefail — a zero-hit log must not read as a hit).
# ----------------------------------------------------------------------
say "== Part 3: A1-LDDEBUG (loader log under FULL compat) =="
( SA0164_STACK=full LD_PRELOAD="$CUDART_COMPAT $CB_SO $CLT_SO" LD_DEBUG=libs \
    "$VENV_PY" "$E2E" > "$LOGDIR/C_lddebug.log" 2>&1 ) \
    || echo "   (LD_DEBUG run exited non-zero — verdicts below)"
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
say "cudnn in the loader log (STRUCTURAL — torch DT_NEEDED, not our stack):"
grep -E 'calling init.*libcudnn' "$LOGDIR/C_lddebug.log" | sed 's/^/   /' || true
say "positive evidence (our libs satisfy the NEEDED):"
grep -E 'libocrt_compat|ocrt-cublas163-build' "$LOGDIR/C_lddebug.log" \
    | grep -E 'calling init|trying file' | head -8 | sed 's/^/   /' || true
echo

# ----------------------------------------------------------------------
# Part 4 — kernel audit under FULL compat (torch profiler): positive
# evidence of WHO computed the results — our GEMM kernel names (inherited
# assets, recompiled sm_89) + torch-native kernels via our launch chain +
# SDPA on the math/flash torch path; ZERO cudnn kernels.
# (Official-side capture measured EMPTY — CUPTI limitation recorded; the
# compat-side catalog is the evidentially relevant one.)
# ----------------------------------------------------------------------
say "== Part 4: kernel audit under FULL compat =="
( SA0164_STACK=full LD_PRELOAD="$CUDART_COMPAT $CB_SO $CLT_SO" \
    "$VENV_PY" "$AUDIT" > "$LOGDIR/kernel_audit_compat.log" 2>&1 ) \
    || echo "   (audit run exited non-zero — verdicts below)"
if grep -q 'gemm_sgemm_fp32' "$LOGDIR/kernel_audit_compat.log"; then
    say "audit: OUR fp32 GEMM kernel ran (gemm_sgemm_fp32)"
else
    fail "audit: gemm_sgemm_fp32 NOT found (GEMM executor unproven?)"
fi
if grep -q '_scaled_dot_product_attention_math' "$LOGDIR/kernel_audit_compat.log"; then
    say "audit: SDPA routed to the MATH torch path (not cudnn)"
else
    say "audit: NOTE — math-path marker not found (check fp32 routing)"
fi
if grep -qiE 'cudnn_generated|cudnn.*kernel|xmma' "$LOGDIR/kernel_audit_compat.log"; then
    grep -iE 'cudnn_generated|cudnn.*kernel|xmma' "$LOGDIR/kernel_audit_compat.log" | head -5
    fail "audit: cudnn kernel signature present (cudnn executed?!)"
else
    say "audit: ZERO cudnn kernel signatures"
fi
say "fp16/flash section (kernel names):"
sed -n '/AUDIT-FP16-BEGIN/,/AUDIT-FP16-END/p' \
    "$LOGDIR/kernel_audit_compat.log" | grep -E 'gemm|flash|fmha' | sed 's/^/   /' || true
echo

# ----------------------------------------------------------------------
# Part 5 — gate trace under FULL compat (SA-0161 stage-4 precedent: zero
# T3-gate hits on the LLM path; any hit here = a coverage gap to name).
# ----------------------------------------------------------------------
say "== Part 5: gate trace under FULL compat (expect ZERO gate hits) =="
( SA0164_STACK=full OCRT_COMPAT_GATE_TRACE=1 \
    LD_PRELOAD="$CUDART_COMPAT $CB_SO $CLT_SO" \
    "$VENV_PY" "$E2E" > "$LOGDIR/C_gatetrace.log" 2>&1 ) \
    || echo "   (gatetrace run exited non-zero — verdicts below)"
if grep -qE 'GATE' "$LOGDIR/C_gatetrace.log"; then
    grep -E 'GATE' "$LOGDIR/C_gatetrace.log" | head -10 | sed 's/^/   /' || true
    fail "gate trace: gate hit(s) on the LLM path"
else
    say "gate trace: ZERO gate hits (LLM path fully covered by the compat surface)"
fi
grep -E 'VERDICT' "$LOGDIR/C_gatetrace.log" | sed 's/^/   /' || true
echo

# ----------------------------------------------------------------------
# Part 6 — cross-run verdicts (tokens)
# ----------------------------------------------------------------------
say "== Part 6: cross-run token comparison =="
for tag in A B C D; do
    grep -h 'E4-TOKENS\|E5-TOKENS' "$LOGDIR/${tag}.log" \
        > "$LOGDIR/tok_${tag}.txt" 2>/dev/null || true
    grep -h 'E6-TOKENS\|E7-TOKENS' "$LOGDIR/${tag}.log" \
        > "$LOGDIR/htok_${tag}.txt" 2>/dev/null || true
    grep -h 'NEAR-TIE' "$LOGDIR/${tag}.log" \
        > "$LOGDIR/htie_${tag}.txt" 2>/dev/null || true
done
if diff -q "$LOGDIR/tok_A.txt" "$LOGDIR/tok_B.txt" > /dev/null 2>&1 \
   && diff -q "$LOGDIR/tok_A.txt" "$LOGDIR/tok_C.txt" > /dev/null 2>&1 \
   && diff -q "$LOGDIR/tok_A.txt" "$LOGDIR/tok_D.txt" > /dev/null 2>&1; then
    say "fp32 tokens (E4 3-token / E5 8-token): IDENTICAL across A/B/C/D"
    sed 's/^/   /' "$LOGDIR/tok_A.txt"
else
    fail "fp32 tokens DIVERGE across configs (see tok_*.txt)"
fi
if diff -q "$LOGDIR/htok_A.txt" "$LOGDIR/htok_B.txt" > /dev/null 2>&1 \
   && diff -q "$LOGDIR/htok_A.txt" "$LOGDIR/htok_C.txt" > /dev/null 2>&1 \
   && diff -q "$LOGDIR/htok_A.txt" "$LOGDIR/htok_D.txt" > /dev/null 2>&1; then
    say "half-precision tokens (E6 fp16 / E7 bf16): IDENTICAL across A/B/C/D"
    sed 's/^/   /' "$LOGDIR/htok_A.txt"
else
    fail "half-precision tokens DIVERGE across configs (check htie_* NEAR-TIE diagnostics)"
fi
n_ties="$(cat "$LOGDIR/htie_"*.txt 2>/dev/null | wc -l)"
say "NEAR-TIE diagnostics across all runs: $n_ties line(s)"
echo

# ----------------------------------------------------------------------
# Part 7 — DIGEST identical subset (BONUS metric, honest reporting)
# ----------------------------------------------------------------------
say "== Part 7: DIGEST identical subset (bonus — accumulation order differs legitimately) =="
extract() { grep -o 'DIGEST [A-Za-z0-9_]* [0-9a-f]*' "$1" | sort; }
for tag in A B C D; do
    extract "$LOGDIR/${tag}.log" > "$LOGDIR/digest_${tag}.txt"
done
total_d="$(wc -l < "$LOGDIR/digest_A.txt")"
same_AC="$(comm -12 "$LOGDIR/digest_A.txt" "$LOGDIR/digest_C.txt" | wc -l)"
same_AB="$(comm -12 "$LOGDIR/digest_A.txt" "$LOGDIR/digest_B.txt" | wc -l)"
say "byte-identical subset: A==B $same_AB/$total_d, A==C $same_AC/$total_d"
diff "$LOGDIR/digest_A.txt" "$LOGDIR/digest_C.txt" \
    > "$LOGDIR/digest_AC.diff" 2>&1 || true
if [[ -s "$LOGDIR/digest_AC.diff" ]]; then
    say "A-vs-C digest diffs (last-bit accumulation order expected):"
    head -12 "$LOGDIR/digest_AC.diff" | sed 's/^/   /'
fi
echo

# ----------------------------------------------------------------------
say "== SUMMARY =="
say "logs: $LOGDIR"
say "artifacts md5: $LOGDIR/artifacts.md5"
say "--- SDPA availability matrix ---"
cat "$LOGDIR/matrix_table.txt"
if [[ $rc -eq 0 ]]; then
    say "VERDICT: SA0164-STAGE-A BATTERY PASS"
else
    say "VERDICT: SA0164-STAGE-A BATTERY FAIL (see ** lines above)"
fi
exit $rc
