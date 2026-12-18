#!/usr/bin/env bash
# SA-0165 battery — REAL framework model architecture (transformers GPT-2,
# random weights) on the OWN full stack + generation chain (KV-cache +
# sampling).  Scale-up of the SA-0164 battery (hand-built transformer →
# real framework model class).
#
# Configs (SA-0163/0164 layer-isolation pattern):
#   A official   (no preload)                — control (A1 flags True BY
#                                              DESIGN; E7 self-validates)
#   B cublas pair only (cudart official)     — isolates the cublas layer
#   C FULL compat (cudart + cublas pair)     — THE TARGET
#   D compat cudart only (cublas official)   — isolates the cudart layer
#
# Verdict layers (SA-0164 §2.5 判据分层 discipline):
#   1. every config exits 0 with 9/9 PASS (own data-verified criteria);
#   2. fp32 tokens E3 (KV-cache incremental) / E4 (greedy generate) EXACT
#      across A/B/C/D (each run also asserts == CPU internally);
#   3. E5 sampled / E6 fp16 / E6B bf16 tokens = DATA (RNG / accumulation-
#      order flips near ties legitimately — reported, not gated);
#   4. A1 dual-criteria on C: /proc/self/maps (E7 flags) + LD_DEBUG=libs:
#      HARD — no official cublas/cudart paths (soname dedup);
#      STRUCTURAL — libcudnn.so.9 ∈ DT_NEEDED(libtorch_cuda) → mapped at
#      import in EVERY run incl. the official control (SA-0164 §2.2) —
#      cudnn is REPORTED (mapped, never executor: flag off + kernel audit),
#      not zero-mapped;
#   5. kernel audit (torch profiler under C, GPT-2 workload): our GEMM
#      kernel names ran (gemm_sgemm_fp32 / half variants), SDPA aten path
#      present (math/flash — torch dispatch), ZERO cudnn kernels;
#   6. gate trace on C: zero GATE hits on the GPT-2 + generation path
#      (any hit = a named coverage gap → SA-0166 input);
#   7. SDPA availability matrix (SA-0164 probe REUSED — torch dispatch
#      property; FULL side re-confirmed here for self-containment);
#   8. DIGEST identical-subset report (BONUS — accumulation order differs
#      legitimately; tolerance layer is the gate).
#
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/tests/sa0165_run_scaleup.sh
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
CB_SO="$CUBLAS163/libcublas.so.13"
CLT_SO="$CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0165_WORK:-$HOME/sa0165-work}"
LOGDIR="$WORK/runs/$(date +%Y%m%d-%H%M%S)"
E2E="$TESTS/sa0165_gpt2_e2e.py"
AUDIT="$TESTS/sa0165_kernel_audit.py"
MATRIX="$TESTS/sa0164_sdpa_matrix.py"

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
say "== artifacts (md5 — must match the SA-0162/0163/0164 records) =="
md5sum "$CUDART_COMPAT" "$CB_SO" "$CLT_SO" | tee "$LOGDIR/artifacts.md5"
echo

# ----------------------------------------------------------------------
# Part 1 — the four stack configs (the E2E proper)
# ----------------------------------------------------------------------
say "== Part 1: E2E runs (A official / B cublas-pair / C FULL / D cudart) =="
run_cfg() { # <tag> <stack-name> <preload-or-empty>
    local tag="$1" stack="$2" preload="$3"
    echo "-- config $tag (stack=$stack) --"
    if [[ -n "$preload" ]]; then
        ( SA0165_STACK="$stack" LD_PRELOAD="$preload" \
            "$VENV_PY" "$E2E" > "$LOGDIR/${tag}.log" 2>&1 )
    else
        ( SA0165_STACK="$stack" \
            "$VENV_PY" "$E2E" > "$LOGDIR/${tag}.log" 2>&1 )
    fi
    local rcx=$?
    echo "   rc=$rcx"
    grep -E 'VERDICT|E7-' "$LOGDIR/${tag}.log" | sed 's/^/   /' || true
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
# Part 2 — A1 dual-criteria, part b: LD_DEBUG=libs under FULL compat.
# (part a = /proc/self/maps, inside each run's E7 — self-validating.)
# HARD checks: official cublas/cudart paths must NOT appear (soname dedup;
# SA-0164 坑 7: dedup-able families keep the wide grep — zero even at the
# "trying file" level).  cudnn: REPORTED (DT_NEEDED structural; trying ≠
# init line types distinguished).
# ----------------------------------------------------------------------
say "== Part 2: A1-LDDEBUG (loader log under FULL compat) =="
( SA0165_STACK=full LD_PRELOAD="$CUDART_COMPAT $CB_SO $CLT_SO" LD_DEBUG=libs \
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
# Part 3 — kernel audit under FULL compat (GPT-2 workload, torch profiler):
# positive evidence of WHO computed the results — our GEMM kernel names
# (inherited assets, recompiled sm_89) + torch-native kernels via our launch
# chain + SDPA on the torch path; ZERO cudnn kernels.
# ----------------------------------------------------------------------
say "== Part 3: kernel audit under FULL compat (GPT-2 workload) =="
( SA0165_STACK=full LD_PRELOAD="$CUDART_COMPAT $CB_SO $CLT_SO" \
    "$VENV_PY" "$AUDIT" > "$LOGDIR/kernel_audit_compat.log" 2>&1 ) \
    || echo "   (audit run exited non-zero — verdicts below)"
if grep -q 'gemm_sgemm_fp32' "$LOGDIR/kernel_audit_compat.log"; then
    say "audit: OUR fp32 GEMM kernel ran (gemm_sgemm_fp32)"
else
    fail "audit: gemm_sgemm_fp32 NOT found (GEMM executor unproven?)"
fi
if grep -q '_scaled_dot_product' "$LOGDIR/kernel_audit_compat.log"; then
    say "audit: SDPA aten path present (torch kernels, not cudnn)"
    grep -oE 'aten::_scaled_dot_product_[a-z_]+|pytorch_flash::flash_fwd|fmha_cutlass[A-Za-z0-9_]*' \
        "$LOGDIR/kernel_audit_compat.log" | sort -u | head -8 | sed 's/^/   /' || true
else
    say "audit: NOTE — SDPA aten marker not found (check fp32 routing)"
fi
if grep -qiE 'cudnn_generated|xmma|cudnn.*kernel' "$LOGDIR/kernel_audit_compat.log"; then
    grep -iE 'cudnn_generated|xmma|cudnn.*kernel' "$LOGDIR/kernel_audit_compat.log" | head -5
    fail "audit: cudnn kernel signature present (cudnn executed?!)"
else
    say "audit: ZERO cudnn kernel signatures"
fi
say "fp16 section (half GEMM + flash-class routing):"
sed -n '/AUDIT-FP16-BEGIN/,/AUDIT-FP16-END/p' \
    "$LOGDIR/kernel_audit_compat.log" | grep -E 'gemm|flash|fmha' | head -8 | sed 's/^/   /' || true
say "KV-cache decode section (cache-update chain):"
sed -n '/AUDIT-KVCACHE-BEGIN/,/AUDIT-KVCACHE-END/p' \
    "$LOGDIR/kernel_audit_compat.log" | grep -E 'gemm|cat|index|copy' | head -8 | sed 's/^/   /' || true
echo

# ----------------------------------------------------------------------
# Part 4 — gate trace under FULL compat (any hit = a coverage gap to name;
# OQ-32 Philox candidate: E5 sampling runs INSIDE this trace).
# ----------------------------------------------------------------------
say "== Part 4: gate trace under FULL compat (expect ZERO gate hits) =="
( SA0165_STACK=full OCRT_COMPAT_GATE_TRACE=1 \
    LD_PRELOAD="$CUDART_COMPAT $CB_SO $CLT_SO" \
    "$VENV_PY" "$E2E" > "$LOGDIR/C_gatetrace.log" 2>&1 ) \
    || echo "   (gatetrace run exited non-zero — verdicts below)"
if grep -qE 'GATE' "$LOGDIR/C_gatetrace.log"; then
    grep -E 'GATE' "$LOGDIR/C_gatetrace.log" | head -10 | sed 's/^/   /' || true
    fail "gate trace: gate hit(s) on the GPT-2/generation path"
else
    say "gate trace: ZERO gate hits (GPT-2 + KV-cache + sampling fully covered)"
fi
grep -E 'VERDICT' "$LOGDIR/C_gatetrace.log" | sed 's/^/   /' || true
echo

# ----------------------------------------------------------------------
# Part 5 — SDPA availability matrix, FULL side (SA-0164 probe REUSED;
# official side recorded in SA-0164 — torch dispatch property, unchanged).
# UNAVAILABLE cells = torch dispatch facts (flash/fp32), NOT failures.
# ----------------------------------------------------------------------
say "== Part 5: SDPA availability matrix (FULL side; cudnn disabled) =="
: > "$LOGDIR/matrix_table.txt"
for b in flash mem_efficient math; do
    for d in fp32 fp16 bf16; do
        ( SA0164_STACK=full LD_PRELOAD="$CUDART_COMPAT $CB_SO $CLT_SO" \
            "$VENV_PY" "$MATRIX" "$b" "$d" \
            > "$LOGDIR/mx_${b}_${d}_full.log" 2>&1 )
        rcf=$?
        vf="$(grep -h 'VERDICT' "$LOGDIR/mx_${b}_${d}_full.log" | tail -1)"
        echo "  ${b}/${d}: full rc=$rcf [${vf:-NO-VERDICT}]" \
            | tee -a "$LOGDIR/matrix_table.txt"
        if [[ $rcf -ne 0 ]]; then
            fail "matrix $b/$d non-zero exit (rc_full=$rcf)"
        fi
        if [[ -z "$vf" ]]; then
            fail "matrix $b/$d missing VERDICT (process died? gap evidence)"
        fi
    done
done
echo

# ----------------------------------------------------------------------
# Part 6 — cross-run verdicts (tokens)
# ----------------------------------------------------------------------
say "== Part 6: cross-run token comparison =="
for tag in A B C D; do
    grep -h 'E3-TOKENS\|E4-TOKENS' "$LOGDIR/${tag}.log" \
        > "$LOGDIR/tok_${tag}.txt" 2>/dev/null || true
    grep -h 'E5-SAMPLE-TOKENS\|E6-TOKENS\|E6B-TOKENS' "$LOGDIR/${tag}.log" \
        > "$LOGDIR/htok_${tag}.txt" 2>/dev/null || true
done
if diff -q "$LOGDIR/tok_A.txt" "$LOGDIR/tok_B.txt" > /dev/null 2>&1 \
   && diff -q "$LOGDIR/tok_A.txt" "$LOGDIR/tok_C.txt" > /dev/null 2>&1 \
   && diff -q "$LOGDIR/tok_A.txt" "$LOGDIR/tok_D.txt" > /dev/null 2>&1; then
    say "fp32 tokens (E3 KV-cache / E4 greedy): IDENTICAL across A/B/C/D"
    sed 's/^/   /' "$LOGDIR/tok_A.txt"
else
    fail "fp32 tokens DIVERGE across configs (see tok_*.txt)"
fi
say "DATA tokens (E5 sampled / E6 fp16 / E6B bf16 — reported, not gated):"
for tag in A B C D; do
    echo "   [$tag] $(cat "$LOGDIR/htok_${tag}.txt" 2>/dev/null | tr '\n' ' ')"
done
if diff -q "$LOGDIR/htok_A.txt" "$LOGDIR/htok_C.txt" > /dev/null 2>&1; then
    say "DATA tokens: A==C identical (bonus)"
else
    say "DATA tokens: A!=C (expected near — RNG/accumulation-order flips;"
    say "   near-tie diagnostics in the per-config logs attribute any flip)"
fi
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

say "== SUMMARY =="
say "logs: $LOGDIR"
say "artifacts md5: $LOGDIR/artifacts.md5"
say "--- SDPA availability matrix (FULL side) ---"
cat "$LOGDIR/matrix_table.txt"
if [[ $rc -eq 0 ]]; then
    say "VERDICT: SA0165-SCALEUP BATTERY PASS"
else
    say "VERDICT: SA0165-SCALEUP BATTERY FAIL (see ** lines above)"
fi
exit $rc
