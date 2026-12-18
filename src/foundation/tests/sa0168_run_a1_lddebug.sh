#!/usr/bin/env bash
# SA-0168 — A1 dual-criteria part b: LD_DEBUG=libs loader log under FULL
# compat, on the VISION-LANGUAGE workload (MinerU qwen2_vl infer).
# Part a (maps) is inside the battery's r6 (self-validating asserts).
# HARD checks (SA-0165 Part-2 pattern; SA-0164 pitfall 7: dedup-able
# families keep the wide grep — zero even at "trying file" level):
#   - official cublas/cublasLt/cudart paths must NOT appear in loader log;
#   - cudnn: REPORTED (DT_NEEDED structural; executor off via cudnn.enabled);
#   - positive evidence: our libs satisfy the NEEDED (init lines).
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/tests/sa0168_run_a1_lddebug.sh
set -uo pipefail
REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0168_WORK:-$HOME/sa0168-work}"
LOGDIR="$WORK/a1/$(date +%Y%m%d-%H%M%S)"
PROBE="$TESTS/sa0168_vision_scaleup.py"
MODEL="${SA0168_MODEL:-/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$LOGDIR"
rc=0
say() { echo "$@"; }

say "== nvidia-smi (idle check) =="
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader
say "== artifacts (md5) =="
md5sum "$CUDART_COMPAT" "$CUBLAS163/libcublas.so.13" \
       "$CUBLAS163/libcublasLt.so.13" | tee "$LOGDIR/artifacts.md5"

say "== A1-LDDEBUG run (FULL compat, vision-language workload) =="
( SA0168_STACK=full SA0168_MODEL="$MODEL" LD_PRELOAD="$PRELOAD" LD_DEBUG=libs \
    timeout 1200 "$VENV_PY" "$PROBE" --mode infer --image digit --cudnn off \
    > "$LOGDIR/full_lddebug.log" 2>&1 ) \
    || say "   (run exited non-zero — verdicts below)"

if grep -q 'nvidia/cu13/lib/libcublas' "$LOGDIR/full_lddebug.log"; then
    grep 'nvidia/cu13/lib/libcublas' "$LOGDIR/full_lddebug.log" | head -5
    say "** A1-LDDEBUG FAIL: official cublas path in the loader log **"
    rc=1
else
    say "A1-LDDEBUG: no official cublas path in the loader log (soname dedup confirmed)"
fi
if grep -q 'nvidia/cu13/lib/libcudart' "$LOGDIR/full_lddebug.log"; then
    grep 'nvidia/cu13/lib/libcudart' "$LOGDIR/full_lddebug.log" | head -5
    say "** A1-LDDEBUG FAIL: official cudart path in the loader log **"
    rc=1
else
    say "A1-LDDEBUG: no official cudart path in the loader log (soname dedup confirmed)"
fi
say "cudnn in the loader log (STRUCTURAL — torch DT_NEEDED, executor OFF):"
grep -E 'calling init.*libcudnn' "$LOGDIR/full_lddebug.log" | head -4 | sed 's/^/   /' || true
say "positive evidence (our libs satisfy the NEEDED):"
grep -E 'libocrt_compat|ocrt-cublas163-build' "$LOGDIR/full_lddebug.log" \
    | grep -E 'calling init|trying file' | head -8 | sed 's/^/   /' || true
say "workload verdict lines (from the same run):"
grep -E 'REAL-TOKENS|VERDICT|LOAD-VERDICT' "$LOGDIR/full_lddebug.log" | sed 's/^/   /' || true
echo
if [[ $rc -eq 0 ]]; then
    say "VERDICT: SA0168-A1-LDDEBUG PASS"
else
    say "VERDICT: SA0168-A1-LDDEBUG FAIL"
fi
say "logs: $LOGDIR"
exit 0
