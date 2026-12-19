#!/usr/bin/env bash
# SA-0173 — one-shot smoke of the bigm probe on both stacks (validity +
# timing + memory headroom check; NOT part of the statistical battery).
set -uo pipefail
REPO=/mnt/d/workspace/github/OpenCuda
VENV_PY="$HOME/opencuda-venv-manual/bin/python"
CUDART_COMPAT="$HOME/ocrt-compat-build/libocrt_compat.so"
CUBLAS163="$HOME/ocrt-cublas163-build"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
OUT="$HOME/sa0173-work/smoke-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== GPU idle check =="
nvidia-smi --query-compute-apps=pid --format=csv,noheader
echo "== official (no preload) =="
t0=$(date +%s)
"$VENV_PY" "$TESTS/sa0173_probe_bigm_gemm.py" > "$OUT/official.log" 2>&1
echo "rc=$? dur=$(( $(date +%s) - t0 ))s"
echo "== full (LD_PRELOAD dual compat) =="
t0=$(date +%s)
LD_PRELOAD="$PRELOAD" "$VENV_PY" "$TESTS/sa0173_probe_bigm_gemm.py" > "$OUT/full.log" 2>&1
echo "rc=$? dur=$(( $(date +%s) - t0 ))s"
echo "== official.log =="
cat "$OUT/official.log"
echo "== full.log =="
cat "$OUT/full.log"
echo "SA0173-SMOKE-DONE out=$OUT"
