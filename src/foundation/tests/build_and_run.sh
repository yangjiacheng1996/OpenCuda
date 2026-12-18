#!/usr/bin/env bash
# SA-0154 spike: build (+ optionally run) the ocrt foundation spike.
#
# Out-of-tree by design: artifacts go to $OCRT_BUILD (WSL ext4, default
# $HOME/ocrt-spike-build) — never into the repo, never into the main CMake
# build (taskbook red line: spike stays out of the main build).
#
# Usage (inside WSL Ubuntu):
#   bash src/foundation/tests/build_and_run.sh          # build only
#   bash src/foundation/tests/build_and_run.sh --run    # build + GPU run
set -euo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
BUILD="${OCRT_BUILD:-$HOME/ocrt-spike-build}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
CC="${CC:-gcc}"
SRC="$REPO/src/foundation"
OCRT_SRC="$SRC/ocrt/ocrt_driver.c $SRC/ocrt/ocrt.c"

mkdir -p "$BUILD"
echo "== build (out-of-tree → $BUILD) =="

# 1) selftest: pure ocrt + driver (dlopen). NO cudart, NO toolkit headers.
"$CC" -std=c11 -Wall -Wextra -O2 -I"$SRC/ocrt" \
    $OCRT_SRC "$SRC/tests/ocrt_selftest.c" \
    -o "$BUILD/ocrt_selftest" -ldl

# 2) differential probe: TEST-ONLY observer — links cudart solely to observe
#    official behavior (the foundation itself never does).
"$CC" -std=c11 -Wall -Wextra -O2 -I"$SRC/ocrt" -I"$CUDA_HOME/include" \
    $OCRT_SRC "$SRC/tests/ocrt_diff_probe.c" \
    -o "$BUILD/ocrt_diff_probe" -ldl \
    -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"

# 3) SA-0155 streams/events selftest: pure ocrt (dlopen driver). NO cudart.
"$CC" -std=c11 -Wall -Wextra -O2 -I"$SRC/ocrt" \
    $OCRT_SRC "$SRC/tests/ocrt_se_selftest.c" \
    -o "$BUILD/ocrt_se_selftest" -ldl

# 4) SA-0155 streams/events differential probe: TEST-ONLY observer (cudart).
"$CC" -std=c11 -Wall -Wextra -O2 -I"$SRC/ocrt" -I"$CUDA_HOME/include" \
    $OCRT_SRC "$SRC/tests/ocrt_se_diff_probe.c" \
    -o "$BUILD/ocrt_se_diff_probe" -ldl \
    -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"

echo "built OK: $BUILD/ocrt_selftest  $BUILD/ocrt_diff_probe"
echo "built OK: $BUILD/ocrt_se_selftest  $BUILD/ocrt_se_diff_probe"

# Red-line self-checks (taskbook §二):
#  (1) source level, comment-stripped (gcc -E removes comments): the
#      foundation code must not reference official runtime APIs / forward layer.
for f in "$SRC"/ocrt/*.c; do
    if "$CC" -E -I"$SRC/ocrt" "$f" | grep -nE 'cudaMalloc|cudaFree|cudaMemcpy|cudaMemset|cuda_runtime|cudart|OPENCUDA_FORWARD'; then
        echo "RED-LINE VIOLATION: $f references official runtime/forward layer in code" >&2
        exit 2
    fi
done
#  (2) binary level: the selftest binaries must link NO CUDA library at all
#      (the driver is loaded at runtime via dlopen, so it cannot appear here).
for bin in "$BUILD/ocrt_selftest" "$BUILD/ocrt_se_selftest"; do
    if ldd "$bin" | grep -iE 'libcuda'; then
        echo "RED-LINE VIOLATION: $bin links a CUDA library" >&2
        exit 2
    fi
done
echo "red-line checks: PASS (no cudart/forward refs in foundation code; selftest binaries link no CUDA lib)"

if [[ "${1:-}" == "--run" ]]; then
    echo "== nvidia-smi (confirm GPU idle before running) =="
    nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
    echo
    echo "== ocrt_selftest =="
    "$BUILD/ocrt_selftest"
    echo
    echo "== ocrt_diff_probe =="
    "$BUILD/ocrt_diff_probe"
    echo
    echo "== ocrt_se_selftest (SA-0155 streams/events) =="
    "$BUILD/ocrt_se_selftest"
    echo
    echo "== ocrt_se_diff_probe (SA-0155 streams/events) =="
    "$BUILD/ocrt_se_diff_probe"
fi
