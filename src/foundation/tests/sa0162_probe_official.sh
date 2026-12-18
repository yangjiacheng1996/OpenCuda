#!/usr/bin/env bash
# SA-0162: build the funcattr probe (TEST-ONLY) and run the OFFICIAL side
# (no preload) — observe-first (SA-0161 pitfall 4: smoke the official side
# before reading any signal).
set -uo pipefail
REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
TESTS="$REPO/src/foundation/tests"
CUDA_HOME=/usr/local/cuda-13.0
WORK="${SA0162_WORK:-$HOME/sa0162-work}"
mkdir -p "$WORK"

echo "== nvidia-smi (GPU idle check) =="
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv

ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '.' | tr -d ' ')"
echo "arch=$ARCH"

NVCC="$CUDA_HOME/bin/nvcc"
"$NVCC" -fatbin "$TESTS/sa0162_funcattr_kernels.cu" -arch="$ARCH" -o "$WORK/sa0162_blob.fatbin" || exit 1
"$NVCC" -c "$TESTS/sa0162_funcattr_kernels.cu" -arch="$ARCH" -o "$WORK/sa0162_kernels.o" || exit 1
"$NVCC" -c "$TESTS/sa0162_funcattr_probe.cu" -arch="$ARCH" -o "$WORK/sa0162_probe.o" || exit 1
g++ "$WORK/sa0162_probe.o" "$WORK/sa0162_kernels.o" -o "$WORK/sa0162_funcattr_probe" \
    -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64" -ldl || exit 1
echo "built: $WORK/sa0162_funcattr_probe"

echo "== official run (no preload) =="
"$WORK/sa0162_funcattr_probe" "$WORK/sa0162_blob.fatbin" 2>&1 | tee "$WORK/funcattr_official.log"
echo "rc=$?"
