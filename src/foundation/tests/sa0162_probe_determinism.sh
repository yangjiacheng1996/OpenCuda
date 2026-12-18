#!/usr/bin/env bash
# SA-0162: probe-build determinism check — rebuild the sa0162 funcattr
# probe twice from unchanged sources, compare md5 (the battery recorded
# two different md5s for it across builds while the .so stayed identical —
# locate the non-determinism source).
set -uo pipefail
REPO=/mnt/d/workspace/github/OpenCuda
TESTS="$REPO/src/foundation/tests"
CUDA_HOME=/usr/local/cuda-13.0
NVCC="$CUDA_HOME/bin/nvcc"
ARCH=sm_89
W="$HOME/sa0162-work/det"
mkdir -p "$W"

for i in 1 2; do
    "$NVCC" -fatbin "$TESTS/sa0162_funcattr_kernels.cu" -arch="$ARCH" -o "$W/blob$i.fatbin"
    "$NVCC" -c "$TESTS/sa0162_funcattr_kernels.cu" -arch="$ARCH" -o "$W/k$i.o"
    "$NVCC" -c "$TESTS/sa0162_funcattr_probe.cu" -arch="$ARCH" -o "$W/p$i.o"
    g++ "$W/p$i.o" "$W/k$i.o" -o "$W/probe$i" \
        -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64" -ldl
done

echo "== md5 per artifact =="
md5sum "$W/blob1.fatbin" "$W/blob2.fatbin" \
       "$W/k1.o" "$W/k2.o" \
       "$W/p1.o" "$W/p2.o" \
       "$W/probe1" "$W/probe2"

echo "== first differing section (p1.o vs p2.o) =="
for s in $(readelf -S "$W/p1.o" | awk '/^  \[/ {print $2}' | tr -d '[]' ); do
    a=$(readelf -x "$s" "$W/p1.o" 2>/dev/null | md5sum)
    b=$(readelf -x "$s" "$W/p2.o" 2>/dev/null | md5sum)
    [[ "$a" != "$b" ]] && echo "DIFF in section $s"
done
echo "== done =="
