#!/usr/bin/env bash
# SA-0173 — standalone compile check of the new pipe kernel (CPU-only, no
# GPU needed): register/smem footprint per variant + ptxas warnings.
set -uo pipefail
REPO=/mnt/d/workspace/github/OpenCuda
CB="$REPO/src/foundation/compat/cublas"
OUT="$HOME/sa0173-work/compile-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
/usr/local/cuda-13.0/bin/nvcc -cubin -arch=sm_89 --ptxas-options=-v \
    "$CB/cublas163_pipe_kernel.cu" -o "$OUT/gemm163_pipe.cubin" 2>&1 | tee "$OUT/ptxas.log"
echo "rc=$?"
ls -la "$OUT/"
echo "== kernel symbols in cubin =="
/usr/local/cuda-13.0/bin/cuobjdump -symbols "$OUT/gemm163_pipe.cubin" 2>/dev/null | grep -E 'c163_gemm_pipe' | head -20
echo "SA0173-COMPILE-CHECK-DONE out=$OUT"
