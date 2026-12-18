#!/usr/bin/env bash
# SA-0162 forensic: func/attribute family — driver exports (nm) + public
# cuda.h declarations + runtime header declarations. Read-only; the ONLY
# inputs are the WSL driver binary (nm) and PUBLIC headers (transcription).
set -uo pipefail
DRIVER=/usr/lib/wsl/lib/libcuda.so.1
CUDA_INC=/usr/local/cuda-13.0/include

echo "== [F1] driver exports: cuFunc* / cuOccupancy* (nm -D, read-only) =="
nm -D --defined-only "$DRIVER" | grep -E ' T (cuFunc|cuOccupancy)' | sort
echo

echo "== [F2] public cuda.h: CUfunction_attribute enum =="
awk '/typedef enum CUfunction_attribute_enum/,/} CUfunction_attribute;/' "$CUDA_INC/cuda.h" | grep -E 'CU_FUNC_ATTRIBUTE|enum' | head -40
echo

echo "== [F3] public cuda.h: cuFuncSetAttribute / cuFuncGetAttribute decls =="
grep -n -B2 -A6 'cuFuncSetAttribute(CUfunction' "$CUDA_INC/cuda.h" | head -30
grep -n -B2 -A6 'cuFuncGetAttribute(int' "$CUDA_INC/cuda.h" | head -30
echo

echo "== [F4] public cuda.h: cuOccupancyMaxActiveBlocksPerMultiprocessor* decls =="
grep -n -A6 'cuOccupancyMaxActiveBlocksPerMultiprocessor(int' "$CUDA_INC/cuda.h" | head -40
echo

echo "== [F5] public cuda_runtime_api.h: cudaFuncSetAttribute / cudaFuncGetAttributes decls =="
grep -n -B1 -A3 'cudaFuncSetAttribute(const void' "$CUDA_INC/cuda_runtime_api.h" | head -20
grep -n -B1 -A3 'cudaFuncGetAttributes(struct' "$CUDA_INC/cuda_runtime_api.h" | head -20
grep -n -B1 -A4 'cudaOccupancyMaxActiveBlocksPerMultiprocessor(' "$CUDA_INC/cuda_runtime_api.h" | head -30
echo

echo "== [F6] enum cudaFuncAttribute (runtime) — location + values =="
grep -rn 'cudaFuncAttributeMaxDynamicSharedMemorySize' "$CUDA_INC" --include='*.h' | head -5
echo

echo "== [F7] struct cudaFuncAttributes (driver_types.h) =="
awk '/struct cudaFuncAttributes/,/^};/' "$CUDA_INC/driver_types.h" | head -80
echo

echo "== [F8] driver cuFuncSetAttribute/GetAttribute/Occupancy doc lines (cuda.h) =="
grep -n 'cuFuncSetAttribute\|cuFuncGetAttribute\|cuOccupancyMaxActiveBlocksPerMultiprocessor' "$CUDA_INC/cuda.h" | head -20
