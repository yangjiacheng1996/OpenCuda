#!/usr/bin/env bash
# SA-0161 (T-foundation-llm-feasibility-probe) — READ-ONLY library forensics.
# Questions answered (all via nm/readelf observation of the venv wheels +
# WSL driver — zero modification, zero linking):
#   F3a: do the nvidia wheel compute libs (cublas/cublasLt/cudnn/...) carry
#        ANY libcudart symbol reference? (SA-0159 said "zero" — re-verified
#        here for the LLM-relevant libs, giving the gap-map its basis.)
#   F3b: what do they NEED (driver libcuda? each other?) — the real dep graph
#        of the GEMM path.
#   F4 : does the WSL driver export any GEMM/matrix primitive? (independent-
#        GEMM route question: driver API = memory/module/launch only?)
# Usage: bash sa0161_forensics_libs.sh   (inside WSL Ubuntu-24.04)
set -uo pipefail

VENV="$HOME/opencuda-venv-manual"
SP="$VENV/lib/python3.12/site-packages"
DRIVER=/usr/lib/wsl/lib/libcuda.so.1

echo "== F0: locate the LLM-relevant wheel libs =="
find "$SP/nvidia" -maxdepth 3 \( -name 'libcublas*' -o -name 'libcudnn*' \) 2>/dev/null \
  | grep -vE '\.(h|py|pyi)$' | sort | head -40

echo
echo "== F3a: cudart symbol references in each lib (expect ZERO) =="
for lib in \
    "$SP"/nvidia/cu13/lib/libcublas.so.13 \
    "$SP"/nvidia/cu13/lib/libcublasLt.so.13 \
    "$SP"/nvidia/cudnn/lib/libcudnn.so.9 ; do
    if [[ -f "$lib" ]]; then
        n=$(nm -D --undefined-only "$lib" 2>/dev/null | grep -cE '\b(cuda|__cuda)[A-Za-z_]' || true)
        echo "$(basename "$lib"): cudart-like undefined refs = $n"
        if [[ "$n" != "0" ]]; then
            nm -D --undefined-only "$lib" 2>/dev/null \
              | grep -E '\b(cuda|__cuda)[A-Za-z_]' | head -10
        fi
    else
        echo "$(basename "$lib"): NOT FOUND"
    fi
done

echo
echo "== F3b: DT_NEEDED of the GEMM-path libs (who links whom) =="
for lib in \
    "$SP"/nvidia/cu13/lib/libcublas.so.13 \
    "$SP"/nvidia/cu13/lib/libcublasLt.so.13 \
    "$SP"/nvidia/cudnn/lib/libcudnn.so.9 ; do
    if [[ -f "$lib" ]]; then
        echo "--- $(basename "$lib") ---"
        readelf -d "$lib" 2>/dev/null | grep NEEDED
    fi
done

echo
echo "== F3c: which torch libs reference cublas/cublasLt symbols (who calls) =="
for lib in "$SP"/torch/lib/libtorch_cuda.so "$SP"/torch/lib/libc10_cuda.so \
           "$SP"/torch/lib/libtorch_cuda_linalg.so ; do
    if [[ -f "$lib" ]]; then
        nb=$(nm -D --undefined-only "$lib" 2>/dev/null | grep -cE 'cublas' || true)
        nl=$(nm -D --undefined-only "$lib" 2>/dev/null | grep -cE 'cublasLt' || true)
        nd=$(nm -D --undefined-only "$lib" 2>/dev/null | grep -cE '\bcudnn' || true)
        echo "$(basename "$lib"): cublas*=$nb cublasLt*=$nl cudnn*=$nd"
    else
        echo "$(basename "$lib"): NOT FOUND"
    fi
done
echo "-- sample: cublas symbols torch_cuda wants (first 25) --"
nm -D --undefined-only "$SP/torch/lib/libtorch_cuda.so" 2>/dev/null \
  | grep -oE 'cublas[A-Za-z0-9_]*' | sort -u | head -25
echo "-- FULL: all cublas* + cublasLt* undefined symbols in libtorch_cuda.so --"
nm -D --undefined-only "$SP/torch/lib/libtorch_cuda.so" 2>/dev/null \
  | grep -oE 'cublas(Lt)?[A-Za-z0-9_]*' | sort -u
echo "-- FULL: all cudnn* undefined symbols in libtorch_cuda.so --"
nm -D --undefined-only "$SP/torch/lib/libtorch_cuda.so" 2>/dev/null \
  | grep -oE 'cudnn[A-Za-z0-9_]*' | sort -u | head -90

echo
echo "== F4: driver GEMM/matrix primitive check (expect NONE) =="
nm -D --defined-only "$DRIVER" 2>/dev/null | grep -icE 'gemm|matrix' || true
nm -D --defined-only "$DRIVER" 2>/dev/null | grep -iE 'gemm|matrix' | head -5 || true
echo "(0 / empty = driver API exposes no GEMM primitive — independent GEMM"
echo " must be a self-written kernel launched via cuLaunchKernel)"

echo
echo "== F5: driver export count (context for the record) =="
nm -D --defined-only "$DRIVER" 2>/dev/null | grep -c ' T ' || true
