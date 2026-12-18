#!/usr/bin/env bash
# SA-0163 Stage-1 pre-forensics (TEST-ONLY, read-only): torch CUDA lib
# cublas wiring facts that determine the compat libcublas shape:
#   F1  libtorch_cuda.so DT_NEEDED (does it NEED libcublas / libcublasLt?)
#   F2  undefined cublas* / cublasLt* symbol references (count + list)
#   F3  official wheel libcublas.so.13 / libcublasLt.so.13 version nodes
#       (readelf -V) + sample symbol versioning (nm -D @@)
#   F4  libtorch_cuda relocations against cublas symbols: versioned or not?
#   F5  lazy vs BIND_NOW (determines whether unimplemented-but-uncalled
#       symbols can stay unresolved)
#   F6  ldd resolution of cublas sonames from libtorch_cuda
# Red lines: venv read-only (readelf/nm/ldd only); no system libs touched.
set -uo pipefail

VENV_PY="$(ls -d "$HOME"/opencuda-venv-manual/bin/python 2>/dev/null | head -1)"
SP="$(dirname "$(dirname "$VENV_PY")")/lib/$(basename "$(dirname "$VENV_PY")")/site-packages"
# fall back to the conventional layout if the above mis-resolves
if [[ ! -d "$SP/torch" ]]; then
    SP="$(ls -d "$HOME"/opencuda-venv-manual/lib/python3*/site-packages | head -1)"
fi
TL="$SP/torch/lib"
NV="$SP/nvidia/cu13/lib"

echo "== F0 layout =="
echo "site-packages: $SP"
echo "torch/lib:     $TL"
ls "$TL"/libtorch_cuda.so "$NV"/libcublas.so.13 "$NV"/libcublasLt.so.13

echo
echo "== F1 libtorch_cuda.so DT_NEEDED =="
readelf -d "$TL/libtorch_cuda.so" | grep NEEDED

echo
echo "== F2 undefined cublas references in libtorch_cuda.so =="
nm -D --undefined-only "$TL/libtorch_cuda.so" | grep -ic cublas || true
nm -D --undefined-only "$TL/libtorch_cuda.so" | grep -i cublas | awk '{print $NF}' | sort | tee /tmp/sa0163_undef_cublas.txt | head -100

echo
echo "== F2b undefined cublas references in libtorch_cuda_linalg (lazy lib, informational) =="
if [[ -f "$TL/libtorch_cuda_linalg.so" ]]; then
    nm -D --undefined-only "$TL/libtorch_cuda_linalg.so" | grep -ic cublas || true
fi

echo
echo "== F3 official wheel version nodes =="
echo "-- libcublas.so.13 --"
readelf -V "$NV/libcublas.so.13" 2>/dev/null | sed -n '1,40p'
echo "-- libcublasLt.so.13 --"
readelf -V "$NV/libcublasLt.so.13" 2>/dev/null | sed -n '1,40p'
echo "-- sample symbols (versioned?) --"
nm -D "$NV/libcublas.so.13" | grep -E ' (cublasCreate_v2|cublasGemmEx|cublasSetStream_v2|cublasSgemm_v2)$| (cublasCreate_v2|cublasGemmEx|cublasSetStream_v2|cublasSgemm_v2)@@' | head
nm -D "$NV/libcublasLt.so.13" | grep -E 'cublasLt(Create|Matmul|MatmulAlgoGetHeuristic)@@?' | head

echo
echo "== F4 libtorch_cuda relocations against cublas (version binding?) =="
readelf -r "$TL/libtorch_cuda.so" | grep -i cublas | head -40
echo "(total:)"
readelf -r "$TL/libtorch_cuda.so" | grep -ci cublas || true

echo
echo "== F5 lazy binding? =="
readelf -d "$TL/libtorch_cuda.so" | grep -E 'BIND_NOW|FLAGS' || echo "(no BIND_NOW/FLAGS -> lazy)"

echo
echo "== F6 ldd resolution from libtorch_cuda =="
ldd "$TL/libtorch_cuda.so" 2>/dev/null | grep -iE 'cublas|cudart|libcuda' || true

echo
echo "== F7 python/torch import chain libs that NEED cublas (who loads what) =="
for lib in "$TL"/*.so; do
    n="$(readelf -d "$lib" 2>/dev/null | grep -c 'NEEDED.*libcublas')"
    if [[ "$n" != "0" ]]; then
        echo "-- $(basename "$lib") --"
        readelf -d "$lib" | grep 'NEEDED.*libcublas'
    fi
done
