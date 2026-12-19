#!/usr/bin/env bash
# SA-0174 — RAW undefined-symbol classification for libtorch_cuda_linalg.so.
# The substring extraction (cublas[A-Za-z0-9_]*) conflated real C cublas API
# refs with C++ MANGLED refs (mangled names embed type names like
# "cublasSideMode_t"; grep grabbed the "cublas..." substring).  Classify by
# the FULL symbol name + version tag:
#   A: cublas<Name>@libcublas.so.13   -> real C cublas API (we must provide)
#   B: _Z... (Itanium mangled C++)     -> torch's own C++ (resolved from
#                                          libtorch_cuda/libtorch_cpu, SKIP)
#   C: anything else                   -> inspect
set -uo pipefail
LIB="$HOME/opencuda-venv-manual/lib/python3.12/site-packages/torch/lib/libtorch_cuda_linalg.so"
OUR_CB="$HOME/ocrt-cublas163-build/libcublas.so.13"
OUR_CLT="$HOME/ocrt-cublas163-build/libcublasLt.so.13"
WORK="${SA0174_WORK:-$HOME/sa0174-work}"

{ nm -D --defined-only "$OUR_CB"; nm -D --defined-only "$OUR_CLT"; } \
    | awk '$2=="T"{print $3}' | sed 's/@.*//' | sort -u > "$WORK/our_exports.txt"

echo "== ALL undefined symbols mentioning cublas (full name + version) =="
nm -D "$LIB" | grep ' U ' | grep -i cublas | sed 's/^ *U *//' | sort > "$WORK/linalg_undefined_raw.txt"
echo "   total: $(wc -l < "$WORK/linalg_undefined_raw.txt")"
echo
echo "== Category A: cublas<Name>@libcublas*.so.* (real C cublas API) =="
grep -E '^cublas[A-Za-z0-9_]*@(libcublas|libcublasLt)\.so' "$WORK/linalg_undefined_raw.txt" \
    | sed 's/@.*//' | sort -u > "$WORK/linalg_catA.txt"
echo "   count: $(wc -l < "$WORK/linalg_catA.txt")"
echo "== Category B: Itanium-mangled C++ (_Z prefix) =="
grep -cE '^_Z' "$WORK/linalg_undefined_raw.txt" || true
grep -E '^_Z' "$WORK/linalg_undefined_raw.txt" | head -20 | sed 's/^/   /'
echo
echo "== Category C: other (non-_Z, non-cublas@lib) =="
grep -vE '^(_Z|cublas[A-Za-z0-9_]*@(libcublas|libcublasLt)\.so)' "$WORK/linalg_undefined_raw.txt" | sed 's/^/   /' || echo "   (none)"
echo
echo "== Category A gap: which real C cublas refs are MISSING from our surface =="
comm -23 "$WORK/linalg_catA.txt" "$WORK/our_exports.txt" > "$WORK/linalg_catA_gap.txt"
echo "   catA total: $(wc -l < "$WORK/linalg_catA.txt")   satisfied: $(comm -12 "$WORK/linalg_catA.txt" "$WORK/our_exports.txt" | wc -l)   MISSING: $(wc -l < "$WORK/linalg_catA_gap.txt")"
sed 's/^/     MISS /' "$WORK/linalg_catA_gap.txt"
echo
echo "== do the mangled (_Z) refs carry a libcublas version tag? (would mean loader wants them from OUR cublas) =="
grep -E '^_Z' "$WORK/linalg_undefined_raw.txt" | grep -c 'libcublas' || echo "   0 (mangled refs are NOT libcublas-versioned -> resolved from torch libs, correctly skipped)"
echo RAW-CLASSIFY-DONE
