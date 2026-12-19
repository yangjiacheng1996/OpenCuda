#!/usr/bin/env bash
# SA-0174 — enumerate cublas refs across torch's WHOLE linalg stack, not just
# cusolver.  The g2 discovery run showed torch.linalg.solve_triangular dlopens
# libtorch_cuda_linalg.so (torch's linalg extension), which has its OWN cublas
# refs (cublasDzasum_v2 — first failure) beyond cusolver's 130.  SA-0166 saw
# cusolver's refs first (loader resolves DT_NEEDED deps before the needing
# lib's own refs); now cusolver resolves, libtorch_cuda_linalg's refs surface.
# CLEAN-ROOM: nm/readelf read-only structure observation (public symbol names).
set -uo pipefail
TORCH_LIB="$HOME/opencuda-venv-manual/lib/python3.12/site-packages/torch/lib"
CUSPARSE="$HOME/opencuda-venv-manual/lib/python3.12/site-packages/nvidia/cu13/lib/libcusparse.so.12"
OUR_CB="$HOME/ocrt-cublas163-build/libcublas.so.13"
OUR_CLT="$HOME/ocrt-cublas163-build/libcublasLt.so.13"
WORK="${SA0174_WORK:-$HOME/sa0174-work}"
mkdir -p "$WORK"

# our export surface (suffix-stripped, T symbols)
{ nm -D --defined-only "$OUR_CB"; nm -D --defined-only "$OUR_CLT"; } \
    | awk '$2=="T"{print $3}' | sed 's/@.*//' | sort -u > "$WORK/our_exports.txt"

for LIB in "$TORCH_LIB/libtorch_cuda_linalg.so" "$CUSPARSE"; do
    [[ -f "$LIB" ]] || { echo "SKIP (absent): $LIB"; continue; }
    base="$(basename "$LIB")"
    echo "=============================================================="
    echo "== $base =="
    echo "-- DT_NEEDED (structure):"
    readelf -d "$LIB" 2>/dev/null | grep NEEDED | sed 's/^/     /'
    echo "-- undefined cublas* refs (nm -D, version-tag stripped):"
    nm -D "$LIB" 2>/dev/null | grep ' U ' | grep -oE 'cublas[A-Za-z0-9_]*' \
        | grep -vxE 'cublas|cublasLt' | sort -u > "$WORK/${base}_refs.txt"
    echo "   distinct cublas refs: $(wc -l < "$WORK/${base}_refs.txt")"
    echo "-- of those, satisfied by our surface:"
    comm -12 "$WORK/${base}_refs.txt" "$WORK/our_exports.txt" | sed 's/^/     HAVE /'
    echo "-- MISSING (in $base refs, not in our surface):"
    comm -23 "$WORK/${base}_refs.txt" "$WORK/our_exports.txt" | sed 's/^/     MISS /'
    echo "   missing count: $(comm -23 "$WORK/${base}_refs.txt" "$WORK/our_exports.txt" | wc -l)"
    echo
done

echo "=============================================================="
echo "== UNION gap: cublas refs from {cusolver, libtorch_cuda_linalg, cusparse} NOT in our surface =="
CUS_REF="$WORK/refs_names.txt"   # from sa0174_probe_cusolver_gap.sh (132 tokens)
# strip artifacts from cusolver refs too
grep -vxE 'cublas|cublasLt' "$CUS_REF" 2>/dev/null | sort -u > "$WORK/cusolver_refs_clean.txt" || cp "$WORK/refs_names.txt" "$WORK/cusolver_refs_clean.txt"
cat "$WORK/cusolver_refs_clean.txt" \
    "$WORK/libtorch_cuda_linalg.so_refs.txt" \
    "$WORK/libcusparse.so.12_refs.txt" 2>/dev/null \
    | sort -u > "$WORK/stack_all_refs.txt"
echo "   union distinct cublas refs across stack: $(wc -l < "$WORK/stack_all_refs.txt")"
comm -23 "$WORK/stack_all_refs.txt" "$WORK/our_exports.txt" > "$WORK/stack_gap.txt"
echo "   union MISSING from our surface: $(wc -l < "$WORK/stack_gap.txt")"
echo "-- the union gap (what's still needed beyond the 102 we filled):"
sed 's/^/     /' "$WORK/stack_gap.txt"
echo "STACK-REFS-DONE"
