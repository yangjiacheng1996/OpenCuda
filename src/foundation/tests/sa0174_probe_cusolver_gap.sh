#!/usr/bin/env bash
# SA-0174 — read-only structural observation (nm; public symbol names only):
# the cusolver<->cublas coexistence gap, with the SA-0166 probe's extraction
# bug FIXED (nm -D prints "name@@version"; SA-0166's awk '{print $3}' kept
# the suffix so comm matched NOTHING — re-derived here: strip "@*").
#
# Inputs (read-only):
#   official libcusolver.so.12  (venv torch lib — nm structure observation)
#   our compat libcublas/Lt     ($SA0163_BUILD)
# Outputs:
#   $SA0174_WORK/refs_all.txt        all undefined cublas* refs (+version node)
#   $SA0174_WORK/refs_cublas13.txt   refs requiring version libcublas.so.13
#   $SA0174_WORK/our_exports.txt     our exported names (suffix stripped)
#   $SA0174_WORK/have.txt            refs we already satisfy
#   $SA0174_WORK/miss.txt            refs we lack  (THE 104 list)
set -uo pipefail

CUS="$HOME/opencuda-venv-manual/lib/python3.12/site-packages/nvidia/cu13/lib/libcusolver.so.12"
OUR_CB="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}/libcublas.so.13"
OUR_CLT="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}/libcublasLt.so.13"
WORK="${SA0174_WORK:-$HOME/sa0174-work}"
mkdir -p "$WORK"

echo "== [1] official cusolver: undefined cublas* refs (nm -D, read-only) =="
nm -D "$CUS" | grep ' U ' | grep -oE 'cublas[A-Za-z0-9_]*' | sort -u > "$WORK/refs_names.txt"
echo "   total distinct cublas* undefined names: $(wc -l < "$WORK/refs_names.txt")"

echo
echo "== [2] which version node do those refs carry? (readelf -V + dynsym) =="
# Pair each undefined cublas* ref with its version index:
#   nm -D --undefined-only gives names; readelf --dyn-sym gives version indices;
#   .gnu.version maps index -> node name. Simpler robust path: objdump -T.
objdump -T "$CUS" 2>/dev/null | grep -E ' UND ' | grep -oE 'cublas[A-Za-z0-9_]*[^ ]*' \
    | sed 's/[[:space:]]*$//' | sort -u > "$WORK/refs_verbatim.txt" || true
echo "   objdump verbatim lines (name[@version]):"
sed 's/^/     /' "$WORK/refs_verbatim.txt" | head -8
echo "     ..."
echo "   refs whose version tag is libcublas.so.13:"
grep -c 'libcublas\.so\.13' "$WORK/refs_verbatim.txt" || true

echo
echo "== [3] our compat export surface (suffix-stripped) =="
{ nm -D --defined-only "$OUR_CB"; nm -D --defined-only "$OUR_CLT"; } \
    | awk '$2=="T"{print $3}' | sed 's/@.*//' | sort -u > "$WORK/our_exports.txt"
echo "   our exports (classic+Lt, T only): $(wc -l < "$WORK/our_exports.txt")"

echo
echo "== [4] gap: refs we satisfy vs refs we lack =="
comm -12 "$WORK/refs_names.txt" "$WORK/our_exports.txt" > "$WORK/have.txt"
comm -23 "$WORK/refs_names.txt" "$WORK/our_exports.txt" > "$WORK/miss.txt"
echo "   HAVE: $(wc -l < "$WORK/have.txt")"
echo "   MISS: $(wc -l < "$WORK/miss.txt")"
echo "   --- HAVE list:"
sed 's/^/     HAVE /' "$WORK/have.txt"
echo "   --- MISS list:"
sed 's/^/     MISS /' "$WORK/miss.txt"

echo
echo "== [5] MISS classification (family x type x 64-bit x config) =="
awk '
{
  n=$0
  t=substr(n,7,1)          # S/D/C/Z/H type letter (cublas+<T>)
  is64=(n ~ /_64$/)
  fam=n
  sub(/^cublas/,"",fam)
  if (is64) sub(/_64$/,"",fam)
  # config/state family keywords
  if (fam ~ /^Set|^Get|^Matrix|Async|Atomics|Emulation|Environment|Sparsity|Logger|Api|Stream|Pointer|Math|Direction|Fill|Diag/) cls="config"
  else cls="op"
  print cls"\t"(is64?"64":"32")"\t"t"\t"n
}' "$WORK/miss.txt" > "$WORK/miss_classified.tsv"
echo "   by class:"
cut -f1 "$WORK/miss_classified.tsv" | sort | uniq -c | sed 's/^/     /'
echo "   by type letter:"
cut -f3 "$WORK/miss_classified.tsv" | sort | uniq -c | sed 's/^/     /'
echo "   by 64-bit:"
cut -f2 "$WORK/miss_classified.tsv" | sort | uniq -c | sed 's/^/     /'
echo "   config-family members:"
grep '^config' "$WORK/miss_classified.tsv" | cut -f4 | sed 's/^/     CFG /' || true
echo "   op-family by operation (suffix after type letter):"
awk -F'\t' '$1=="op"{o=$4; sub(/^cublas./,"",o); sub(/_v2_64$/,"",o); sub(/_v2$/,"",o); sub(/_64$/,"",o); print o}' "$WORK/miss_classified.tsv" | sort | uniq -c | sort -rn | sed 's/^/     /'
echo
echo "SA0174-GAP-ENUM DONE (work dir: $WORK)"
