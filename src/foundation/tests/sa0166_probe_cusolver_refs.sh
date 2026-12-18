#!/usr/bin/env bash
# SA-0166 — read-only structural observation: which cublas symbols does the
# OFFICIAL libcusolver.so.12 reference (undefined, must resolve at its dlopen)?
# (nm read-only = public structural observation, SA-0163/0164 precedent.)
set -uo pipefail
CUS="$HOME/opencuda-venv-manual/lib/python3.12/site-packages/nvidia/cu13/lib/libcusolver.so.12"
OUR_CB="$HOME/ocrt-cublas163-build/libcublas.so.13"
OUR_CLT="$HOME/ocrt-cublas163-build/libcublasLt.so.13"

echo "== cusolver undefined cublas* refs =="
nm -D "$CUS" | grep ' U ' | grep -o 'cublas[A-Za-z0-9_]*' | sort -u > /tmp/sa0166_cusolver_refs.txt
wc -l /tmp/sa0166_cusolver_refs.txt
cat /tmp/sa0166_cusolver_refs.txt
echo

echo "== of those, which does our compat cublas ALREADY export? =="
nm -D --defined-only "$OUR_CB" | awk '{print $3}' | sort -u > /tmp/sa0166_our_cb_exports.txt
nm -D --defined-only "$OUR_CLT" | awk '{print $3}' | sort -u > /tmp/sa0166_our_clt_exports.txt
cat /tmp/sa0166_our_cb_exports.txt /tmp/sa0166_our_clt_exports.txt | sort -u > /tmp/sa0166_our_exports.txt
comm -12 /tmp/sa0166_cusolver_refs.txt /tmp/sa0166_our_exports.txt | sed 's/^/   HAVE: /'
echo "-- missing (cusolver needs, we lack):"
comm -23 /tmp/sa0166_cusolver_refs.txt /tmp/sa0166_our_exports.txt | sed 's/^/   MISS: /'
comm -23 /tmp/sa0166_cusolver_refs.txt /tmp/sa0166_our_exports.txt | wc -l | sed 's/^/   missing count: /'
echo

echo "== version nodes required by cusolver refs (readelf) =="
readelf -V "$CUS" 2>/dev/null | grep -B2 -A2 'libcublas' | head -20 || true
echo
echo "== does cusolver have DT_NEEDED on libcublas? (structure) =="
readelf -d "$CUS" | grep NEEDED | sed 's/^/   /'
echo CUSOLVER-REFS-DONE
