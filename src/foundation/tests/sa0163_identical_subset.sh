#!/usr/bin/env bash
set -uo pipefail
L="$HOME/ocrt-cublas163-build/logs/20261218-184237"
echo "== byte-identical subset (A==B) =="
comm -12 "$L/digest_A.txt" "$L/digest_B.txt"
echo
echo "== differing subset (A!=B) =="
comm -23 "$L/digest_A.txt" "$L/digest_B.txt"
echo
echo "== B vs C digests identical? =="
if diff -q "$L/digest_B.txt" "$L/digest_C.txt" > /dev/null 2>&1; then
    echo "YES — B and C digests fully identical"
else
    echo "NO:"
    diff "$L/digest_B.txt" "$L/digest_C.txt" | head
fi
