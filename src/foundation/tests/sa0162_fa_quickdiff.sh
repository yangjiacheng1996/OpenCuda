#!/usr/bin/env bash
# SA-0162: quick funcattr differential (official vs compat) — fast iteration
# loop before the full battery.
set -uo pipefail
BUILD="${OCRT_COMPAT_BUILD:-$HOME/ocrt-compat-build}"
WORK="$BUILD/sa0162"
OUT="$HOME/sa0162-work"
mkdir -p "$OUT"
echo "== nvidia-smi =="
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
echo "== official =="
"$WORK/sa0162_funcattr_probe" "$WORK/sa0162_blob.fatbin" > "$OUT/fa_off.log" 2>&1
echo "rc=$?"
echo "== compat =="
LD_PRELOAD="$BUILD/libocrt_compat.so" "$WORK/sa0162_funcattr_probe" "$WORK/sa0162_blob.fatbin" > "$OUT/fa_com.log" 2>&1
echo "rc=$?"
echo "== diff =="
if diff "$OUT/fa_off.log" "$OUT/fa_com.log"; then
    echo "IDENTICAL"
else
    echo "DIVERGENCE (above)"
fi
