#!/usr/bin/env bash
# SA-0162: inspect the flash gate-trace log (the battery's only red line).
set -uo pipefail
L=$(ls -dt "$HOME"/ocrt-compat-build/logs/*/ 2>/dev/null | head -1)
F="$L/s3_flash_gatetrace.log"
echo "FILE=$F"
ls -la "$F" 2>&1
echo "== full content =="
cat "$F" 2>&1
echo "== grep GATE (case-sensitive) =="
grep -n 'GATE' "$F" 2>&1
echo "rc=$?"
echo "== grep -ci gate (case-insensitive) =="
grep -inc 'gate' "$F" 2>&1
echo "== grep -n gate (case-insensitive) =="
grep -in 'gate' "$F" 2>&1 | head -10
