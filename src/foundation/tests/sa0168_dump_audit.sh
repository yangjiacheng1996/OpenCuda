#!/usr/bin/env bash
# SA-0168 — dump FULL r8 DEVK catalog + search conv evidence anywhere in logs.
set -uo pipefail
L="${1:-$HOME/sa0168-work/vision/20261218-215312}"

echo "== FULL r8 DEVK catalog (97) =="
grep 'DEVK' "$L/r8_audit.log" | sed 's/^/  /'

echo
echo "== any 'conv' (case-insens) anywhere in r8 log =="
grep -in 'conv' "$L/r8_audit.log" | head -10 || echo "  NONE"

echo
echo "== aten ops count line + first/last DEVK =="
grep -E 'AUDIT-digit' "$L/r8_audit.log"
