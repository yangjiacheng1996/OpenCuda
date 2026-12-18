#!/usr/bin/env bash
# SA-0168 — post-battery evidence extraction (read-only grep over battery logs).
# Usage: bash src/foundation/tests/sa0168_extract_evidence.sh [logdir]
set -uo pipefail
L="${1:-$HOME/sa0168-work/vision/20261218-215312}"

echo "== r8 audit: conv/flash/gemm/gemv device kernels =="
grep -E 'DEVK' "$L/r8_audit.log" | grep -Ei 'conv|flash|fmha|gemm|gemv' | head -25

echo
echo "== r8 audit summary lines =="
grep -E 'AUDIT-digit (aten|cudnn)' "$L/r8_audit.log"

echo
echo "== R1 digests (r4 official-cudnnon / r5 official-cudnnoff / r6 FULL-cudnnoff) =="
for f in r4_infer_off_default r5_infer_off_nocudnn r6_infer_full; do
    printf '%-28s ' "$f:"
    grep -h 'DIGEST R1digit' "$L/$f.log" || echo "(none)"
done

echo
echo "== NEAR-TIE lines (any run) =="
grep -l 'NEAR-TIE' "$L"/r*.log 2>/dev/null || echo "  none"

echo
echo "== r7 GATE line count =="
grep -c 'GATE' "$L/r7_gatetrace.log" || echo 0

echo
echo "== r8 full DEVK catalog (count + our-kernel lines) =="
grep -c 'DEVK' "$L/r8_audit.log"
grep 'DEVK' "$L/r8_audit.log" | grep -E 'gemm_|gemv_|c163_' | head

echo
echo "== text/shape outputs (all stacks) =="
grep -h 'R2-.*-TEXT' "$L/r10_ocr_full.log" "$L/r11_ocr_official.log" \
    "$L/r12_ocr_cpu.log" "$L/r13_shape_full.log" "$L/r14_shape_official.log"

echo
echo "== MEM lines (r6 FULL target) =="
grep 'MEM\[' "$L/r6_infer_full.log"

echo
echo "== vision-tower-specific aten ops in audit (sanity: conv/LN/rope present) =="
grep -E 'aten::' "$L/r8_audit.log" | grep -Ei 'conv|layer_norm|native_layer|cos|sin|index|scatter|embedding' | head -15
