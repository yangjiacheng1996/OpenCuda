#!/usr/bin/env bash
# SA-0162: inspect the latest battery log dir — key verdict lines.
set -uo pipefail
L=$(ls -dt "$HOME"/ocrt-compat-build/logs/*/ 2>/dev/null | head -1)
echo "LOGDIR=$L"
[[ -z "$L" ]] && exit 1
echo "== verdict lines =="
grep -hE "PASS /|FAILED|IDENTICAL|DIVERGENCE|LOUD-WALL|funcattr differential|E2E DIFF|A1 EVIDENCE|ZERO gate|gate hit|robust:|wall compat|stage3 differential|DIFF:" "$L"/*.log "$L"/*.txt 2>/dev/null | sort | uniq -c | sort -rn | head -40
echo
echo "== x159 legacy801 tail =="
tail -3 "$L/x159_legacy801.log" 2>/dev/null
echo
echo "== mem/ext/mt tails =="
for p in compat_mem_probe_regression compat_ext_probe compat_mt_probe; do
    echo "-- $p:"; tail -2 "$L/$p.log" 2>/dev/null
done
echo
echo "== timing2 (if present) =="
grep -E "per_iter_us" "$L/timing2_official.log" 2>/dev/null | sed 's/^/off| /'
grep -E "per_iter_us" "$L/timing2_compat.log" 2>/dev/null | sed 's/^/com| /'
echo
echo "== flash verdict =="
grep -hE "VERDICT" "$L"/s3_attn_flash_*.log 2>/dev/null
echo
echo "== stage3 all-route verdicts (compat) =="
grep -hE "VERDICT" "$L"/s3_attn_*_compat.log 2>/dev/null | sort | uniq -c
