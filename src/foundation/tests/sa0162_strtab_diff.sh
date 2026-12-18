#!/usr/bin/env bash
# SA-0162: what differs in .strtab between two probe.o builds?
set -uo pipefail
W="$HOME/sa0162-work/det"
readelf -p .strtab "$W/p1.o" > "$W/st1.txt" 2>&1
readelf -p .strtab "$W/p2.o" > "$W/st2.txt" 2>&1
diff "$W/st1.txt" "$W/st2.txt" | head -30
echo "== kernels.o =="
readelf -p .strtab "$W/k1.o" > "$W/kt1.txt" 2>&1
readelf -p .strtab "$W/k2.o" > "$W/kt2.txt" 2>&1
diff "$W/kt1.txt" "$W/kt2.txt" | head -20
