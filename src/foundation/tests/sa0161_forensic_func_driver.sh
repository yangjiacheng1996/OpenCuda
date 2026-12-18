#!/usr/bin/env bash
# SA-0161 forensic: driver export check for the func/attribute family
# (the flash-attention gap promotion route) + occupancy family.
set -uo pipefail
DRIVER=/usr/lib/wsl/lib/libcuda.so.1
echo "== driver exports: cuFunc* / cuOccupancy* =="
nm -D --defined-only "$DRIVER" | grep -E 'cuFunc|cuOccupancy' | sort
echo
echo "== compat 106-symbol map: func/occupancy family =="
grep -nE 'Func|Occupancy' /mnt/d/workspace/github/OpenCuda/src/foundation/compat/libcudart159.map
