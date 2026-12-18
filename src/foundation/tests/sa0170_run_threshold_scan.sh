#!/usr/bin/env bash
# SA-0170 — small-dispatch threshold scan runner: pipe0 (inherited) vs
# pipe2 (pipe64) vs pipe1 (dispatch, as-configured). Finds the empirical
# crossover blocks64 where pipe32 stops winning.
set -uo pipefail
REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
PROBE="$REPO/src/foundation/tests/sa0170_probe_threshold_scan.py"
WORK="${SA0170_WORK:-$HOME/sa0170-work}"
LOGDIR="$WORK/scan/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOGDIR"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
for mode in 0 2 1; do
    ( env OCRT_C163_PIPE="$mode" LD_PRELOAD="$PRELOAD" \
        "$VENV_PY" "$PROBE" > "$LOGDIR/scan_pipe$mode.log" 2>&1 )
    echo "mode$mode rc=$?"
done
"$VENV_PY" - "$LOGDIR" <<'PYEOF'
import re, sys
logdir = sys.argv[1]
def parse(path):
    rx = re.compile(r"^SCAN m=(\d+) n=(\d+) k=(\d+) blocks64=(\d+) "
                    r"us=([\d.]+)")
    out = {}
    for line in open(path):
        m = rx.match(line)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = (
                int(m.group(4)), float(m.group(5)))
    return out
a = parse(f"{logdir}/scan_pipe0.log")
b = parse(f"{logdir}/scan_pipe2.log")
c = parse(f"{logdir}/scan_pipe1.log")
print(f"\n{'m':>6}{'n':>7}{'blocks64':>10}{'pipe0_us':>10}{'pipe64_us':>10}"
      f"{'pipe1_us':>10}{'pick':>8}  (pick = faster of pipe64/pipe32-as-in-pipe1)")
for key in sorted(a):
    b64, u0 = a[key]
    _, u64 = b[key]
    _, u1 = c[key]
    pick = "pipe32" if u1 < u64 * 0.97 else ("pipe64" if u64 < u1 * 0.97 else "tie")
    print(f"{key[0]:>6}{key[1]:>7}{b64:>10}{u0:>10.1f}{u64:>10.1f}"
          f"{u1:>10.1f}{pick:>8}")
PYEOF
echo "logs: $LOGDIR"
