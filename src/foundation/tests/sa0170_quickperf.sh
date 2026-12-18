#!/usr/bin/env bash
# SA-0170 quick perf check — e5 vision shapes + e4 squares, pipe ON
# (default, mode 1) vs OFF (OCRT_C163_PIPE=0), FULL compat only.
set -uo pipefail
REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
PROBE="$REPO/src/foundation/tests/sa0170_probe_gemm_deepopt.py"
WORK="${SA0170_WORK:-$HOME/sa0170-work}"
LOGDIR="$WORK/quickperf/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOGDIR"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
for mode in 0 1; do
    echo "== PIPE=$mode e5 =="
    ( env OCRT_C163_PIPE="$mode" LD_PRELOAD="$PRELOAD" \
        "$VENV_PY" "$PROBE" --suite e5 > "$LOGDIR/e5_pipe$mode.log" 2>&1 )
    echo "   rc=$?"
    echo "== PIPE=$mode e4 =="
    ( env OCRT_C163_PIPE="$mode" LD_PRELOAD="$PRELOAD" \
        "$VENV_PY" "$PROBE" --suite e4 > "$LOGDIR/e4_pipe$mode.log" 2>&1 )
    echo "   rc=$?"
done
"$VENV_PY" - "$LOGDIR" <<'PYEOF'
import re, sys
logdir = sys.argv[1]
def parse(path, suite):
    rx = re.compile(rf"^DP {suite} (\S+) bf16 m=(\d+) n=(\d+) k=(\d+) "
                    r"dev_us=([\d.]+) tflops=([\d.]+)")
    out = {}
    for line in open(path):
        m = rx.match(line)
        if m:
            out[m.group(1)] = (float(m.group(5)), float(m.group(6)))
    return out
for suite in ("e5", "e4"):
    a = parse(f"{logdir}/{suite}_pipe0.log", suite)
    b = parse(f"{logdir}/{suite}_pipe1.log", suite)
    print(f"\n== {suite}: inherited (pipe0) | pipelined (pipe1) ==")
    print(f"{'tag':<22}{'us_off':>10}{'us_pipe':>10}{'speedup':>9}"
          f"{'tf_old':>8}{'tf_new':>8}")
    for tag in a:
        if tag not in b:
            continue
        u0, t0 = a[tag]
        u1, t1 = b[tag]
        print(f"{tag:<22}{u0:>10.1f}{u1:>10.1f}{u0/u1:>9.2f}"
              f"{t0:>8.2f}{t1:>8.2f}")
PYEOF
echo "logs: $LOGDIR"
