#!/usr/bin/env bash
# SA-0170 — text prefill shapes (SA-0167 probe, bf16 rows) under
# OCRT_C163_PIPE=0/1/2 (inherited / pipe+dispatch / pipe64-only),
# FULL compat only. Answers: does the small-dispatch threshold (72) pick
# the faster variant for the m=121 families?
set -uo pipefail
REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
PROBE="$REPO/src/foundation/tests/sa0167_probe_prefill_gemm.py"
WORK="${SA0170_WORK:-$HOME/sa0170-work}"
LOGDIR="$WORK/textperf/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOGDIR"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
for mode in 0 1 2; do
    echo "== PIPE=$mode shapes (bf16) =="
    ( env OCRT_C163_PIPE="$mode" LD_PRELOAD="$PRELOAD" \
        "$VENV_PY" "$PROBE" --suite shapes > "$LOGDIR/shapes_pipe$mode.log" 2>&1 )
    echo "   rc=$?"
done
"$VENV_PY" - "$LOGDIR" <<'PYEOF'
import re, sys
logdir = sys.argv[1]
def parse(path):
    rx = re.compile(r"^PGEMM (\S+) bf16 (\S+) m=(\d+) n=(\d+) k=(\d+) "
                    r"dev_us=([\d.]+) tflops=([\d.]+)")
    out = {}
    for line in open(path):
        m = rx.match(line)
        if m:
            out[(m.group(1), m.group(2))] = (float(m.group(6)),
                                             float(m.group(7)))
    return out
a = parse(f"{logdir}/shapes_pipe0.log")
b = parse(f"{logdir}/shapes_pipe1.log")
c = parse(f"{logdir}/shapes_pipe2.log")
print(f"\n{'family/route':<28}{'pipe0_us':>10}{'pipe1_us':>10}{'pipe2_us':>10}"
      f"{'sp1':>7}{'sp2':>7}")
for key in sorted(a):
    if key not in b or key not in c:
        continue
    u0, _ = a[key]
    u1, _ = b[key]
    u2, _ = c[key]
    print(f"{key[0]+'/'+key[1]:<28}{u0:>10.1f}{u1:>10.1f}{u2:>10.1f}"
          f"{u0/u1:>7.2f}{u0/u2:>7.2f}")
PYEOF
echo "logs: $LOGDIR"
