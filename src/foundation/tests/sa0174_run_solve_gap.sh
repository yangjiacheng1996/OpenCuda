#!/usr/bin/env bash
# SA-0174 Stage-1 discovery runner — cusolver coexistence gap.
#
# Run matrix (serial; GPU idle-checked; fresh process each):
#   1 official control   solve_triangular + maps (no preload) — the reference
#   2 FULL compat        solve_triangular + maps + STUB TRACE (discovery:
#                        which Tier-B stubs does the cusolver path call?)
#   3 FULL compat dlopen-only   isolate the dlopen layer (RTLD_NOW resolve)
#
# The TRACE is the Edison discovery instrument: OCRT_C163_STUB_TRACE=1 makes
# each Tier-B stub print its name on first call.  Whatever names appear = the
# symbols cusolver ACTUALLY calls in the solve_triangular path = the promote-
# to-real worklist for the next iteration.  Symbols that never appear stay
# safe stubs (existence-only is enough for dlopen).
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0174_WORK:-$HOME/sa0174-work}"
LOGDIR="$WORK/solvegap/$(date +%Y%m%d-%H%M%S)"
PROBE="$TESTS/sa0174_probe_solve_gap.py"

mkdir -p "$LOGDIR"
rc=0

echo "== nvidia-smi (GPU idle check) =="
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv | tee "$LOGDIR/nvidia-smi.csv"
echo
echo "== artifacts (md5) =="
md5sum "$CUDART_COMPAT" "$CUBLAS163/libcublas.so.13" "$CUBLAS163/libcublasLt.so.13" | tee "$LOGDIR/artifacts.md5"
echo "  compat libcublas export count: $(nm -D --defined-only "$CUBLAS163/libcublas.so.13" | awk '$2=="T"' | wc -l)"
echo

run() { # run <name> <preload-or-empty> <extra-env-k=v...> -- <probe-args...>
    local name="$1" preload="$2"; shift 2
    local envs=()
    while [[ $# -gt 0 && "$1" != "--" ]]; do envs+=("$1"); shift; done
    [[ "${1:-}" == "--" ]] && shift
    echo "-- run: $name"
    if [[ -n "$preload" ]]; then
        ( env "${envs[@]}" SA0174_STACK=full LD_PRELOAD="$preload" \
            "$VENV_PY" "$PROBE" "$@" > "$LOGDIR/$name.log" 2>&1 )
    else
        ( env "${envs[@]}" SA0174_STACK=official \
            "$VENV_PY" "$PROBE" "$@" > "$LOGDIR/$name.log" 2>&1 )
    fi
    local r=$?
    echo "   rc=$r  (log: $LOGDIR/$name.log)"
    grep -E 'DLOPEN|SOLVE|MAPS|VERDICT|STUB-CALLED|S174' "$LOGDIR/$name.log" | sed 's/^/   /'
    echo
}

# 1) official control (no preload) — reference behavior
run g1_official_control "" -- --stage all

# 2) FULL compat + STUB TRACE — the discovery run
run g2_full_traced "$PRELOAD" OCRT_C163_STUB_TRACE=1 -- --stage all

# 3) FULL compat, dlopen layer only (isolate resolve from solve)
run g3_full_dlopen "$PRELOAD" -- --stage dlopen

echo "== STUB TRACE summary (g2): which Tier-B stubs did cusolver call? =="
if grep -q 'STUB-CALLED' "$LOGDIR/g2_full_traced.log"; then
    grep 'STUB-CALLED' "$LOGDIR/g2_full_traced.log" | sort | uniq -c | sed 's/^/   /'
    echo "   ^^ THESE are the promote-to-real worklist (cusolver actually calls them)"
else
    echo "   (no stub calls recorded — cusolver solve path may be self-contained,"
    echo "    or it called a pre-existing HAVE symbol / Tier-A setter)"
fi
echo
echo "== DLOPEN verdicts =="
grep -h 'DLOPEN' "$LOGDIR"/g*.log | sed 's/^/   /'
echo
echo "== SOLVE verdicts =="
grep -h 'SOLVE-VERDICT' "$LOGDIR"/g*.log | sed 's/^/   /'
echo
echo "logs: $LOGDIR"
echo "SA0174-SOLVE-GAP-RUNNER-DONE"
