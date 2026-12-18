#!/usr/bin/env bash
# SA-0166 micro-probe runner — Qwen3.5 new op families (solve_triangular /
# depthwise conv1d) + OQ-39 batched-launch measurement.
#
# Configs (each a fresh process; GPU idle-checked first, serial):
#   official (TEST-ONLY, no preload)  x  solve / conv(cudnn on) / bmm
#   FULL compat (LD_PRELOAD trio)     x  solve / conv(cudnn on) / conv(cudnn off) / bmm
#   official + trace shim             x  bmm entry-point trace (which cublas
#                                         API does torch.bmm call officially)
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0166_WORK:-$HOME/sa0166-work}"
LOGDIR="$WORK/newops/$(date +%Y%m%d-%H%M%S)"
PROBE="$TESTS/sa0166_probe_newops.py"
SP="$(ls -d "$HOME"/opencuda-venv-manual/lib/python3*/site-packages | head -1)"

mkdir -p "$LOGDIR"
rc=0
fail() { rc=1; echo "** $1 **"; }
say()  { echo "$@"; }

say "== nvidia-smi (GPU idle check) =="
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv \
    | tee "$LOGDIR/nvidia-smi.csv"
echo

run_case() { # run_case <name> <preload-or-empty> <env-assignments> <suite>
    local name="$1" preload="$2" envs="$3" suite="$4"
    say "-- run: $name (suite=$suite)"
    if [[ -n "$preload" ]]; then
        ( env $envs LD_PRELOAD="$preload" "$VENV_PY" "$PROBE" --suite "$suite" \
            > "$LOGDIR/${name}.log" 2>&1 )
    else
        ( env $envs "$VENV_PY" "$PROBE" --suite "$suite" \
            > "$LOGDIR/${name}.log" 2>&1 )
    fi
    local r=$?
    say "   rc=$r"
    grep -E 'SOLVE-VERDICT|S166-.*-DONE|EXC|cudnn-kernel-signatures|BMM .*:' \
        "$LOGDIR/${name}.log" | sed 's/^/   /' || true
    [[ $r -ne 0 ]] && fail "$name non-zero exit (suite=$suite)"
    echo
}

run_case official_solve  ""                        ""                  solve
run_case full_solve      "$PRELOAD"                ""                  solve
run_case official_conv_on  ""                      "SA0166_CUDNN=on"   conv
run_case full_conv_on      "$PRELOAD"              "SA0166_CUDNN=on"   conv
run_case official_conv_off ""                      "SA0166_CUDNN=off"  conv
run_case full_conv_off     "$PRELOAD"              "SA0166_CUDNN=off"  conv
run_case official_bmm    ""                        ""                  bmm
run_case full_bmm         "$PRELOAD"               ""                  bmm

say "== trace shim: torch.bmm entry points on the OFFICIAL stack (TEST-ONLY) =="
gcc -std=gnu11 -Wall -Wextra -O2 -fPIC -shared \
    -Wl,--version-script="$TESTS/sa0163_trace_shim.map" \
    -o "$WORK/libsa0163_trace_shim.so" "$TESTS/sa0163_trace_shim.c" \
    -ldl -pthread || fail "trace shim build"
if [[ -f "$WORK/libsa0163_trace_shim.so" ]]; then
    ( SA0163_WHEEL_LIBDIR="$SP/nvidia/cu13/lib" \
      LD_PRELOAD="$WORK/libsa0163_trace_shim.so" \
      "$VENV_PY" - <<'PYEOF' > "$LOGDIR/official_bmm_trace.log" 2>&1
import torch
torch.backends.cuda.enable_cudnn_sdp(False)
torch.manual_seed(0)
A = torch.randn(64, 512, 512, device="cuda")
B = torch.randn(64, 512, 512, device="cuda")
print("SECTION bmm-fp32", flush=True)
for _ in range(3):
    torch.bmm(A, B)
torch.cuda.synchronize()
print("SECTION bmm-bf16", flush=True)
A = A.bfloat16(); B = B.bfloat16()
for _ in range(3):
    torch.bmm(A, B)
torch.cuda.synchronize()
print("BMM-TRACE-DONE", flush=True)
PYEOF
    )
    say "rc=$?"
    grep -cE 'SA0163-TRACE (cublasGemmStridedBatchedEx|cublasLtMatmul|cublasSgemm)' \
        "$LOGDIR/official_bmm_trace.log" | sed 's/^/   gemm-family trace lines: /'
    grep -E 'SA0163-TRACE cublasGemmStridedBatchedEx handle|SA0163-TRACE cublasLtMatmul handle' \
        "$LOGDIR/official_bmm_trace.log" | head -8 | sed 's/^/   /' || true
    echo
fi

say "== SUMMARY =="
say "logs: $LOGDIR"
if [[ $rc -eq 0 ]]; then
    say "VERDICT: SA0166-NEWOPS PROBE RUN COMPLETE (data recorded)"
else
    say "VERDICT: SA0166-NEWOPS PROBE RUN COMPLETE WITH ERRORS (see ** lines)"
fi
exit $rc
