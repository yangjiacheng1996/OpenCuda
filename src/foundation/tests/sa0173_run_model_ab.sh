#!/usr/bin/env bash
# SA-0173 — model-level A/B battery (text prefill / vision prefill4 + the
# rest of the SA-0166/0169 axes) for ONE FULL-stack kernel mode vs the
# official stack.  Methodology = sa0172_run_variance.sh VERBATIM family
# (interleaved, pair order flips, cooled, N-run, env lines, smoke gate).
# Manifest schema = sa0172 8-field -> sa0172_analyze.py analyzes AS-IS.
#
# Usage:
#   SA0173_MODEL_MODE=3 SA0173_TAG=pipe3 bash sa0173_run_model_ab.sh
# Env overrides:
#   SA0173_MODEL_MODE  OCRT_C163_PIPE for the FULL stack (default 1)
#   SA0173_N           measured runs per axis x stack (default 9)
#   SA0173_COOLDOWN    cooldown seconds (default 12)
#   SA0173_AXES        "text vision" (default)
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0173_WORK:-$HOME/sa0173-work}"
TAG="${SA0173_TAG:-model-mode${SA0173_MODEL_MODE:-1}}"
MODE="${SA0173_MODEL_MODE:-1}"
RUN="$WORK/model-$TAG/$(date +%Y%m%d-%H%M%S)"
N="${SA0173_N:-9}"
COOLDOWN="${SA0173_COOLDOWN:-12}"
AXES="${SA0173_AXES:-text vision}"
QWEN25="${SA0165_MODEL:-/home/lucy/sa0093/models/Qwen2.5-1.5B-Instruct}"
MINERU="${SA0169_MODEL:-/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B}"
RUN_TIMEOUT="${SA0173_RUN_TIMEOUT:-1200}"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

mkdir -p "$RUN"
MANIFEST="$RUN/manifest.tsv"   # axis kind stack idx rc dur_s temp_after log
ENVCSV="$RUN/env.csv"
: > "$MANIFEST"
: > "$ENVCSV"

say() { echo "$@" | tee -a "$RUN/runner_console.log"; }

gpu_env_line() {
    local tag="$1" row
    row="$(nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used \
        --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | tr ',' ',')"
    local now iso
    now="$(date +%s)"
    iso="$(date -Is 2>/dev/null || date)"
    echo "$tag,$now,$iso,$row" >> "$ENVCSV"
}

wait_idle() {
    local waited=0 apps
    while (( waited < 90 )); do
        apps="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')"
        [[ -z "$apps" ]] && return 0
        sleep 2
        waited=$((waited + 2))
    done
    say "   WARN: GPU not idle after 90s — proceeding"
    return 0
}

cool() {
    wait_idle
    gpu_env_line "pre-cool"
    sleep "$COOLDOWN"
    gpu_env_line "post-cool"
}

probe_cmd() { # probe_cmd <axis> <stack>
    local axis="$1" stack="$2"
    local pre=""
    [[ "$stack" == "full" ]] && pre="LD_PRELOAD='$PRELOAD' OCRT_C163_PIPE=$MODE"
    case "$axis" in
      text)
        echo "$pre SA0166_STACK=$stack SA0165_MODEL=$QWEN25 $VENV_PY $TESTS/sa0166_probe_throughput.py" ;;
      vision)
        echo "$pre SA0169_STACK=$stack SA0169_MODEL=$MINERU $VENV_PY $TESTS/sa0169_vision_perf.py" ;;
      *) echo "" ;;
    esac
}

smoke_marker() {
    case "$1" in
      text)   echo "SA0166-PERF OK" ;;
      vision) echo "SA0169-VISION-PERF OK" ;;
    esac
}

run_one() { # run_one <axis> <kind> <stack> <idx>
    local axis="$1" kind="$2" stack="$3" idx="$4"
    local logf="$RUN/${axis}_${kind}_${stack}_$(printf '%02d' "$idx").log"
    local cmd t0 t1 rc dur
    cmd="$(probe_cmd "$axis" "$stack")"
    if [[ -z "$cmd" ]]; then say "!! unknown axis $axis"; return 1; fi
    say "-- run: $axis $kind $stack #$idx"
    gpu_env_line "pre-${axis}-${kind}-${stack}-$idx"
    t0=$(date +%s)
    ( eval "timeout $RUN_TIMEOUT env $cmd" ) > "$logf" 2>&1
    rc=$?
    t1=$(date +%s)
    dur=$((t1 - t0))
    gpu_env_line "post-${axis}-${kind}-${stack}-$idx"
    local temp_after
    temp_after="$(tail -1 "$ENVCSV" | cut -d, -f4)"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$axis" "$kind" "$stack" "$idx" "$rc" "$dur" "$temp_after" "$logf" >> "$MANIFEST"
    say "   rc=$rc dur=${dur}s temp_after=${temp_after}C log=$logf"
    if [[ $rc -ne 0 ]]; then
        say "   !! non-zero exit — tail:"
        tail -8 "$logf" | sed 's/^/     /'
    fi
    return $rc
}

say "== SA-0173 model-level A/B — FULL mode $MODE vs official =="
say "run dir: $RUN"
say "git branch: $(git -C "$REPO" branch --show-current 2>/dev/null || echo '?')"
git -C "$REPO" status --porcelain > "$RUN/git_status_before.txt" 2>&1 || true
say "N=$N cooldown=${COOLDOWN}s axes: $AXES"
wait_idle
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv | tee "$RUN/nvidia-smi-start.csv"
md5sum "$CUDART_COMPAT" "$CUBLAS163/libcublas.so.13" \
       "$CUBLAS163/libcublasLt.so.13" \
       "$CUBLAS163/kernels163/gemm163_pipe.cubin" 2>/dev/null | tee "$RUN/artifacts_pre.md5"

for axis in $AXES; do
    for stack in official full; do
        if ! run_one "$axis" smoke "$stack" 0; then
            say "!! SMOKE FAILED ($axis/$stack) — aborting"
            say "VERDICT: SA0173-MODEL ABORT (smoke $axis/$stack)"
            exit 1
        fi
        m="$(smoke_marker "$axis")"
        if ! grep -q "$m" "$RUN/${axis}_smoke_${stack}_00.log"; then
            say "!! SMOKE MARKER MISSING ($axis/$stack)"
            say "VERDICT: SA0173-MODEL ABORT (marker $axis/$stack)"
            exit 1
        fi
        say "   smoke OK ($axis/$stack)"
        cool
    done
done

for axis in $AXES; do
    say ""
    say "================ AXIS $axis — $N measured runs x 2 stacks ================"
    for (( i=1; i<=N; i++ )); do
        if (( i % 2 == 1 )); then order=(official full); else order=(full official); fi
        for stack in "${order[@]}"; do
            run_one "$axis" meas "$stack" "$i" || true
            cool
        done
    done
done

git -C "$REPO" status --porcelain > "$RUN/git_status_after.txt" 2>&1 || true
say ""
md5sum "$CUDART_COMPAT" "$CUBLAS163/libcublas.so.13" \
       "$CUBLAS163/libcublasLt.so.13" \
       "$CUBLAS163/kernels163/gemm163_pipe.cubin" 2>/dev/null | tee "$RUN/artifacts_post.md5"
say ""
say "analysis: python3 $TESTS/sa0172_analyze.py --rundir $RUN"
say "VERDICT: SA0173-MODEL RUN COMPLETE"
