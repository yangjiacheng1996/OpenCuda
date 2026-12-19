#!/usr/bin/env bash
# SA-0172 — performance-variance characterization runner (interleaved A/B +
# cooled + N-run statistics).  ZERO product-code changes: the measurement
# instruments are the proven probes reused VERBATIM (sa0166 text throughput /
# sa0169 vision perf / sa0167 GEMM shapes); this runner only interleaves,
# cools, idle-checks, and records environment.  Analysis = sa0172_analyze.py.
#
# Design (taskbook SA-0172 §一):
#   - interleaved: per axis block the two stacks alternate run-by-run; the
#     pair order flips every round (A/B, B/A, ...) so both stacks see the
#     same time-series thermal/clock environment (drift cancels);
#   - cooled: between EVERY run — wait for GPU idle (no compute apps) +
#     COOLDOWN_S sleep; a per-run nvidia-smi env line (temp / sm-clock /
#     mem-clock / power / util / mem-used) is recorded before and after each
#     run -> thermal-correlation analysis possible (SA-0170 pitfall 7 family);
#   - N>=15 measured runs per axis x stack, plus 1 discarded smoke run per
#     block x stack (official first; markers must appear or the battery
#     aborts).  Probes warm up internally before every timed section; the
#     smoke run absorbs block-level cold start (driver ctx / cubin / page
#     cache) so measured runs are warm-start.
#   - serial: exactly one GPU process at a time; HF_HUB_OFFLINE=1 (no
#     downloads); venv + models read-only; official stack = NO preload
#     (TEST-ONLY control), FULL = LD_PRELOAD dual compat (沿前单).
#
# Axes (probes reused verbatim -> comparability with SA-0166/0167/0169/0170
# recorded values):
#   text   : sa0166_probe_throughput.py   Qwen2.5-1.5B prefill(121tok prompt;
#                                          the probe's [:128] slice is a
#                                          no-op — the fixed text tokenizes
#                                          to 121) / decode(64tok) /
#                                          generate(64tok)
#   vision : sa0169_vision_perf.py        MinerU qwen2_vl tower / prefill /
#                                          prefill4 / multipage pages/s /
#                                          decode + REAL-TOKENS gates
#   gemm   : sa0167_probe_prefill_gemm.py --suite shapes
#                                          7 families x {linear,mm} x bf16+fp32
#                                          m=121 (model-path storage T/N)
#
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/tests/sa0172_run_variance.sh
# Env overrides:
#   SA0172_N         measured runs per axis x stack   (default 15)
#   SA0172_COOLDOWN  cooldown seconds between runs    (default 12)
#   SA0172_AXES      space-separated axis list        (default "text vision gemm")
#   SA0172_WORK      work root                        (default $HOME/sa0172-work)
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0172_WORK:-$HOME/sa0172-work}"
RUN="$WORK/variance/$(date +%Y%m%d-%H%M%S)"
N="${SA0172_N:-15}"
COOLDOWN="${SA0172_COOLDOWN:-12}"
AXES="${SA0172_AXES:-text vision gemm}"
QWEN25="${SA0165_MODEL:-/home/lucy/sa0093/models/Qwen2.5-1.5B-Instruct}"
MINERU="${SA0169_MODEL:-/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B}"
RUN_TIMEOUT="${SA0172_RUN_TIMEOUT:-900}"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

mkdir -p "$RUN"
MANIFEST="$RUN/manifest.tsv"     # axis kind stack idx rc dur_s temp_after_c log
ENVCSV="$RUN/env.csv"            # tag epoch iso temp_c sm_mhz mem_mhz power_w util_pct mem_used_mib
: > "$MANIFEST"
: > "$ENVCSV"

say() { echo "$@" | tee -a "$RUN/runner_console.log"; }

gpu_env_line() { # gpu_env_line <tag>
    local tag="$1" row
    row="$(nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used \
        --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | tr ',' ',')"
    local now iso
    now="$(date +%s)"
    iso="$(date -Is 2>/dev/null || date)"
    echo "$tag,$now,$iso,$row" >> "$ENVCSV"
}

wait_idle() { # wait for no compute apps (max 90s; proceed+warn on timeout)
    local waited=0 apps
    while (( waited < 90 )); do
        apps="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')"
        [[ -z "$apps" ]] && return 0
        sleep 2
        waited=$((waited + 2))
    done
    say "   WARN: GPU not idle after 90s (apps still present) — proceeding"
    return 0
}

cool() { # cooled: idle-check + cooldown sleep + env line
    wait_idle
    gpu_env_line "pre-cool"
    sleep "$COOLDOWN"
    gpu_env_line "post-cool"
}

probe_cmd() { # probe_cmd <axis> <stack> -> echo the command (array-safe via eval)
    local axis="$1" stack="$2"
    local pre=""
    [[ "$stack" == "full" ]] && pre="LD_PRELOAD='$PRELOAD'"
    case "$axis" in
      text)
        echo "$pre SA0166_STACK=$stack SA0165_MODEL=$QWEN25 $VENV_PY $TESTS/sa0166_probe_throughput.py" ;;
      vision)
        echo "$pre SA0169_STACK=$stack SA0169_MODEL=$MINERU $VENV_PY $TESTS/sa0169_vision_perf.py" ;;
      gemm)
        echo "$pre $VENV_PY $TESTS/sa0167_probe_prefill_gemm.py --suite shapes" ;;
      *) echo "" ;;
    esac
}

smoke_marker() { # axis -> required marker in a successful smoke log
    case "$1" in
      text)   echo "SA0166-PERF OK" ;;
      vision) echo "SA0169-VISION-PERF OK" ;;
      gemm)   echo "S167-PREFILL-DONE" ;;
    esac
}

run_one() { # run_one <axis> <kind:smoke|meas> <stack> <idx>
    local axis="$1" kind="$2" stack="$3" idx="$4"
    local logf="$RUN/${axis}_${kind}_${stack}_$(printf '%02d' "$idx").log"
    local cmd t0 t1 rc dur
    cmd="$(probe_cmd "$axis" "$stack")"
    if [[ -z "$cmd" ]]; then say "!! unknown axis $axis — skip"; return 1; fi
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

# ------------------------------------------------------------------ setup --
say "== SA-0172 variance runner — interleaved A/B + cooled + N-run =="
say "run dir: $RUN"
say "git branch: $(git -C "$REPO" branch --show-current 2>/dev/null || echo '?')"
git -C "$REPO" status --porcelain > "$RUN/git_status_before.txt" 2>&1 || true
say "N=$N  cooldown=${COOLDOWN}s  axes: $AXES"
say ""
say "== nvidia-smi (start; idle check) =="
wait_idle
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,clocks.sm --format=csv \
    | tee "$RUN/nvidia-smi-start.csv"
echo
say "== artifacts (md5, pre-run — expect SA-0170/0171 recorded values) =="
md5sum "$CUDART_COMPAT" "$CUBLAS163/libcublas.so.13" \
       "$CUBLAS163/libcublasLt.so.13" \
       "$CUBLAS163/kernels163/gemm163_pipe.cubin" 2>/dev/null \
    | tee "$RUN/artifacts_pre.md5"
echo

# ------------------------------------------------------- smoke (discarded) --
for axis in $AXES; do
    for stack in official full; do
        if ! run_one "$axis" smoke "$stack" 0; then
            say "!! SMOKE FAILED ($axis/$stack) — aborting battery (instrument broken)"
            say "logs: $RUN"
            say "VERDICT: SA0172-VARIANCE RUN ABORT (smoke $axis/$stack failed)"
            exit 1
        fi
        m="$(smoke_marker "$axis")"
        if ! grep -q "$m" "$RUN/${axis}_smoke_${stack}_00.log"; then
            say "!! SMOKE MARKER MISSING ($axis/$stack: '$m')"
            say "logs: $RUN"
            say "VERDICT: SA0172-VARIANCE RUN ABORT (smoke marker $axis/$stack)"
            exit 1
        fi
        say "   smoke OK ($axis/$stack marker found)"
        cool
    done
done

# ------------------------------------------------- measured runs, interleaved --
for axis in $AXES; do
    say ""
    say "================ AXIS $axis — $N measured runs x 2 stacks (interleaved) ================"
    for (( i=1; i<=N; i++ )); do
        # pair order flips every round -> symmetric thermal exposure
        if (( i % 2 == 1 )); then order=(official full); else order=(full official); fi
        for stack in "${order[@]}"; do
            run_one "$axis" meas "$stack" "$i" || true   # a failed run is DATA (recorded, not fixed)
            cool
        done
    done
done

# ------------------------------------------------------------------- close --
git -C "$REPO" status --porcelain > "$RUN/git_status_after.txt" 2>&1 || true
say ""
say "== artifacts (md5, post-run — must equal pre-run) =="
md5sum "$CUDART_COMPAT" "$CUBLAS163/libcublas.so.13" \
       "$CUBLAS163/libcublasLt.so.13" \
       "$CUBLAS163/kernels163/gemm163_pipe.cubin" 2>/dev/null \
    | tee "$RUN/artifacts_post.md5"
echo
say "== run summary =="
awk -F'\t' '{c[$1"_"$3]++} END {for (k in c) print "   " k ": " c[k] " logs"}' "$MANIFEST" | sort
say ""
say "next: python3 $TESTS/sa0172_analyze.py --rundir $RUN"
say "logs: $RUN"
say "VERDICT: SA0172-VARIANCE RUN COMPLETE (analysis = sa0172_analyze.py)"