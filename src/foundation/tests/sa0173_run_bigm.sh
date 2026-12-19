#!/usr/bin/env bash
# SA-0173 — large-m GEMM microbench runner (Stage 1 + Stage 2 A/B).
# Methodology = sa0172_run_variance.sh VERBATIM family: interleaved A/B
# (pair order flips every round) + cooled (idle check + cooldown) + N-run +
# per-run env lines + smoke gate + artifact md5 pre/post.  The instrument is
# sa0173_probe_bigm_gemm.py (sa0167 dev_time methodology reused).
#
# Stage 2 A/B usage: the FULL stack env can be extended (kernel-variant
# switch OCRT_C163_PIPE) and the run dir tagged, so variant batteries are
# directly comparable to the baseline battery:
#   SA0173_FULL_ENV="OCRT_C163_PIPE=3" SA0173_TAG=pipe3 bash sa0173_run_bigm.sh
#
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/tests/sa0173_run_bigm.sh
# Env overrides:
#   SA0173_N         measured runs per stack      (default 15)
#   SA0173_COOLDOWN  cooldown seconds between runs (default 12)
#   SA0173_WORK      work root                     (default $HOME/sa0173-work)
#   SA0173_TAG       run-dir tag                   (default "base")
#   SA0173_FULL_ENV  extra env for the FULL stack (default "")
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0173_WORK:-$HOME/sa0173-work}"
TAG="${SA0173_TAG:-base}"
FULL_ENV="${SA0173_FULL_ENV:-}"
RUN="$WORK/bigm-$TAG/$(date +%Y%m%d-%H%M%S)"
N="${SA0173_N:-15}"
COOLDOWN="${SA0173_COOLDOWN:-12}"
RUN_TIMEOUT="${SA0173_RUN_TIMEOUT:-900}"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

mkdir -p "$RUN"
MANIFEST="$RUN/manifest.tsv"   # kind stack idx rc dur_s temp_after log
ENVCSV="$RUN/env.csv"          # tag epoch iso temp_c sm_mhz mem_mhz power_w util_pct mem_used_mib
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

probe_cmd() { # probe_cmd <stack> -> echo the command (array-safe via eval)
    local stack="$1"
    local pre=""
    if [[ "$stack" == "full" ]]; then
        pre="LD_PRELOAD='$PRELOAD' $FULL_ENV"
    fi
    echo "$pre $VENV_PY $TESTS/sa0173_probe_bigm_gemm.py"
}

run_one() { # run_one <kind:smoke|meas> <stack> <idx>
    local kind="$1" stack="$2" idx="$3"
    local logf="$RUN/${kind}_${stack}_$(printf '%02d' "$idx").log"
    local cmd t0 t1 rc dur
    cmd="$(probe_cmd "$stack")"
    say "-- run: $kind $stack #$idx"
    gpu_env_line "pre-${kind}-${stack}-$idx"
    t0=$(date +%s)
    ( eval "timeout $RUN_TIMEOUT env $cmd" ) > "$logf" 2>&1
    rc=$?
    t1=$(date +%s)
    dur=$((t1 - t0))
    gpu_env_line "post-${kind}-${stack}-$idx"
    local temp_after
    temp_after="$(tail -1 "$ENVCSV" | cut -d, -f4)"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$kind" "$stack" "$idx" "$rc" "$dur" "$temp_after" "$logf" >> "$MANIFEST"
    say "   rc=$rc dur=${dur}s temp_after=${temp_after}C log=$logf"
    if [[ $rc -ne 0 ]]; then
        say "   !! non-zero exit — tail:"
        tail -8 "$logf" | sed 's/^/     /'
    fi
    return $rc
}

# ------------------------------------------------------------------ setup --
say "== SA-0173 large-m GEMM runner — interleaved A/B + cooled + N-run =="
say "run dir: $RUN"
say "tag: $TAG   FULL_ENV: '${FULL_ENV}'"
say "git branch: $(git -C "$REPO" branch --show-current 2>/dev/null || echo '?')"
git -C "$REPO" status --porcelain > "$RUN/git_status_before.txt" 2>&1 || true
say "N=$N  cooldown=${COOLDOWN}s"
say ""
say "== nvidia-smi (start; idle check) =="
wait_idle
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,clocks.sm --format=csv \
    | tee "$RUN/nvidia-smi-start.csv"
echo
say "== artifacts (md5, pre-run) =="
md5sum "$CUDART_COMPAT" "$CUBLAS163/libcublas.so.13" \
       "$CUBLAS163/libcublasLt.so.13" \
       "$CUBLAS163/kernels163/gemm163_pipe.cubin" 2>/dev/null \
    | tee "$RUN/artifacts_pre.md5"
echo

# ------------------------------------------------------- smoke (discarded) --
for stack in official full; do
    if ! run_one smoke "$stack" 0; then
        say "!! SMOKE FAILED ($stack) — aborting battery (instrument broken)"
        say "VERDICT: SA0173-BIGM RUN ABORT (smoke $stack failed)"
        exit 1
    fi
    if ! grep -q "S173-BIGM-DONE" "$RUN/smoke_${stack}_00.log"; then
        say "!! SMOKE MARKER MISSING ($stack)"
        say "VERDICT: SA0173-BIGM RUN ABORT (smoke marker $stack)"
        exit 1
    fi
    say "   smoke OK ($stack marker found)"
    cool
done

# ------------------------------------------------- measured runs, interleaved --
say ""
say "================ LARGE-M BATTERY — $N measured runs x 2 stacks (interleaved) ================"
for (( i=1; i<=N; i++ )); do
    # pair order flips every round -> symmetric thermal exposure
    if (( i % 2 == 1 )); then order=(official full); else order=(full official); fi
    for stack in "${order[@]}"; do
        run_one meas "$stack" "$i" || true   # a failed run is DATA (recorded, not fixed)
        cool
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
awk -F'\t' '{c[$1"_"$2]++} END {for (k in c) print "   " k ": " c[k] " logs"}' "$MANIFEST" | sort
say ""
say "next: python3 $TESTS/sa0173_analyze.py --rundir $RUN"
say "logs: $RUN"
say "VERDICT: SA0173-BIGM RUN COMPLETE (analysis = sa0173_analyze.py)"
