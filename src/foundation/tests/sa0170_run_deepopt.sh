#!/usr/bin/env bash
# SA-0170 Stage 1 runner — device GEMM gap deep-dive (root-cause isolation).
#
#   official (TEST-ONLY, no preload)  vs  FULL compat (LD_PRELOAD trio)
#   on: E2 occupancy axis (n/m scan) · E3 K-depth axis · E4 compute-bound
#   square scan · E5 vision-tower shape classes.  Output = side-by-side
#   device-time table + ratio per shape (the attribution evidence for the
#   Stage-2 optimization decisions).
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0170_WORK:-$HOME/sa0170-work}"
LOGDIR="$WORK/deepopt/$(date +%Y%m%d-%H%M%S)"
PROBE="$TESTS/sa0170_probe_gemm_deepopt.py"
MODEL="${SA0170_MODEL:-/home/lucy/phase23/models/MinerU2.5-Pro-2605-1.2B}"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$LOGDIR"
rc=0
fail() { rc=1; echo "** $1 **"; }
say()  { echo "$@"; }

say "== nvidia-smi (GPU idle check) =="
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv \
    | tee "$LOGDIR/nvidia-smi.csv"
echo

say "== official (TEST-ONLY control) =="
( "$VENV_PY" "$PROBE" --suite all --model "$MODEL" > "$LOGDIR/deepopt_official.log" 2>&1 )
say "rc=$?"
grep -cE '^DP ' "$LOGDIR/deepopt_official.log" | sed 's/^/   DP lines: /' || true
grep -E 'SANITY|S170-DEEPDIVE-DONE' "$LOGDIR/deepopt_official.log" | sed 's/^/   /' || true
grep -q 'S170-DEEPDIVE-DONE' "$LOGDIR/deepopt_official.log" || fail "official incomplete"
echo

say "== FULL compat =="
( LD_PRELOAD="$PRELOAD" "$VENV_PY" "$PROBE" --suite all --model "$MODEL" \
    > "$LOGDIR/deepopt_compat.log" 2>&1 )
say "rc=$?"
grep -cE '^DP ' "$LOGDIR/deepopt_compat.log" | sed 's/^/   DP lines: /' || true
grep -E 'SANITY|S170-DEEPDIVE-DONE' "$LOGDIR/deepopt_compat.log" | sed 's/^/   /' || true
grep -q 'S170-DEEPDIVE-DONE' "$LOGDIR/deepopt_compat.log" || fail "compat incomplete"
echo

# ---- side-by-side table ------------------------------------------------------
# DP line: $1=DP $2=suite $3=tag $4=dtype $5=m= $6=n= $7=k= $8=dev_us= $9=tflops=
#          $10=blocks=
say "== device-time table (official | compat | ratio) =="
tab() { # $1=log -> "key us" (sorted by key)
    grep -E '^DP (e2|e3|e4|e5)' "$1" | awk '{
        us=$8; sub(/dev_us=/,"",us);
        print $2"|"$3"|"$4"|"$5"|"$6"|"$7, us}' | sort
}
tab "$LOGDIR/deepopt_official.log" > "$LOGDIR/tab_official.txt"
tab "$LOGDIR/deepopt_compat.log"   > "$LOGDIR/tab_compat.txt"
join "$LOGDIR/tab_official.txt" "$LOGDIR/tab_compat.txt" \
    | awk '{k=$1; gsub(/\|/," ",k); ratio=$3/$2;
            printf "%-42s off=%9.1fus  compat=%9.1fus  ratio=%6.2fx\n", k, $2, $3, ratio}' \
    | tee "$LOGDIR/table.txt"
echo

say "== TFLOPS achieved (official | compat | our-blocks) =="
tfl() { grep -E '^DP (e2|e3|e4|e5)' "$1" | awk '{tf=$9; sub(/tflops=/,"",tf);
        bl=$10; sub(/blocks=/,"",bl);
        print $2"|"$3"|"$4"|"$5"|"$6"|"$7, tf, bl}' | sort; }
# join fields: $1=key $2=off_tf $3=off_blocks $4=compat_tf $5=compat_blocks
# (blocks = our tile geometry, same for both stacks)
join <(tfl "$LOGDIR/deepopt_official.log") \
     <(tfl "$LOGDIR/deepopt_compat.log") \
    | awk '{k=$1; gsub(/\|/," ",k);
            printf "%-42s off=%8.2f  compat=%8.2f TFLOPS  blocks(ours)=%s\n", k, $2, $4, $3}' \
    | tee "$LOGDIR/tflops.txt"
echo

say "== SUMMARY =="
say "logs: $LOGDIR"
say "table: $LOGDIR/table.txt"
if [[ $rc -eq 0 ]]; then
    say "VERDICT: SA0170-STAGE1 DATA CAPTURED (attribution evidence)"
else
    say "VERDICT: SA0170-STAGE1 FAIL (see ** lines)"
fi
exit $rc
