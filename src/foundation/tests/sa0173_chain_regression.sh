#!/usr/bin/env bash
# SA-0173 — full regression chain (kernel source changed -> taskbook-mandated
# full-chain verification, SA-0165/0167/0170 precedent).  Serial; each
# runner has its own idle check.  All on the DEFAULT stack (mode unset = 1):
# the regression gate = default path unchanged.
set -uo pipefail
REPO=/mnt/d/workspace/github/OpenCuda
TESTS="$REPO/src/foundation/tests"
LOGROOT="$HOME/sa0173-work/regression-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOGROOT"
rc_all=0

echo "== [1/5] SA-0163 build --run (A/B/C 33-check battery + A1 + S161 repro) =="
bash "$REPO/src/foundation/compat/cublas/build_compat163_cublas.sh" --run \
    > "$LOGROOT/01_sa0163_build_run.log" 2>&1
rc=$?; echo "rc=$rc (log: $LOGROOT/01_sa0163_build_run.log)"; (( rc != 0 )) && rc_all=1
tail -4 "$LOGROOT/01_sa0163_build_run.log"
echo

echo "== [2/5] SA-0166 five-way scaleup =="
bash "$TESTS/sa0166_run_scaleup.sh" > "$LOGROOT/02_sa0166_scaleup.log" 2>&1
rc=$?; echo "rc=$rc (log: $LOGROOT/02_sa0166_scaleup.log)"; (( rc != 0 )) && rc_all=1
tail -4 "$LOGROOT/02_sa0166_scaleup.log"
echo

echo "== [3/5] SA-0165 three-way real =="
bash "$TESTS/sa0165_run_real.sh" > "$LOGROOT/03_sa0165_real.log" 2>&1
rc=$?; echo "rc=$rc (log: $LOGROOT/03_sa0165_real.log)"; (( rc != 0 )) && rc_all=1
tail -4 "$LOGROOT/03_sa0165_real.log"
echo

echo "== [4/5] SA-0169 vision battery =="
bash "$TESTS/sa0169_run_visionperf.sh" > "$LOGROOT/04_sa0169_visionperf.log" 2>&1
rc=$?; echo "rc=$rc (log: $LOGROOT/04_sa0169_visionperf.log)"; (( rc != 0 )) && rc_all=1
tail -4 "$LOGROOT/04_sa0169_visionperf.log"
echo

echo "== [5/5] SA-0167 prefill re-run (shape table data) =="
bash "$TESTS/sa0167_run_prefill.sh" > "$LOGROOT/05_sa0167_prefill.log" 2>&1
rc=$?; echo "rc=$rc (log: $LOGROOT/05_sa0167_prefill.log)"; (( rc != 0 )) && rc_all=1
tail -4 "$LOGROOT/05_sa0167_prefill.log"
echo

echo "SA0173-REGRESSION-CHAIN-DONE rc_all=$rc_all logroot=$LOGROOT"
exit $rc_all
