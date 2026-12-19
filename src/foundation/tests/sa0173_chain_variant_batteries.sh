#!/usr/bin/env bash
# SA-0173 — chain the per-mode large-m batteries (GPU-serial): mode 3 then
# mode 4.  Each battery carries its own official control (ratio comparison
# across batteries is drift-safe: SA-0172 pitfall-5 family).
set -uo pipefail
TESTS=/mnt/d/workspace/github/OpenCuda/src/foundation/tests
SA0173_TAG=pipe3 SA0173_FULL_ENV="OCRT_C163_PIPE=3" \
    bash "$TESTS/sa0173_run_bigm.sh" > "$HOME/sa0173-work/bigm-pipe3-console.log" 2>&1
echo "pipe3 battery rc=$?"
SA0173_TAG=pipeL SA0173_FULL_ENV="OCRT_C163_PIPE=4" \
    bash "$TESTS/sa0173_run_bigm.sh" > "$HOME/sa0173-work/bigm-pipeL-console.log" 2>&1
echo "pipeL battery rc=$?"
echo "SA0173-CHAIN-DONE"
