#!/usr/bin/env bash
# SA-0167 Stage 1 runner — OQ-39 batched strided-batched single launch.
#
# Verification matrix (serial; GPU idle-checked; each run a fresh process):
#   1. digest suite × 3 stacks:
#        official (TEST-ONLY control) / FULL compat batched ON (default) /
#        FULL compat OCRT_C163_BATCHED=0 (SA-0163 per-item loop)
#      -> A/B BIT-IDENTITY gate: batched vs loop digests per shape (the
#         single strided-batched launch must be bit-identical to the loop —
#         one thread per output element, inherited arithmetic).
#      -> official-vs-compat digest identity = bonus metric; rel-vs-reference
#         tolerance = the gate (inside the probe, SA-0163 TOL).
#   2. ctypes direct cublasGemmStridedBatchedEx: official vs compat
#      (normal strides + stride-0 broadcast + batch=1).
#   3. SA-0166 bmm timing suite (sa0166_probe_newops.py --suite bmm, SAME
#      probe as the SA-0166 baseline → comparable): official / compat
#      batched ON / compat loop → host launch overhead 25x -> ~1x claim +
#      device time + kernel-name audit (c163_gemm_*_batched ×1 expected).
set -uo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"
CUBLAS163="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
PRELOAD="$CUDART_COMPAT $CUBLAS163/libcublas.so.13 $CUBLAS163/libcublasLt.so.13"
TESTS="$REPO/src/foundation/tests"
WORK="${SA0167_WORK:-$HOME/sa0167-work}"
LOGDIR="$WORK/batched/$(date +%Y%m%d-%H%M%S)"
PROBE="$TESTS/sa0167_probe_batched_digest.py"
NEWOPS="$TESTS/sa0166_probe_newops.py"
SP="$(ls -d "$HOME"/opencuda-venv-manual/lib/python3*/site-packages | head -1)"
WHEEL="$SP/nvidia/cu13/lib"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$LOGDIR"
rc=0
fail() { rc=1; echo "** $1 **"; }
say()  { echo "$@"; }

say "== nvidia-smi (GPU idle check) =="
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv \
    | tee "$LOGDIR/nvidia-smi.csv"
echo

say "== artifacts (md5) =="
md5sum "$CUDART_COMPAT" "$CUBLAS163/libcublas.so.13" \
       "$CUBLAS163/libcublasLt.so.13" | tee "$LOGDIR/artifacts.md5"
echo

# ---- 1. digest suite × 3 stacks --------------------------------------------
say "== digest suite: official (TEST-ONLY control) =="
( "$VENV_PY" "$PROBE" --suite digest > "$LOGDIR/digest_official.log" 2>&1 )
say "rc=$?"
grep -cE '\] OK' "$LOGDIR/digest_official.log" | sed 's/^/   OK lines: /' || true
grep -E '\] EXC|DIGEST-SUITE' "$LOGDIR/digest_official.log" | sed 's/^/   /' || true

say "== digest suite: FULL compat batched ON (default) =="
( LD_PRELOAD="$PRELOAD" "$VENV_PY" "$PROBE" --suite digest \
    > "$LOGDIR/digest_compat_batched.log" 2>&1 )
say "rc=$?"
grep -cE '\] OK' "$LOGDIR/digest_compat_batched.log" | sed 's/^/   OK lines: /' || true
grep -E '\] EXC|DIGEST-SUITE' "$LOGDIR/digest_compat_batched.log" | sed 's/^/   /' || true

say "== digest suite: FULL compat OCRT_C163_BATCHED=0 (SA-0163 loop) =="
( LD_PRELOAD="$PRELOAD" OCRT_C163_BATCHED=0 "$VENV_PY" "$PROBE" --suite digest \
    > "$LOGDIR/digest_compat_loop.log" 2>&1 )
say "rc=$?"
grep -cE '\] OK' "$LOGDIR/digest_compat_loop.log" | sed 's/^/   OK lines: /' || true
grep -E '\] EXC|DIGEST-SUITE' "$LOGDIR/digest_compat_loop.log" | sed 's/^/   /' || true
echo

# ---- A/B bit-identity: batched ON vs loop -----------------------------------
say "== A/B BIT-IDENTITY gate: batched ON vs loop (compat vs compat) =="
ab() { # $1=file -> "name digest" pairs (sorted by name; join key = name)
    grep -oE '^\[[^]]+\] OK [^ ]+ .*DIGEST [0-9a-f]+' "$1" \
        | sed -E 's/^\[[^]]+\] OK ([^ ]+) .*DIGEST ([0-9a-f]+)$/\1 \2/' \
        | sort
}
ab "$LOGDIR/digest_compat_batched.log" > "$LOGDIR/ab_batched.txt"
ab "$LOGDIR/digest_compat_loop.log"    > "$LOGDIR/ab_loop.txt"
n_total="$(wc -l < "$LOGDIR/ab_batched.txt")"
n_same="$(join "$LOGDIR/ab_batched.txt" "$LOGDIR/ab_loop.txt" \
    | awk '$2==$3' | wc -l)"
say "   shapes compared: $n_total ; bit-identical: $n_same"
if [[ "$n_same" == "$n_total" && "$n_total" -gt 0 ]]; then
    say "   A/B GATE: PASS (single strided-batched launch BIT-IDENTICAL to the loop)"
else
    say "   A/B GATE: FAIL"
    diff "$LOGDIR/ab_batched.txt" "$LOGDIR/ab_loop.txt" | head -20 || true
    fail "A/B digest mismatch (batched vs loop)"
fi
echo

say "== bonus: official vs compat-batched digest identity =="
ab "$LOGDIR/digest_official.log" > "$LOGDIR/ab_official.txt"
n_off_same="$(join "$LOGDIR/ab_official.txt" "$LOGDIR/ab_batched.txt" \
    | awk '$2==$3' | wc -l)"
say "   official-vs-compat identical digests: $n_off_same/$n_total (bonus; accumulation-order class)"
paste <(grep -oE 'rel=[0-9.e+-]+' "$LOGDIR/digest_official.log") \
      <(grep -oE 'rel=[0-9.e+-]+' "$LOGDIR/digest_compat_batched.log") \
    > "$LOGDIR/rel_official_vs_compat.txt" 2>/dev/null || true
say "   rel (official | compat) per shape:"
paste <(grep -oE '\[[^]]+\]' "$LOGDIR/digest_official.log" | tr -d '[]') \
      "$LOGDIR/rel_official_vs_compat.txt" | sed 's/^/     /' || true
echo

# ---- 2. ctypes direct entry --------------------------------------------------
say "== ctypes direct cublasGemmStridedBatchedEx: official (wheel) =="
( "$VENV_PY" "$PROBE" --suite ctypes --cublas "$WHEEL/libcublas.so.13" \
    > "$LOGDIR/ctypes_official.log" 2>&1 )
say "rc=$?"
grep -E 'ctypes-|DONE|EXC' "$LOGDIR/ctypes_official.log" | sed 's/^/   /' || true
grep -q 'S167-CTYPES-DONE' "$LOGDIR/ctypes_official.log" || fail "ctypes official incomplete"

say "== ctypes direct cublasGemmStridedBatchedEx: FULL compat =="
( LD_PRELOAD="$PRELOAD" "$VENV_PY" "$PROBE" --suite ctypes \
    --cublas "$CUBLAS163/libcublas.so.13" \
    > "$LOGDIR/ctypes_compat.log" 2>&1 )
say "rc=$?"
grep -E 'ctypes-|DONE|EXC' "$LOGDIR/ctypes_compat.log" | sed 's/^/   /' || true
grep -q 'S167-CTYPES-DONE pass=6 fail=0' "$LOGDIR/ctypes_compat.log" \
    || fail "ctypes compat: expected pass=6 fail=0"
echo

# ---- 3. SA-0166 bmm timing suite (same probe as the baseline) ---------------
run_bmm() { # run_bmm <name> <preload> <extra-env...>
    local name="$1" preload="$2"; shift 2
    say "-- bmm timing: $name"
    if [[ -n "$preload" ]]; then
        ( env "$@" LD_PRELOAD="$preload" "$VENV_PY" "$NEWOPS" --suite bmm \
            > "$LOGDIR/${name}.log" 2>&1 )
    else
        ( env "$@" "$VENV_PY" "$NEWOPS" --suite bmm \
            > "$LOGDIR/${name}.log" 2>&1 )
    fi
    say "   rc=$?"
    grep -E '^BMM |BMM-SUITE' "$LOGDIR/${name}.log" | sed 's/^/   /' || true
    grep -A6 'bmm-fp32-count' "$LOGDIR/${name}.log" \
        | grep -E 'gemm_|ampere_|c163_' | sed 's/^/   kernel: /' || true
}
run_bmm bmm_official ""
run_bmm bmm_compat_batched "$PRELOAD"
run_bmm bmm_compat_loop "$PRELOAD" OCRT_C163_BATCHED=0
echo

# ---- host-overhead gate (the OQ-39 claim) ------------------------------------
say "== OQ-39 host-overhead gate (bmm64-512 fp32; SA-0166 baseline: ours-loop 311.1us vs official 12.2us = 25.5x) =="
get_us() { grep -E "^BMM bmm64-512 float32: " "$1" | grep -oE 'host_launch_med=[0-9.]+' | cut -d= -f2; }
h_off="$(get_us "$LOGDIR/bmm_official.log")"
h_batched="$(get_us "$LOGDIR/bmm_compat_batched.log")"
h_loop="$(get_us "$LOGDIR/bmm_compat_loop.log")"
say "   official=$h_off us ; compat-batched=$h_batched us ; compat-loop=$h_loop us"
if [[ -n "$h_off" && -n "$h_batched" && -n "$h_loop" ]]; then
    ok="$(awk -v a="$h_batched" -v b="$h_off" 'BEGIN{print (a <= 2.0*b) ? 1 : 0}')"
    if [[ "$ok" == "1" ]]; then
        say "   HOST GATE: PASS (compat-batched <= 2x official)"
    else
        say "   HOST GATE: FAIL (compat-batched > 2x official)"
        fail "host overhead gate"
    fi
else
    fail "host timing lines missing"
fi
echo

say "== kernel-name audit (bmm-fp32-count; compat-batched) =="
grep -A8 'prof\[bmm-fp32-count\]' "$LOGDIR/bmm_compat_batched.log" | sed 's/^/   /' || true
echo

say "== SUMMARY =="
say "logs: $LOGDIR"
if [[ $rc -eq 0 ]]; then
    say "VERDICT: SA0167-BATCHED PASS (A/B bit-identity + ctypes + host gate)"
else
    say "VERDICT: SA0167-BATCHED FAIL (see ** lines)"
fi
exit $rc
