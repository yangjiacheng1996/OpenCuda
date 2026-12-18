#!/usr/bin/env bash
# SA-0160 (T-foundation-compat-launch): build (+ optionally run) the compat
# libcudart v4 — the 106-symbol surface (UNCHANGED map) with the SA-0160
# kernel-launch policy: LOUD WALL (OQ-28) + real-launch engine (stage 3).
#
# build_compat159.sh is UNCHANGED (its own artifact battery); this script is
# the successor for the SA-0160 build. Same out-of-tree design: artifacts go
# to $OCRT_COMPAT_BUILD (WSL ext4, default $HOME/ocrt-compat-build).
# NOTE: both scripts write $BUILD/libocrt_compat.so — last build wins.
#
# Verification battery (taskbook SA-0160 §一/§五):
#   1. red-line self-checks (same battery as SA-0157/0158/0159);
#   2. SA-0157/0158 regression trio (mem/ext/mt) — unchanged sources;
#   3. x159 probe in OCRT_COMPAT_LAUNCH_MODE=legacy801 — the SA-0159 gate
#      contract must still hold EXACTLY (144 PASS); plus one default-mode
#      run recording the NEW wall contract (expected: abort at X7);
#   4. PyTorch memory-path E2E A2(compat) vs B(official) — stage 1-9 must
#      stay byte-identical (the memory path launches no kernel → wall not
#      hit);
#   5. WALL DATA VERIFICATION (data-verifying, pitfall 7): torch.full(7.0)
#      + arange-sum — compat must LOUD-ABORT or produce correct data;
#      silent x0=0.0 is a FAIL (OQ-28 regression);
#   6. stage-3 own-kernel launch differential (nvcc probe kernels through
#      the full registration→stub→launch chain: compat == official,
#      byte-identical);
#   7. robustness (sa0160_robust.py — persisted per PM rework): 50-round
#      cache-hit stress + mixed kernels + non-default stream, compat AND
#      official control both VERDICT: ROBUST-OK with byte-identical logs.
#
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/compat/build_compat160.sh          # build + red-line
#   bash src/foundation/compat/build_compat160.sh --run    # build + GPU runs
set -euo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
BUILD="${OCRT_COMPAT_BUILD:-$HOME/ocrt-compat-build}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
CC="${CC:-gcc}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
SRC="$REPO/src/foundation"
OCRT_SRC="$SRC/ocrt/ocrt_driver.c $SRC/ocrt/ocrt.c"
# SA-0157/0158/0159 compat sources (UNCHANGED) + SA-0160 additions
COMPAT_SRC="$SRC/compat/compat_core.c $SRC/compat/compat_mem.c \
$SRC/compat/compat_stream.c $SRC/compat/compat_dev.c $SRC/compat/compat_pinned.c \
$SRC/compat/compat_x159.c $SRC/compat/compat_reg.c $SRC/compat/compat_gate.c \
$SRC/compat/compat_launch.c"
MAP="$SRC/compat/libcudart159.map"   # surface UNCHANGED (106 symbols)

mkdir -p "$BUILD"
echo "== build (out-of-tree → $BUILD) =="

# 1) compat libcudart v4: 106-symbol surface + SA-0160 launch policy.
#    CLEAN-ROOM BY CONSTRUCTION: compiled WITHOUT any CUDA include path.
"$CC" -std=gnu11 -Wall -Wextra -O2 -fPIC -fvisibility=hidden \
    -I"$SRC/ocrt" -I"$SRC/compat" \
    -shared -o "$BUILD/libocrt_compat.so" \
    $OCRT_SRC $COMPAT_SRC \
    -Wl,-soname,libcudart.so.13 -Wl,--version-script="$MAP" -ldl -pthread

# 2) TEST-ONLY probes (rebuilt from UNCHANGED SA-0157/0158/0159 sources)
for probe in ocrt_compat_mem_probe ocrt_compat_ext_probe ocrt_compat_mt_probe ocrt_compat_x159_probe; do
    "$CC" -std=c11 -Wall -Wextra -O2 -I"$CUDA_HOME/include" \
        "$SRC/tests/$probe.c" \
        -o "$BUILD/$probe" -ldl -pthread \
        -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"
done

echo "built OK: $BUILD/libocrt_compat.so (+ 4 probes)"

# ----------------------------------------------------------------------
# Red-line self-checks (taskbook §二; same battery as SA-0157/0158/0159)
# ----------------------------------------------------------------------
echo "== red-line checks =="

for f in "$SRC"/compat/*.c "$SRC"/compat/*.h; do
    if grep -nE '#\s*include\s*[<"](cuda|driver_types|cuda_runtime)' "$f"; then
        echo "RED-LINE VIOLATION: $f includes an official header" >&2
        exit 2
    fi
    if "$CC" -E -I"$SRC/ocrt" -I"$SRC/compat" "$f" \
        | grep -nE 'OPENCUDA_FORWARD|src/forward|\b(dlopen|dlsym|dlclose)\s*\('; then
        echo "RED-LINE VIOLATION: $f references forward layer or touches the dynamic loader" >&2
        exit 2
    fi
done

if ldd "$BUILD/libocrt_compat.so" | grep -iE 'libcuda|cudart'; then
    echo "RED-LINE VIOLATION: libocrt_compat.so links a CUDA library" >&2
    exit 2
fi
if readelf -d "$BUILD/libocrt_compat.so" | grep -iE 'NEEDED.*(libcuda|cudart)'; then
    echo "RED-LINE VIOLATION: DT_NEEDED on a CUDA library" >&2
    exit 2
fi

EXPECTED="$(awk '/^libcudart.so.13 \{/{ing=1;next} ing&&/global:/{ing=2;next} \
    ing&&/local:/{ing=0} ing==2&&/\/\*|\*\//{next} \
    ing==2{gsub(/;/,"");gsub(/[ \t]/,"");if(length($0))print}' "$MAP" | sort)"
EXPORTED="$(nm -D --defined-only "$BUILD/libocrt_compat.so" | awk '$2=="T"{print $3}' | sed 's/@.*//' | sort)"
if [[ "$EXPORTED" != "$EXPECTED" ]]; then
    echo "RED-LINE VIOLATION: exported surface differs from libcudart159.map:" >&2
    diff <(echo "$EXPECTED") <(echo "$EXPORTED") >&2 || true
    exit 2
fi
if ! readelf -d "$BUILD/libocrt_compat.so" | grep -q 'SONAME.*libcudart.so.13'; then
    echo "RED-LINE VIOLATION: DT_SONAME=libcudart.so.13 missing" >&2
    exit 2
fi
if ! readelf -V "$BUILD/libocrt_compat.so" | grep -q 'Name: libcudart.so.13'; then
    echo "RED-LINE VIOLATION: libcudart.so.13 version node missing" >&2
    exit 2
fi
NEXPORTED="$(echo "$EXPORTED" | wc -l)"

if "$CC" -E -I"$SRC/ocrt" "$SRC/ocrt/ocrt.c" "$SRC/ocrt/ocrt_driver.c" \
    | grep -nE 'OPENCUDA_FORWARD|src/forward|libcudart'; then
    echo "RED-LINE VIOLATION: ocrt references cudart/forward" >&2
    exit 2
fi

echo "red-line checks: PASS"
echo "  (1)-(3) source-level clean (no forward/official-header/dl* in compat);"
echo "  (4) .so links no CUDA lib; (5) exports exactly $NEXPORTED official symbols"
echo "      under soname+version node libcudart.so.13; (6) ocrt clean."

md5sum "$BUILD/libocrt_compat.so" \
    "$BUILD/ocrt_compat_mem_probe" "$BUILD/ocrt_compat_ext_probe" \
    "$BUILD/ocrt_compat_mt_probe" "$BUILD/ocrt_compat_x159_probe" \
    | tee "$BUILD/artifacts160.md5"

if [[ "${1:-}" == "--run" ]]; then
    LOGDIR="$BUILD/logs/$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$LOGDIR"
    echo "== nvidia-smi (confirm GPU idle before running) =="
    nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv | tee "$LOGDIR/nvidia-smi.csv"
    echo
    rc=0
    run() { # name, cmd...
        local name="$1"; shift
        echo "== $name =="
        "$@" 2>&1 | tee "$LOGDIR/$name.log" || { rc=1; echo "** $name FAILED **"; }
        echo
    }

    # ---- SA-0157/0158 regression trio (no launch symbols → mode-agnostic)
    run compat_mem_probe_regression "$BUILD/ocrt_compat_mem_probe" "$BUILD/libocrt_compat.so"
    run compat_ext_probe            "$BUILD/ocrt_compat_ext_probe" "$BUILD/libocrt_compat.so"
    run compat_mt_probe             "$BUILD/ocrt_compat_mt_probe" "$BUILD/libocrt_compat.so"

    # ---- x159 probe: legacy801 mode = SA-0159 contract MUST still hold
    echo "== compat_x159_probe (OCRT_COMPAT_LAUNCH_MODE=legacy801 — SA-0159 gate contract) =="
    ( OCRT_COMPAT_LAUNCH_MODE=legacy801 \
        "$BUILD/ocrt_compat_x159_probe" "$BUILD/libocrt_compat.so" \
        2>&1 | tee "$LOGDIR/x159_legacy801.log" ) \
        || { rc=1; echo "** x159 legacy801 FAILED **"; }
    echo
    # x159 default-mode run: NEW contract evidence — X7's launch gates now
    # LOUD-ABORT (expected non-zero exit + LOUD-WALL line; forensic, not fatal)
    echo "== compat_x159_probe (default mode — NEW wall contract evidence, expected abort at X7) =="
    ( "$BUILD/ocrt_compat_x159_probe" "$BUILD/libocrt_compat.so" \
        > "$LOGDIR/x159_default_wall.log" 2>&1 ) \
        || echo "(x159 default-mode exited non-zero — EXPECTED: the wall aborts at X7 launch gates; log kept)"
    if grep -q "LOUD-WALL" "$LOGDIR/x159_default_wall.log"; then
        echo "x159 default-mode: LOUD-WALL observed (new contract confirmed)"
    else
        echo "** x159 default-mode: NO LOUD-WALL — wall contract NOT confirmed **"
        rc=1
    fi
    echo

    # ---- PyTorch memory-path E2E (SA-0159 milestone must NOT regress)
    E2E="$SRC/tests/torch_mem_e2e.py"

    echo "== e2e_A1_lddebug_evidence (LD_DEBUG=libs, compat preload) =="
    ( LD_PRELOAD="$BUILD/libocrt_compat.so" LD_DEBUG=libs \
        "$VENV_PY" "$E2E" > "$LOGDIR/e2e_A1_lddebug.log" 2>&1 ) \
        || { rc=1; echo "** A1 FAILED **"; }
    if grep -q "nvidia/cu13/lib/libcudart" "$LOGDIR/e2e_A1_lddebug.log"; then
        echo "** A1 WARNING: official cudart path appears in LD_DEBUG log **"
    else
        echo "A1 EVIDENCE: no official cudart path in LD_DEBUG log (soname dedup confirmed)" \
            | tee "$LOGDIR/e2e_A1_cudart_lines.txt"
    fi
    echo

    echo "== e2e_A2_compat (LD_PRELOAD compat, default launch policy) =="
    ( LD_PRELOAD="$BUILD/libocrt_compat.so" "$VENV_PY" "$E2E" \
        > "$LOGDIR/e2e_A2_compat.log" 2>&1 ) || { rc=1; echo "** A2 FAILED **"; }

    echo "== e2e_B_official (no preload) =="
    ( "$VENV_PY" "$E2E" > "$LOGDIR/e2e_B_official.log" 2>&1 ) \
        || { rc=1; echo "** B FAILED **"; }

    echo "== e2e_diff (A2 compat vs B official) =="
    if diff "$LOGDIR/e2e_A2_compat.log" "$LOGDIR/e2e_B_official.log" \
        > "$LOGDIR/e2e_diff.txt" 2>&1; then
        echo "E2E DIFF: IDENTICAL (byte-for-byte)" | tee -a "$LOGDIR/e2e_diff.txt"
    else
        echo "E2E DIFF: DIVERGENCE (see $LOGDIR/e2e_diff.txt)" | tee -a "$LOGDIR/e2e_diff.txt"
        rc=1
    fi
    echo

    # ---- WALL DATA VERIFICATION (data-verifying — pitfall 7): the OQ-28
    # acceptance. compat must LOUD-ABORT or produce correct data; silent
    # x0=0.0 is a hard FAIL. With the stage-3 engine, compat is EXPECTED to
    # reach KERNELS-RUN (the wall's escape direction is real execution).
    WALL="$SRC/tests/torch_wall_data_verify.py"
    echo "== wall_verify_official (no preload — control: KERNELS-RUN expected) =="
    ( "$VENV_PY" "$WALL" > "$LOGDIR/wall_official.log" 2>&1 ) \
        || { rc=1; echo "** wall official FAILED **"; }
    grep -E "VERDICT|x0=" "$LOGDIR/wall_official.log" | tee "$LOGDIR/wall_verdict.txt" || true
    echo

    echo "== wall_verify_compat (LD_PRELOAD compat — KERNELS-RUN or LOUD-ABORT required) =="
    ( LD_PRELOAD="$BUILD/libocrt_compat.so" "$VENV_PY" "$WALL" \
        > "$LOGDIR/wall_compat.log" 2>&1 ) \
        || echo "(wall compat exited non-zero — abort expected if engine boundary hit; verdict below)"
    if grep -q "VERDICT: KERNELS-RUN" "$LOGDIR/wall_compat.log"; then
        echo "wall compat: KERNELS-RUN (real launch produced correct data — OQ-28 resolved by execution)" \
            | tee -a "$LOGDIR/wall_verdict.txt"
    elif grep -q "LOUD-WALL" "$LOGDIR/wall_compat.log"; then
        echo "wall compat: LOUD-WALL abort (OQ-28 fixed — no silent corruption)" \
            | tee -a "$LOGDIR/wall_verdict.txt"
    else
        echo "** wall compat: NEITHER loud nor correct — SILENT CORRUPTION REGRESSION **" \
            | tee -a "$LOGDIR/wall_verdict.txt"
        rc=1
    fi
    echo

    # ---- STAGE-3 own-kernel launch differential (SA-0160): nvcc-compiled
    # probe kernels through the FULL registration→stub→launch chain under
    # compat vs official — must be byte-identical. Images compiled in-place
    # (SA-0156 pattern: arch derived from nvidia-smi, never committed).
    echo "== stage3_launch_differential (own kernels via stub path) =="
    NVCC="$CUDA_HOME/bin/nvcc"
    ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '.' | tr -d ' ')"
    S3="$BUILD/sa0160"
    mkdir -p "$S3"
    "$NVCC" -fatbin "$SRC/tests/sa0160_kernels.cu" -arch="$ARCH" -o "$S3/e1_blob.fatbin" \
        && "$NVCC" -c "$SRC/tests/sa0160_kernels.cu" -arch="$ARCH" -o "$S3/e1_kernels.o" \
        && "$NVCC" -c "$SRC/tests/sa0160_launch_main.cu" -arch="$ARCH" -o "$S3/e1_main.o" \
        && g++ "$S3/e1_main.o" "$S3/e1_kernels.o" -o "$S3/sa0160_launch_path" \
            -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64" \
        || { rc=1; echo "** stage3 probe build FAILED **"; }
    if [[ -x "$S3/sa0160_launch_path" ]]; then
        ( cd "$S3" && ./sa0160_launch_path e1_blob.fatbin ) \
            > "$LOGDIR/stage3_official.log" 2>&1 \
            || { rc=1; echo "** stage3 official FAILED **"; }
        ( cd "$S3" && LD_PRELOAD="$BUILD/libocrt_compat.so" \
            ./sa0160_launch_path e1_blob.fatbin ) \
            > "$LOGDIR/stage3_compat.log" 2>&1 \
            || { rc=1; echo "** stage3 compat FAILED (wall/abort?) **"; }
        if diff "$LOGDIR/stage3_official.log" "$LOGDIR/stage3_compat.log" \
            > "$LOGDIR/stage3_diff.txt" 2>&1; then
            echo "stage3 differential: IDENTICAL (own kernels: compat == official)" \
                | tee -a "$LOGDIR/stage3_diff.txt"
        else
            echo "** stage3 differential: DIVERGENCE **" | tee -a "$LOGDIR/stage3_diff.txt"
            rc=1
        fi
        grep -E "FILL|SCALE|SMEM|VERDICT" "$LOGDIR/stage3_compat.log" || true
    fi
    echo

    # ---- ROBUSTNESS (persisted per PM rework 2026-12-18 — the original
    # 50-round run was exploratory; this is the reproducible form):
    # 50-round cache-hit stress + mixed kernels + non-default stream.
    # compat AND official control must BOTH reach VERDICT: ROBUST-OK with
    # byte-identical logs (determinism).
    echo "== robust_verify (sa0160_robust.py: compat vs official control) =="
    ROB="$SRC/tests/sa0160_robust.py"
    ( "$VENV_PY" "$ROB" > "$LOGDIR/robust_official.log" 2>&1 ) \
        || { rc=1; echo "** robust official FAILED **"; }
    ( LD_PRELOAD="$BUILD/libocrt_compat.so" "$VENV_PY" "$ROB" \
        > "$LOGDIR/robust_compat.log" 2>&1 ) \
        || { rc=1; echo "** robust compat FAILED **"; }
    if grep -q "VERDICT: ROBUST-OK" "$LOGDIR/robust_compat.log" \
        && grep -q "VERDICT: ROBUST-OK" "$LOGDIR/robust_official.log" \
        && diff "$LOGDIR/robust_official.log" "$LOGDIR/robust_compat.log" \
            > "$LOGDIR/robust_diff.txt" 2>&1; then
        echo "robust: ROBUST-OK on both sides, logs byte-identical" \
            | tee -a "$LOGDIR/robust_diff.txt"
    else
        echo "** robust: VERDICT/DIFF failure (see robust_compat.log / robust_official.log) **"
        rc=1
    fi
    grep -E "R1-OK|R2-OK|R3-OK|VERDICT" "$LOGDIR/robust_compat.log" || true
    echo

    # ---- forensic C-run (stage-10 kernel probe under the new policy)
    echo "== e2e_C_wall_probe (forensic: stage-10 under new policy; abort expected) =="
    ( OCRT_COMPAT_GATE_TRACE=1 OCRT_E2E_KERNEL_PROBE=1 \
        LD_PRELOAD="$BUILD/libocrt_compat.so" "$VENV_PY" "$E2E" \
        > "$LOGDIR/e2e_C_wall_probe.log" 2>&1 ) \
        || echo "(C exited non-zero — expected: stage-10 kernel probe hits the wall; log kept)"

    echo "logs: $LOGDIR"
    echo "artifacts md5: $BUILD/artifacts160.md5"
    exit $rc
fi