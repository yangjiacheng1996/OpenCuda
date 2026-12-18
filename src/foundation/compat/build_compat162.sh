#!/usr/bin/env bash
# SA-0162 (T-foundation-func-attr-promote): build (+ optionally run) the
# compat libcudart v5 — the 106-symbol surface (UNCHANGED map) with:
#   - the func/attribute family PROMOTED (gate 801 → real impls in
#     compat_funcattr.c: registry resolve → SA-0160 materialization engine
#     → driver cuFuncGetAttribute / cuFuncSetAttribute / cuOccupancy*
#     pass-through; the flash-attention unblock, SA-0161 appendix A/OQ-A);
#   - the OQ-33 registry hash (compat_reg.c: O(1) per-launch lookups,
#     behavior-identical first-match — parity argument in the file).
#
# build_compat160.sh is UNCHANGED (its own artifact battery); this script
# is the successor for the SA-0162 build. Same out-of-tree design: artifacts
# go to $OCRT_COMPAT_BUILD (WSL ext4, default $HOME/ocrt-compat-build).
# NOTE: build_compat160.sh and build_compat162.sh both write
# $BUILD/libocrt_compat.so — last build wins (same note as SA-0160).
#
# Verification battery (taskbook SA-0162 §五):
#   1. red-line self-checks (same battery as SA-0157..0160);
#   2. SA-0160 regression battery — must stay green (behavior unchanged):
#      mem 86/0 + ext 224/0 + mt 4/0 + x159 legacy801 (140/0 after the
#      promotion dropped 4 gate-table entries per the SA-0159 iter-2
#      precedent) + x159 default LOUD-WALL + E2E A1/A2/B + wall verify +
#      stage-3 own-kernel differential + robust;
#   3. SA-0162 funcattr probe differential (official vs compat — the
#      promoted family's observed behavior matrix, data-verified: the
#      flash shape SetAttribute(8,64KB) + >48KB launch + data check);
#   4. SA-0161 stages 1/1b/2/4 (must stay IDENTICAL) + stage 3 six routes
#      (flash: DIVERGENCE → IDENTICAL — the OQ-A acceptance);
#   5. timing2 decomposition (informational — OQ-33 before/after: the
#      position-dependent +25.5us/+8.4us scan must collapse).
#
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/compat/build_compat162.sh          # build + red-line
#   bash src/foundation/compat/build_compat162.sh --run    # build + GPU runs
set -euo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
BUILD="${OCRT_COMPAT_BUILD:-$HOME/ocrt-compat-build}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
CC="${CC:-gcc}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
SRC="$REPO/src/foundation"
OCRT_SRC="$SRC/ocrt/ocrt_driver.c $SRC/ocrt/ocrt.c"
# SA-0157/0158/0159/0160 compat sources (UNCHANGED except the sanctioned
# promotion points: compat_gate.c lost 4 gate bodies, compat_reg.c gained
# the OQ-33 hash, compat_launch.c gained the materialize accessor) +
# SA-0162 addition (compat_funcattr.c)
COMPAT_SRC="$SRC/compat/compat_core.c $SRC/compat/compat_mem.c \
$SRC/compat/compat_stream.c $SRC/compat/compat_dev.c $SRC/compat/compat_pinned.c \
$SRC/compat/compat_x159.c $SRC/compat/compat_reg.c $SRC/compat/compat_gate.c \
$SRC/compat/compat_launch.c $SRC/compat/compat_funcattr.c"
MAP="$SRC/compat/libcudart159.map"   # surface UNCHANGED (106 symbols)

mkdir -p "$BUILD"
echo "== build (out-of-tree → $BUILD) =="

# 1) compat libcudart v5: 106-symbol surface + SA-0162 promotion + hash.
#    CLEAN-ROOM BY CONSTRUCTION: compiled WITHOUT any CUDA include path.
"$CC" -std=gnu11 -Wall -Wextra -O2 -fPIC -fvisibility=hidden \
    -I"$SRC/ocrt" -I"$SRC/compat" \
    -shared -o "$BUILD/libocrt_compat.so" \
    $OCRT_SRC $COMPAT_SRC \
    -Wl,-soname,libcudart.so.13 -Wl,--version-script="$MAP" -ldl -pthread

# 2) TEST-ONLY probes (mem/ext/mt unchanged; x159 updated for the
#    promotion — 4 entries left the gate table, SA-0159 iter-2 precedent)
for probe in ocrt_compat_mem_probe ocrt_compat_ext_probe ocrt_compat_mt_probe ocrt_compat_x159_probe; do
    "$CC" -std=c11 -Wall -Wextra -O2 -I"$CUDA_HOME/include" \
        "$SRC/tests/$probe.c" \
        -o "$BUILD/$probe" -ldl -pthread \
        -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"
done

# 3) SA-0162 funcattr probe (TEST-ONLY; nvcc-compiled so the kernels carry
#    the REAL registration stubs — the differential runs the SAME binary
#    under official and compat)
NVCC="$CUDA_HOME/bin/nvcc"
ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '.' | tr -d ' ')"
FA="$BUILD/sa0162"
mkdir -p "$FA"
"$NVCC" -fatbin "$SRC/tests/sa0162_funcattr_kernels.cu" -arch="$ARCH" -o "$FA/sa0162_blob.fatbin"
"$NVCC" -c "$SRC/tests/sa0162_funcattr_kernels.cu" -arch="$ARCH" -o "$FA/sa0162_kernels.o"
"$NVCC" -c "$SRC/tests/sa0162_funcattr_probe.cu" -arch="$ARCH" -o "$FA/sa0162_probe.o"
g++ "$FA/sa0162_probe.o" "$FA/sa0162_kernels.o" -o "$FA/sa0162_funcattr_probe" \
    -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64" -ldl

echo "built OK: $BUILD/libocrt_compat.so (+ 4 regression probes + sa0162 funcattr probe)"

# ----------------------------------------------------------------------
# Red-line self-checks (taskbook §二; same battery as SA-0157..0160)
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
echo "  (1)-(3) source-level clean (no forward/official-header/dl* in compat,"
echo "      incl. the new compat_funcattr.c); (4) .so links no CUDA lib;"
echo "  (5) exports exactly $NEXPORTED official symbols under soname+version"
echo "      node libcudart.so.13 (map UNCHANGED — promotion keeps symbols);"
echo "  (6) ocrt clean."

md5sum "$BUILD/libocrt_compat.so" \
    "$BUILD/ocrt_compat_mem_probe" "$BUILD/ocrt_compat_ext_probe" \
    "$BUILD/ocrt_compat_mt_probe" "$BUILD/ocrt_compat_x159_probe" \
    "$FA/sa0162_funcattr_probe" \
    | tee "$BUILD/artifacts162.md5"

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
    fail() { rc=1; echo "** $1 **"; }

    # ==================================================================
    # PART A — SA-0160 regression battery (behavior must NOT change)
    # ==================================================================

    # ---- SA-0157/0158 regression trio (no launch symbols → mode-agnostic)
    run compat_mem_probe_regression "$BUILD/ocrt_compat_mem_probe" "$BUILD/libocrt_compat.so"
    run compat_ext_probe            "$BUILD/ocrt_compat_ext_probe" "$BUILD/libocrt_compat.so"
    run compat_mt_probe             "$BUILD/ocrt_compat_mt_probe" "$BUILD/libocrt_compat.so"

    # ---- x159 probe: legacy801 mode = SA-0159 gate contract (45 gates now;
    #      the 4 promoted entries left the table per the iter-2 precedent)
    echo "== compat_x159_probe (OCRT_COMPAT_LAUNCH_MODE=legacy801 — SA-0159 gate contract) =="
    ( OCRT_COMPAT_LAUNCH_MODE=legacy801 \
        "$BUILD/ocrt_compat_x159_probe" "$BUILD/libocrt_compat.so" \
        2>&1 | tee "$LOGDIR/x159_legacy801.log" ) \
        || { rc=1; echo "** x159 legacy801 FAILED **"; }
    echo
    # x159 default-mode run: NEW wall contract evidence (expected abort at
    # the first launch gate; forensic, not fatal)
    echo "== compat_x159_probe (default mode — wall contract evidence, expected abort at X7) =="
    ( "$BUILD/ocrt_compat_x159_probe" "$BUILD/libocrt_compat.so" \
        > "$LOGDIR/x159_default_wall.log" 2>&1 ) \
        || echo "(x159 default-mode exited non-zero — EXPECTED: the wall aborts at X7 launch gates; log kept)"
    if grep -q "LOUD-WALL" "$LOGDIR/x159_default_wall.log"; then
        echo "x159 default-mode: LOUD-WALL observed (wall contract confirmed)"
    else
        fail "x159 default-mode: NO LOUD-WALL — wall contract NOT confirmed"
    fi
    echo

    # ---- SA-0162 funcattr probe differential (THE promotion acceptance;
    #      data-verified: the flash shape raises attr 8 to 64KB then
    #      launches >48KB dynamic smem and checks the DATA)
    echo "== sa0162_funcattr_probe : official (no preload) =="
    ( "$FA/sa0162_funcattr_probe" "$FA/sa0162_blob.fatbin" \
        > "$LOGDIR/funcattr_official.log" 2>&1 ) \
        || { rc=1; echo "** funcattr official FAILED **"; }
    echo "== sa0162_funcattr_probe : compat (LD_PRELOAD) =="
    ( LD_PRELOAD="$BUILD/libocrt_compat.so" \
        "$FA/sa0162_funcattr_probe" "$FA/sa0162_blob.fatbin" \
        > "$LOGDIR/funcattr_compat.log" 2>&1 ) \
        || { rc=1; echo "** funcattr compat FAILED **"; }
    if diff "$LOGDIR/funcattr_official.log" "$LOGDIR/funcattr_compat.log" \
        > "$LOGDIR/funcattr_diff.txt" 2>&1; then
        echo "funcattr differential: IDENTICAL (official == compat)" \
            | tee -a "$LOGDIR/funcattr_diff.txt"
    else
        fail "funcattr differential: DIVERGENCE (see funcattr_diff.txt)"
    fi
    grep -E "P1 (set|launch|data)|P3 (set|get|occ)" "$LOGDIR/funcattr_compat.log" || true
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
        echo "A1 EVIDENCE: no official cudart path in LD_DEBUG log (soname dedup confirmed)"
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
        fail "E2E DIFF: DIVERGENCE (see $LOGDIR/e2e_diff.txt)"
    fi
    echo

    # ---- WALL DATA VERIFICATION (SA-0160 OQ-28 acceptance must hold)
    WALL="$SRC/tests/torch_wall_data_verify.py"
    echo "== wall_verify_official (no preload — control: KERNELS-RUN expected) =="
    ( "$VENV_PY" "$WALL" > "$LOGDIR/wall_official.log" 2>&1 ) \
        || { rc=1; echo "** wall official FAILED **"; }
    grep -E "VERDICT|x0=" "$LOGDIR/wall_official.log" | tee "$LOGDIR/wall_verdict.txt" || true
    echo

    echo "== wall_verify_compat (LD_PRELOAD compat — KERNELS-RUN required) =="
    ( LD_PRELOAD="$BUILD/libocrt_compat.so" "$VENV_PY" "$WALL" \
        > "$LOGDIR/wall_compat.log" 2>&1 ) \
        || echo "(wall compat exited non-zero — abort expected if engine boundary hit; verdict below)"
    if grep -q "VERDICT: KERNELS-RUN" "$LOGDIR/wall_compat.log"; then
        echo "wall compat: KERNELS-RUN (real launch produced correct data)" \
            | tee -a "$LOGDIR/wall_verdict.txt"
    elif grep -q "LOUD-WALL" "$LOGDIR/wall_compat.log"; then
        echo "wall compat: LOUD-WALL abort (OQ-28 fixed — no silent corruption)" \
            | tee -a "$LOGDIR/wall_verdict.txt"
    else
        fail "wall compat: NEITHER loud nor correct — SILENT CORRUPTION REGRESSION"
    fi
    echo

    # ---- STAGE-3 own-kernel launch differential (SA-0160)
    echo "== stage3_launch_differential (own kernels via stub path) =="
    S3="$BUILD/sa0160"
    mkdir -p "$S3"
    "$NVCC" -fatbin "$SRC/tests/sa0160_kernels.cu" -arch="$ARCH" -o "$S3/e1_blob.fatbin" \
        && "$NVCC" -c "$SRC/tests/sa0160_kernels.cu" -arch="$ARCH" -o "$S3/e1_kernels.o" \
        && "$NVCC" -c "$SRC/tests/sa0160_launch_main.cu" -arch="$ARCH" -o "$S3/e1_main.o" \
        && g++ "$S3/e1_main.o" "$S3/e1_kernels.o" -o "$S3/sa0160_launch_path" \
            -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64" \
        || fail "stage3 probe build FAILED"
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
            fail "stage3 differential: DIVERGENCE"
        fi
        grep -E "FILL|SCALE|SMEM|VERDICT" "$LOGDIR/stage3_compat.log" || true
    fi
    echo

    # ---- ROBUSTNESS (SA-0160 persisted battery)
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
        fail "robust: VERDICT/DIFF failure (see robust_compat.log / robust_official.log)"
    fi
    grep -E "R1-OK|R2-OK|R3-OK|VERDICT" "$LOGDIR/robust_compat.log" || true
    echo

    # ==================================================================
    # PART B — SA-0161 workload battery (stages must stay IDENTICAL;
    #          flash must flip DIVERGENCE → IDENTICAL — the OQ-A acceptance)
    # ==================================================================
    TESTS="$SRC/tests"
    COMPAT_SO="$BUILD/libocrt_compat.so"

    run_both() { # <tag> <script.py> [grep-filter-expr for the diff]
        local tag="$1" script="$2" filt="${3:-}"
        echo "== $tag : official (no preload) =="
        "$VENV_PY" "$TESTS/$script" > "$LOGDIR/${tag}_official.log" 2>&1
        local rc_off=$?
        echo "   rc=$rc_off"
        echo "== $tag : compat (LD_PRELOAD) =="
        LD_PRELOAD="$COMPAT_SO" "$VENV_PY" "$TESTS/$script" \
            > "$LOGDIR/${tag}_compat.log" 2>&1
        local rc_com=$?
        echo "   rc=$rc_com"
        if [[ -n "$filt" ]]; then
            grep -vE "$filt" "$LOGDIR/${tag}_official.log" \
                > "$LOGDIR/${tag}_official.filt"
            grep -vE "$filt" "$LOGDIR/${tag}_compat.log" > "$LOGDIR/${tag}_compat.filt"
            if diff "$LOGDIR/${tag}_official.filt" "$LOGDIR/${tag}_compat.filt" \
                > "$LOGDIR/${tag}_diff.txt" 2>&1; then
                echo "   DIFF: IDENTICAL (filtered: $filt)" \
                    | tee -a "$LOGDIR/${tag}_diff.txt"
            else
                echo "   DIFF: DIVERGENCE (see ${tag}_diff.txt)"
                rc=1
            fi
        else
            if diff "$LOGDIR/${tag}_official.log" "$LOGDIR/${tag}_compat.log" \
                > "$LOGDIR/${tag}_diff.txt" 2>&1; then
                echo "   DIFF: IDENTICAL" | tee -a "$LOGDIR/${tag}_diff.txt"
            else
                echo "   DIFF: DIVERGENCE (see ${tag}_diff.txt)"
                rc=1
            fi
        fi
        echo
    }

    # ---- Stage 1 / 1b / 2 / 4 (SA-0161: must stay IDENTICAL)
    run_both s1_gemm sa0161_stage1_gemm.py
    run_both s1b_llm_shapes sa0161_stage1b_llm_shapes.py
    run_both s2_backend sa0161_stage2_backend.py
    # E5 provenance lines differ BY DESIGN (compat_loaded) — filtered.
    run_both s4_e2e sa0161_stage4_e2e.py '^(\[E5\]|E5 compat_loaded|  [A-Za-z_]+ -> )'

    # ---- Stage 3 attention: six routes, one backend per process (loud-
    #      wall aborts are uncatchable — process isolation). FLASH is the
    #      acceptance: SA-0161 measured DIVERGENCE (AcceleratorError at the
    #      cudaFuncSetAttribute gate); it must now be IDENTICAL.
    for b in manual default math flash mem_efficient cudnn; do
        echo "== s3_attn_${b} : official =="
        "$VENV_PY" "$TESTS/sa0161_stage3_attention.py" "$b" \
            > "$LOGDIR/s3_attn_${b}_official.log" 2>&1
        rc_off=$?
        echo "   rc=$rc_off"
        echo "== s3_attn_${b} : compat =="
        LD_PRELOAD="$COMPAT_SO" "$VENV_PY" "$TESTS/sa0161_stage3_attention.py" "$b" \
            > "$LOGDIR/s3_attn_${b}_compat.log" 2>&1
        rc_com=$?
        echo "   rc=$rc_com"
        if diff "$LOGDIR/s3_attn_${b}_official.log" "$LOGDIR/s3_attn_${b}_compat.log" \
            > "$LOGDIR/s3_attn_${b}_diff.txt" 2>&1; then
            echo "   DIFF: IDENTICAL" | tee -a "$LOGDIR/s3_attn_${b}_diff.txt"
        else
            echo "   DIFF: DIVERGENCE (see s3_attn_${b}_diff.txt)"
            rc=1
        fi
        echo
    done

    # ---- gate trace on the flash route (forensic: the SA-0161 gap was
    #      GATE cudaFuncSetAttribute -> 801; after promotion there must be
    #      NO gate line on the flash path). NOTE: grep -q (not grep -c |
    #      grep -q — pipefail × grep -c's exit-1-on-no-match made the first
    #      draft report a false DIVERGENCE on a zero-hit log, 2026-12-18).
    echo "== gate_trace: stage3 flash under compat with OCRT_COMPAT_GATE_TRACE=1 =="
    ( OCRT_COMPAT_GATE_TRACE=1 LD_PRELOAD="$COMPAT_SO" \
        "$VENV_PY" "$TESTS/sa0161_stage3_attention.py" flash \
        > "$LOGDIR/s3_flash_gatetrace.log" 2>&1 ) \
        || echo "(flash gatetrace exited non-zero — verdict below)"
    if grep -qE 'GATE' "$LOGDIR/s3_flash_gatetrace.log"; then
        grep -E 'GATE' "$LOGDIR/s3_flash_gatetrace.log" || true
        fail "flash gate trace: gate hit(s) remain on the flash path"
    else
        echo "flash gate trace: ZERO gate hits (promotion confirmed on the real path)"
    fi
    grep -E "VERDICT" "$LOGDIR/s3_flash_gatetrace.log" || true
    echo

    # ---- timing2 (OQ-33 before/after — informational, NOT diffed:
    #      SA-0161 recorded compat fill +25.5us / softmax +8.4us position-
    #      dependent scan overhead; the hash must collapse it)
    echo "== timing2 (OQ-33): official =="
    "$VENV_PY" "$TESTS/sa0161_timing2.py" 3000 \
        > "$LOGDIR/timing2_official.log" 2>&1
    echo "   rc=$?"
    sed 's/^/   off| /' "$LOGDIR/timing2_official.log"
    echo "== timing2 (OQ-33): compat =="
    LD_PRELOAD="$COMPAT_SO" "$VENV_PY" "$TESTS/sa0161_timing2.py" 3000 \
        > "$LOGDIR/timing2_compat.log" 2>&1
    echo "   rc=$?"
    sed 's/^/   com| /' "$LOGDIR/timing2_compat.log"
    echo

    echo "== SUMMARY =="
    echo "logs: $LOGDIR"
    echo "artifacts md5: $BUILD/artifacts162.md5"
    grep -h "PASS /" "$LOGDIR"/x159_legacy801.log 2>/dev/null | sed 's/^/x159: /' || true
    grep -h "VERDICT" "$LOGDIR"/s3_attn_*_compat.log 2>/dev/null \
        | sort | uniq -c | tee "$LOGDIR/verdict_summary.txt" || true
    exit $rc
fi
