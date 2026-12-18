#!/usr/bin/env bash
# SA-0159 (T-foundation-pytorch-mem-e2e): build (+ optionally run) the compat
# libcudart v3 — the 106-symbol surface (SA-0158's 42 + SA-0159's 64) — and
# its differential tests + the PyTorch memory-path E2E.
#
# WHY 106 (loader reality, 2026-12-18): CPython dlopens extension modules
# with RTLD_NOW (sys.getdlopenflags()==2 verified in the target venv), so
# `import torch` fails at LOAD unless every cudart symbol in the dependency
# closure exists. The eager closure of torch._C references 104; torch/lib
# -wide (incl. lazy libtorch_cuda_linalg) references 106 = SA-0158's 96
# public + 10 internal __cuda* symbols. Existence is forced; behavior is
# tiered (real / bookkeeping / gate — ocrt_compat.h SA-0159 section).
#
# build_compat158.sh is UNCHANGED (42-symbol artifact + its own red-line
# battery); this script is the successor for the 106 build. Same out-of-tree
# design: artifacts go to $OCRT_COMPAT_BUILD (WSL ext4, default
# $HOME/ocrt-compat-build) — never into the repo, never into the main CMake
# build. NOTE: both scripts write $BUILD/libocrt_compat.so — last build
# wins; run this one last (or rerun 158 to restore its artifact).
#
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/compat/build_compat159.sh          # build + red-line checks
#   bash src/foundation/compat/build_compat159.sh --run    # build + GPU runs:
#       SA-0157/0158 regression trio + x159 probe + torch E2E A/B diff + wall probe
set -euo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
BUILD="${OCRT_COMPAT_BUILD:-$HOME/ocrt-compat-build}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
CC="${CC:-gcc}"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
SRC="$REPO/src/foundation"
OCRT_SRC="$SRC/ocrt/ocrt_driver.c $SRC/ocrt/ocrt.c"
# SA-0157/0158 compat sources (UNCHANGED) + SA-0159 additions
COMPAT_SRC="$SRC/compat/compat_core.c $SRC/compat/compat_mem.c \
$SRC/compat/compat_stream.c $SRC/compat/compat_dev.c $SRC/compat/compat_pinned.c \
$SRC/compat/compat_x159.c $SRC/compat/compat_reg.c $SRC/compat/compat_gate.c"
MAP="$SRC/compat/libcudart159.map"

mkdir -p "$BUILD"
echo "== build (out-of-tree → $BUILD) =="

# 1) compat libcudart v3: the full 106-symbol eager-closure surface on ocrt,
 #    soname + version node as SA-0158 (OQ-19). CLEAN-ROOM BY CONSTRUCTION:
 #    compiled WITHOUT any CUDA include path. -fvisibility=hidden + version
 #    script: only the official surface is exported.
"$CC" -std=gnu11 -Wall -Wextra -O2 -fPIC -fvisibility=hidden \
    -I"$SRC/ocrt" -I"$SRC/compat" \
    -shared -o "$BUILD/libocrt_compat.so" \
    $OCRT_SRC $COMPAT_SRC \
    -Wl,-soname,libcudart.so.13 -Wl,--version-script="$MAP" -ldl -pthread

# 2) SA-0159 x159 differential probe (T1 parity + bookkeeping functional +
#    gate contract). TEST-ONLY observer (links cudart, dlopens the compat .so).
"$CC" -std=c11 -Wall -Wextra -O2 -I"$CUDA_HOME/include" \
    "$SRC/tests/ocrt_compat_x159_probe.c" \
    -o "$BUILD/ocrt_compat_x159_probe" -ldl -pthread \
    -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"

echo "built OK: $BUILD/libocrt_compat.so (+ x159 probe)"

# ----------------------------------------------------------------------
# Red-line self-checks (taskbook §二; same battery as SA-0157/0158):
#   (1) no forward-layer / OPENCUDA_FORWARD refs in compat sources;
#   (2) no official header includes in compat sources (build proves it);
#   (3) compat sources never touch the dynamic loader;
#   (4) the .so links NO CUDA library at all;
#   (5) the .so exports EXACTLY the libcudart159.map global list + soname
#       + version node;
#   (6) the ocrt layer still contains zero cudart references.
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

# (5) exported surface == exactly the map's global list; soname + version node.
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

# (6) ocrt layer: zero cudart references (source + binary).
if "$CC" -E -I"$SRC/ocrt" "$SRC/ocrt/ocrt.c" "$SRC/ocrt/ocrt_driver.c" \
    | grep -nE 'OPENCUDA_FORWARD|src/forward|libcudart'; then
    echo "RED-LINE VIOLATION: ocrt references cudart/forward" >&2
    exit 2
fi

echo "red-line checks: PASS"
echo "  (1)-(3) source-level clean (no forward/official-header/dl* in compat);"
echo "  (4) .so links no CUDA lib; (5) exports exactly $NEXPORTED official symbols"
echo "      under soname+version node libcudart.so.13; (6) ocrt clean."

md5sum "$BUILD/libocrt_compat.so" "$BUILD/ocrt_compat_x159_probe" \
    | tee "$BUILD/artifacts159.md5"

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

    # ---- SA-0157/0158 regression trio against the 106-symbol .so -------
    # (probes rebuilt from UNCHANGED sources; TEST-ONLY)
    echo "== rebuild regression probes (unchanged SA-0157/0158 sources) =="
    "$CC" -std=c11 -Wall -Wextra -O2 -I"$CUDA_HOME/include" \
        "$SRC/tests/ocrt_compat_mem_probe.c" \
        -o "$BUILD/ocrt_compat_mem_probe" -ldl -pthread \
        -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"
    "$CC" -std=c11 -Wall -Wextra -O2 -I"$CUDA_HOME/include" \
        "$SRC/tests/ocrt_compat_ext_probe.c" \
        -o "$BUILD/ocrt_compat_ext_probe" -ldl -pthread \
        -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"
    "$CC" -std=c11 -Wall -Wextra -O2 -I"$CUDA_HOME/include" \
        "$SRC/tests/ocrt_compat_mt_probe.c" \
        -o "$BUILD/ocrt_compat_mt_probe" -ldl -pthread \
        -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"

    run compat_mem_probe_regression "$BUILD/ocrt_compat_mem_probe" "$BUILD/libocrt_compat.so"
    run compat_ext_probe            "$BUILD/ocrt_compat_ext_probe" "$BUILD/libocrt_compat.so"
    run compat_mt_probe             "$BUILD/ocrt_compat_mt_probe" "$BUILD/libocrt_compat.so"
    run compat_x159_probe           "$BUILD/ocrt_compat_x159_probe" "$BUILD/libocrt_compat.so"

    # ---- PyTorch memory-path E2E (the milestone) -------------------------
    E2E="$SRC/tests/torch_mem_e2e.py"

    # A1: LD_DEBUG evidence run — proves the OFFICIAL cudart is never loaded
    # (soname dedup: the preloaded compat .so answers every libcudart.so.13
    # ref). Log kept; summary = the cudart-related loader lines.
    echo "== e2e_A1_lddebug_evidence (LD_DEBUG=libs, compat preload) =="
    ( LD_PRELOAD="$BUILD/libocrt_compat.so" LD_DEBUG=libs \
        "$VENV_PY" "$E2E" > "$LOGDIR/e2e_A1_lddebug.log" 2>&1 ) \
        || { rc=1; echo "** A1 FAILED **"; }
    grep -E "libcudart" "$LOGDIR/e2e_A1_lddebug.log" \
        | grep -E "trying file|file=.*libcudart|calling init|done" \
        | sort -u | head -30 | tee "$LOGDIR/e2e_A1_cudart_lines.txt" || true
    if grep -q "nvidia/cu13/lib/libcudart" "$LOGDIR/e2e_A1_lddebug.log"; then
        echo "** A1 WARNING: official cudart path appears in LD_DEBUG log **"
    else
        echo "A1 EVIDENCE: no official cudart path in LD_DEBUG log (soname dedup confirmed)" \
            | tee "$LOGDIR/e2e_A1_cudart_lines.txt"
    fi

    # A2: clean compat run (the differential side)
    echo "== e2e_A2_compat (LD_PRELOAD compat) =="
    ( LD_PRELOAD="$BUILD/libocrt_compat.so" "$VENV_PY" "$E2E" \
        > "$LOGDIR/e2e_A2_compat.log" 2>&1 ) || { rc=1; echo "** A2 FAILED **"; }

    # B: official control (no preload)
    echo "== e2e_B_official (no preload) =="
    ( "$VENV_PY" "$E2E" > "$LOGDIR/e2e_B_official.log" 2>&1 ) \
        || { rc=1; echo "** B FAILED **"; }

    # Differential verdict: A2 vs B byte-identical?
    echo "== e2e_diff (A2 compat vs B official) =="
    if diff "$LOGDIR/e2e_A2_compat.log" "$LOGDIR/e2e_B_official.log" \
        > "$LOGDIR/e2e_diff.txt" 2>&1; then
        echo "E2E DIFF: IDENTICAL (byte-for-byte)" | tee -a "$LOGDIR/e2e_diff.txt"
    else
        echo "E2E DIFF: DIVERGENCE (see $LOGDIR/e2e_diff.txt)" | tee -a "$LOGDIR/e2e_diff.txt"
        rc=1
    fi

    # C: wall-probe forensic run (compat, gate trace ON, kernel-probe stage
    # ON) — NOT part of the diff target; records where the kernel wall is.
    echo "== e2e_C_wall_probe (forensic: gate trace + torch.zeros kernel attempt) =="
    ( OCRT_COMPAT_GATE_TRACE=1 OCRT_E2E_KERNEL_PROBE=1 \
        LD_PRELOAD="$BUILD/libocrt_compat.so" "$VENV_PY" "$E2E" \
        > "$LOGDIR/e2e_C_wall_probe.log" 2>&1 ) \
        || echo "(C exited non-zero — expected if the wall probe aborts; log kept)"

    echo "logs: $LOGDIR"
    echo "artifacts md5: $BUILD/artifacts159.md5"
    exit $rc
fi
