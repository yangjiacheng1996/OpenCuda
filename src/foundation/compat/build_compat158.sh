#!/usr/bin/env bash
# SA-0158 (T-foundation-compat-cudart-build): build (+ optionally run) the
# compat libcudart v2 — soname + ELF version node + thread model + new
# symbol families — and its C-level differential tests.
#
# Successor of build_compat.sh (SA-0157, kept UNCHANGED for regression);
# same out-of-tree design: artifacts go to $OCRT_COMPAT_BUILD (WSL ext4,
# default $HOME/ocrt-compat-build) — never into the repo, never into the
# main CMake build.
#
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/compat/build_compat158.sh          # build + red-line checks
#   bash src/foundation/compat/build_compat158.sh --run    # build + GPU run (logs → $BUILD/logs)
set -euo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
BUILD="${OCRT_COMPAT_BUILD:-$HOME/ocrt-compat-build}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
CC="${CC:-gcc}"
SRC="$REPO/src/foundation"
OCRT_SRC="$SRC/ocrt/ocrt_driver.c $SRC/ocrt/ocrt.c"
COMPAT_SRC="$SRC/compat/compat_core.c $SRC/compat/compat_mem.c \
$SRC/compat/compat_stream.c $SRC/compat/compat_dev.c $SRC/compat/compat_pinned.c"
MAP="$SRC/compat/libcudart.map"

mkdir -p "$BUILD"
echo "== build (out-of-tree → $BUILD) =="

# 1) compat libcudart v2: official symbol names on ocrt, with
 #    DT_SONAME=libcudart.so.13 + the libcudart.so.13 ELF version node
 #    (OQ-19 landing — see docs/understanding/compat/cudart-build.md §2).
 #    CLEAN-ROOM BY CONSTRUCTION: compiled WITHOUT any CUDA include path
 #    (signatures from our own transcriptions, ocrt_compat.h).
 #    -fvisibility=hidden + version script: only the official surface is
 #    exported, under the version node consumers expect.
"$CC" -std=gnu11 -Wall -Wextra -O2 -fPIC -fvisibility=hidden \
    -I"$SRC/ocrt" -I"$SRC/compat" \
    -shared -o "$BUILD/libocrt_compat.so" \
    $OCRT_SRC $COMPAT_SRC \
    -Wl,-soname,libcudart.so.13 -Wl,--version-script="$MAP" -ldl -pthread

# 2) SA-0157 memory probe — REGRESSION: proves the compat_core.c move +
#    thread-model landing did not change memory-family behavior.
#    TEST-ONLY observer (links cudart, dlopens the compat .so).
"$CC" -std=c11 -Wall -Wextra -O2 -I"$CUDA_HOME/include" \
    "$SRC/tests/ocrt_compat_mem_probe.c" \
    -o "$BUILD/ocrt_compat_mem_probe" -ldl -pthread \
    -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"

# 3) SA-0158 ext probe — new families (streams/events/device+props/error
#    strings/pinned/version) + NULL-code + sticky parity. TEST-ONLY.
"$CC" -std=c11 -Wall -Wextra -O2 -I"$CUDA_HOME/include" \
    "$SRC/tests/ocrt_compat_ext_probe.c" \
    -o "$BUILD/ocrt_compat_ext_probe" -ldl -pthread \
    -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"

# 4) SA-0158 multi-thread probe — OQ-20 thread-model landing
#    (init race / per-thread ctx / sticky isolation / official parity).
#    TEST-ONLY.
"$CC" -std=c11 -Wall -Wextra -O2 -I"$CUDA_HOME/include" \
    "$SRC/tests/ocrt_compat_mt_probe.c" \
    -o "$BUILD/ocrt_compat_mt_probe" -ldl -pthread \
    -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"

# 5) OQ-19 vehicle: minimal program linking the OFFICIAL cudart (carries
#    DT_NEEDED libcudart.so.13 + versioned refs, exactly like PyTorch).
"$CC" -std=c11 -Wall -Wextra -O2 -I"$CUDA_HOME/include" \
    "$SRC/tests/oq19_mini.c" \
    -o "$BUILD/oq19_mini" -ldl \
    -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"

# 6) elapsed three-state root-cause probe (SA-0158 rework artifact):
#    records the OFFICIAL cudaEventElapsedTime behavior matrix (immediate
#    = flaky pass-through of driver state; after-sync = success;
#    unrecorded = 400) + compat parity via dlopen. TEST-ONLY.
"$CC" -std=c11 -Wall -Wextra -O2 -I"$CUDA_HOME/include" \
    "$SRC/tests/oq_elapsed_states.c" \
    -o "$BUILD/oq_elapsed_states" -ldl \
    -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"

echo "built OK: $BUILD/libocrt_compat.so (+ 4 probes + oq19_mini)"

# ----------------------------------------------------------------------
# Red-line self-checks (taskbook §二; same battery as SA-0157, extended):
#   (1) no forward-layer / OPENCUDA_FORWARD refs in compat sources;
#   (2) no official header includes in compat sources (build proves it —
#       no CUDA include path is given);
#   (3) compat sources never touch the dynamic loader;
#   (4) the .so links NO CUDA library at all;
#   (5) the .so exports EXACTLY the libcudart.map global list (and the
#       version node + soname are present — OQ-19 landing);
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

# (5) exported surface == exactly the map's global list; soname + version
#     node present.
EXPECTED="$(awk '/^libcudart.so.13 \{/{ing=1;next} ing&&/global:/{ing=2;next} \
    ing&&/local:/{ing=0} ing==2&&/\/\*|\*\//{next} \
    ing==2{gsub(/;/,"");gsub(/[ \t]/,"");if(length($0))print}' "$MAP" | sort)"
EXPORTED="$(nm -D --defined-only "$BUILD/libocrt_compat.so" | awk '$2=="T"{print $3}' | sed 's/@.*//' | sort)"
if [[ "$EXPORTED" != "$EXPECTED" ]]; then
    echo "RED-LINE VIOLATION: exported surface differs from libcudart.map:" >&2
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

# (6) ocrt layer: zero cudart references (source + binary). Comments may
#     mention libcudart by name; the cpp-level check is the authority.
if grep -rnE 'cudart|OPENCUDA_FORWARD' "$SRC"/ocrt/*.c "$SRC"/ocrt/*.h \
       | grep -vE ':[0-9]+: *\*'; then
    echo "note: raw grep hit in ocrt outside comments — cpp-level check below decides"
fi
if "$CC" -E -I"$SRC/ocrt" "$SRC/ocrt/ocrt.c" "$SRC/ocrt/ocrt_driver.c" \
    | grep -nE 'OPENCUDA_FORWARD|src/forward|libcudart'; then
    echo "RED-LINE VIOLATION: ocrt references cudart/forward" >&2
    exit 2
fi

echo "red-line checks: PASS"
echo "  (1)-(3) source-level clean (no forward/official-header/dl* in compat);"
echo "  (4) .so links no CUDA lib; (5) exports exactly $NEXPORTED official symbols"
echo "      under soname+version node libcudart.so.13; (6) ocrt clean."

md5sum "$BUILD/libocrt_compat.so" "$BUILD/ocrt_compat_mem_probe" \
    "$BUILD/ocrt_compat_ext_probe" "$BUILD/ocrt_compat_mt_probe" \
    "$BUILD/oq19_mini" "$BUILD/oq_elapsed_states" | tee "$BUILD/artifacts158.md5"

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

    run compat_mem_probe_regression "$BUILD/ocrt_compat_mem_probe" "$BUILD/libocrt_compat.so"
    run compat_ext_probe            "$BUILD/ocrt_compat_ext_probe" "$BUILD/libocrt_compat.so"
    run compat_mt_probe             "$BUILD/ocrt_compat_mt_probe" "$BUILD/libocrt_compat.so"
    run oq_elapsed_states           "$BUILD/oq_elapsed_states" "$BUILD/libocrt_compat.so"

    # OQ-19 drop-in matrix (self-contained: $HOME temp dirs only, venv and
    # system libs untouched).
    echo "== oq19 drop-in matrix =="
    OQ="$BUILD/oq19"; mkdir -p "$OQ/dropin"
    run oq19_baseline_official "$BUILD/oq19_mini"
    cp "$BUILD/libocrt_compat.so" "$OQ/dropin/libcudart.so.13"
    run oq19_dropin_compat "env" "LD_LIBRARY_PATH=$OQ/dropin" "$BUILD/oq19_mini"
    run oq19_preload_compat "env" "LD_PRELOAD=$BUILD/libocrt_compat.so" "$BUILD/oq19_mini"
    echo "logs: $LOGDIR"
    echo "artifacts md5: $BUILD/artifacts158.md5"
    exit $rc
fi
