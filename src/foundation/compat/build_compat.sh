#!/usr/bin/env bash
# SA-0157 (T-foundation-compat-mem): build (+ optionally run) the compat
# libcudart spike and its C-level differential tests.
#
# Out-of-tree by design: artifacts go to $OCRT_COMPAT_BUILD (WSL ext4,
# default $HOME/ocrt-compat-build) — never into the repo, never into the
# main CMake build (taskbook red line: spike stays out of the main build).
#
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/compat/build_compat.sh          # build + red-line checks
#   bash src/foundation/compat/build_compat.sh --run    # build + GPU run (logs → $BUILD/logs)
set -euo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
BUILD="${OCRT_COMPAT_BUILD:-$HOME/ocrt-compat-build}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
CC="${CC:-gcc}"
SRC="$REPO/src/foundation"
OCRT_SRC="$SRC/ocrt/ocrt_driver.c $SRC/ocrt/ocrt.c"

mkdir -p "$BUILD"
echo "== build (out-of-tree → $BUILD) =="

# 1) compat libcudart: official memory symbol names on ocrt.
#    CLEAN-ROOM BY CONSTRUCTION: compiled WITHOUT any CUDA include path —
#    signatures come from our own transcriptions (ocrt_compat.h), so a
#    missing/accidental official header dependency fails the build.
#    -fvisibility=hidden: only the OCRT_COMPAT_API-marked official surface
#    is exported; ocrt internals stay hidden inside the .so.
"$CC" -std=c11 -Wall -Wextra -O2 -fPIC -fvisibility=hidden \
    -I"$SRC/ocrt" -I"$SRC/compat" \
    -shared -o "$BUILD/libocrt_compat.so" \
    $OCRT_SRC "$SRC/compat/compat_mem.c" -ldl

# 2) OQ pre-experiment probe (OQ-9 handle identity + OQ-12 thread model +
#    sticky semantics): TEST-ONLY observer — links cudart + dlopens the
#    driver to observe official behavior on both channels.
"$CC" -std=c11 -Wall -Wextra -O2 -I"$CUDA_HOME/include" \
    "$SRC/tests/ocrt_oq_probe.c" \
    -o "$BUILD/ocrt_oq_probe" -ldl -pthread \
    -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"

# 3) compat-mem differential probe: compat .so (dlopen+dlsym, framework
#    style) vs official cudart (linked reference). TEST-ONLY observer.
"$CC" -std=c11 -Wall -Wextra -O2 -I"$CUDA_HOME/include" \
    "$SRC/tests/ocrt_compat_mem_probe.c" \
    -o "$BUILD/ocrt_compat_mem_probe" -ldl -pthread \
    -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"

echo "built OK: $BUILD/libocrt_compat.so"
echo "built OK: $BUILD/ocrt_oq_probe  $BUILD/ocrt_compat_mem_probe"

# ----------------------------------------------------------------------
# Red-line self-checks (taskbook §二). The compat layer BY DESIGN carries
# official symbol names — so the checks differ from the ocrt ones:
#   (1) no forward-layer / OPENCUDA_FORWARD references in compat sources;
#   (2) no official header includes in compat sources (clean-room: the
#       build above already proves it — no CUDA include path is given);
#   (3) compat sources never touch the dynamic loader (driver access is
#       ocrt's job alone — layering rule);
#   (4) the .so links NO CUDA library at all (no libcudart, no libcuda —
#       the driver is dlopen'd at runtime by ocrt, so it cannot appear in
#       the binary's dependency list);
#   (5) the .so exports EXACTLY the official memory surface (nothing
#       else — ocrt internals must stay hidden).
# ----------------------------------------------------------------------
echo "== red-line checks =="

# (1)+(2)+(3) source level. Two passes, because comments lie differently:
#   - raw grep for official header #includes (pattern is #include-anchored;
#     the clean-room notes in comments cannot match it);
#   - COMMENT-STRIPPED (gcc -E) grep for forward refs and dl* calls —
#     foundation.md pitfall ③: a comment containing "dlsym (" would trip a
#     raw grep; only real code counts.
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

# (4) binary level: no CUDA library in the compat .so's dependencies
if ldd "$BUILD/libocrt_compat.so" | grep -iE 'libcuda|cudart'; then
    echo "RED-LINE VIOLATION: libocrt_compat.so links a CUDA library" >&2
    exit 2
fi
if readelf -d "$BUILD/libocrt_compat.so" | grep -iE 'NEEDED.*(libcuda|cudart)'; then
    echo "RED-LINE VIOLATION: DT_NEEDED on a CUDA library" >&2
    exit 2
fi

# (5) exported surface == exactly the 9 official names
EXPORTED="$(nm -D --defined-only "$BUILD/libocrt_compat.so" | awk '$2=="T"{print $3}' | sed 's/@.*//' | sort)"
EXPECTED="$(printf '%s\n' cudaMalloc cudaFree cudaMemcpy cudaMemcpyAsync cudaMemset cudaMemsetAsync cudaMemGetInfo cudaGetLastError cudaPeekAtLastError | sort)"
if [[ "$EXPORTED" != "$EXPECTED" ]]; then
    echo "RED-LINE VIOLATION: exported surface differs from the official memory set:" >&2
    diff <(echo "$EXPECTED") <(echo "$EXPORTED") >&2 || true
    exit 2
fi

echo "red-line checks: PASS"
echo "  (1) no forward/OPENCUDA_FORWARD refs; (2) no official header includes"
echo "      (built without CUDA include path); (3) no dl* calls in compat;"
echo "  (4) .so links no CUDA lib (ldd+readelf clean); (5) exports exactly:"
echo "      $(echo "$EXPORTED" | tr '\n' ' ')"

md5sum "$BUILD/libocrt_compat.so" "$BUILD/ocrt_oq_probe" "$BUILD/ocrt_compat_mem_probe" \
    | tee "$BUILD/artifacts.md5"

if [[ "${1:-}" == "--run" ]]; then
    LOGDIR="$BUILD/logs/$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$LOGDIR"
    echo "== nvidia-smi (confirm GPU idle before running) =="
    nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv | tee "$LOGDIR/nvidia-smi.csv"
    echo
    rc=0
    echo "== ocrt_oq_probe (OQ-9 / OQ-12 / sticky pre-experiments) =="
    "$BUILD/ocrt_oq_probe" 2>&1 | tee "$LOGDIR/oq_probe.log" || rc=1
    echo
    echo "== ocrt_compat_mem_probe (compat .so vs official cudart) =="
    "$BUILD/ocrt_compat_mem_probe" "$BUILD/libocrt_compat.so" 2>&1 \
        | tee "$LOGDIR/compat_mem_probe.log" || rc=1
    echo
    echo "logs: $LOGDIR"
    echo "artifacts md5: $BUILD/artifacts.md5"
    exit $rc
fi
