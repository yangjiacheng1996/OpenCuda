#!/usr/bin/env bash
# SA-0163 (T-foundation-cublas-gemm-independence): build (+ optionally run)
# the compat cublas pair — the FIRST independent cublas surface on the
# foundation (decision-3 greenfield: inherited clean-room GEMM kernels +
# fresh host wiring on ocrt; NO forward layer, NO official cublas coupling).
#
# Artifacts (out-of-tree → $SA0163_BUILD, default $HOME/ocrt-cublas163-build):
#   libcublas.so.13     soname+version node libcublas.so.13 (17 exports)
#   libcublasLt.so.13   soname+version node libcublasLt.so.13 (22 exports)
# Both compile the ocrt sources directly (SA-0158 libcudart-build precedent)
# — the driver is ocrt's only NVIDIA dependency. libtorch_cuda DT_NEEDEDs
# BOTH sonames (forensics F1), so the LD_PRELOAD pair dedups both and the
# official wheel cublas family is never loaded (A1).
#
# Kernel assets (inherited READ-ONLY, recompiled sm_89 → cubin → embedded):
#   src/kernels/gemm_kernel.cu      (gemm_sgemm_fp32 — Kahan fp32)
#   src/kernels/gemm_half_kernel.cu (gemm_f16/bf16_f32acc WMMA + gemv row/col)
#   + ONE own new kernel: cublas163_bias_kernel.cu (fp32 bias broadcast add;
#     the fp32 kernel carries no bias param — fp16/bf16 use native bias).
#   + SA-0167 own new batched kernels: cublas163_batched_kernel.cu (OQ-39
#     single strided-batched launch — grid.z = batchCount; derived from our
#     own clean-room GEMM designs; src/kernels/ untouched).
#
# Usage (inside WSL Ubuntu-24.04):
#   bash src/foundation/compat/cublas/build_compat163_cublas.sh          # build + red-line
#   bash src/foundation/compat/cublas/build_compat163_cublas.sh --run    # + GPU battery
set -euo pipefail

REPO="${OCRT_REPO:-/mnt/d/workspace/github/OpenCuda}"
BUILD="${SA0163_BUILD:-$HOME/ocrt-cublas163-build}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
CC="${CC:-gcc}"
NVCC="$CUDA_HOME/bin/nvcc"
VENV_PY="${TORCH_E2E_PY:-$HOME/opencuda-venv-manual/bin/python}"
SRC="$REPO/src/foundation"
CB="$SRC/compat/cublas"
TESTS="$SRC/tests"
OCRT_SRC="$SRC/ocrt/ocrt_driver.c $SRC/ocrt/ocrt.c"
COMPAT_SRC="$CB/cublas163_core.c"
CUDART_COMPAT="${OCRT_COMPAT_SO:-$HOME/ocrt-compat-build/libocrt_compat.so}"

mkdir -p "$BUILD/kernels163"
echo "== build (out-of-tree → $BUILD) =="

# 1) kernels → cubin (sm_<cap>; inherited sources are READ-ONLY — nvcc
#    writes only to $BUILD). Include paths: the half kernel's header chain
#    includes "kernels/gemm_launcher.h" → -I$REPO/src.
ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '.' | tr -d ' ')"
echo "arch: $ARCH"
"$NVCC" -cubin -arch="$ARCH" -I"$REPO/src" -I"$REPO/src/kernels" \
    "$REPO/src/kernels/gemm_kernel.cu" \
    -o "$BUILD/kernels163/gemm163_fp32.cubin"
"$NVCC" -cubin -arch="$ARCH" -I"$REPO/src" -I"$REPO/src/kernels" \
    "$REPO/src/kernels/gemm_half_kernel.cu" \
    -o "$BUILD/kernels163/gemm163_half.cubin"
"$NVCC" -cubin -arch="$ARCH" "$CB/cublas163_bias_kernel.cu" \
    -o "$BUILD/kernels163/gemm163_bias.cubin"
# SA-0167: batched kernels (OQ-39 single strided-batched launch; OWN new
# kernels derived from our own clean-room GEMM designs — src/kernels/
# untouched). nvcc builtin headers (cuda_fp16/cuda_bf16/mma) = toolchain
# language headers, same class as the inherited gemm_half_kernel.cu.
"$NVCC" -cubin -arch="$ARCH" "$CB/cublas163_batched_kernel.cu" \
    -o "$BUILD/kernels163/gemm163_batched.cubin"
# SA-0170: pipelined kernels (device GEMM efficiency — cp.async 2-stage,
# OWN independent design derived from our own clean-room GEMM assets;
# src/kernels/ untouched; nvcc builtin headers = same toolchain class).
"$NVCC" -cubin -arch="$ARCH" "$CB/cublas163_pipe_kernel.cu" \
    -o "$BUILD/kernels163/gemm163_pipe.cubin"
# SA-0174: trsm kernels (OWN clean-room fp32 triangular solve — textbook
# substitution from the public BLAS/LAPACK trsm spec; the cublasStrsmBatched/
# v2 stub->real promotion.  src/kernels/ untouched; the kernel has NO #include
# at all (no official headers possible). nvcc builtin runtime only.)
"$NVCC" -cubin -arch="$ARCH" "$CB/cublas174_trsm_kernel.cu" \
    -o "$BUILD/kernels163/gemm174_trsm.cubin"

# 2) cubin → relocatable objects. objcopy derives the embedded symbols from
#    the INPUT FILE NAME — run it INSIDE the kernels dir (relative basename)
#    so the symbols are the deterministic _binary_gemm163_<name>_cubin_*
#    (an absolute path leaks the whole path into the symbol names — measured,
#    recorded as a pitfall).
for f in fp32 half bias batched pipe; do
    ( cd "$BUILD/kernels163" && \
      objcopy -I binary -O elf64-x86-64 -B i386:x86-64 \
          "gemm163_$f.cubin" "gemm163_$f.o" )
done
# SA-0174 trsm cubin (distinct gemm174_ prefix — separate objcopy; the symbol
# name derives from the input basename, so _binary_gemm174_trsm_cubin_*).
( cd "$BUILD/kernels163" && \
  objcopy -I binary -O elf64-x86-64 -B i386:x86-64 \
      "gemm174_trsm.cubin" "gemm174_trsm.o" )

# 3) the two .so's (CLEAN-ROOM BY CONSTRUCTION: no CUDA include path;
#    ocrt compiled in; the version script's `local: *` confines the surface).
#    NOTE: NO -fvisibility=hidden here — hidden visibility BEATS the version
#    script's global: list (measured: symbols stay unexported); the SA-0162
#    libcudart build pairs hidden with per-symbol visibility("default")
#    attributes — this build relies on the map alone (red-line check 5
#    enforces the exact surface at the linker level either way).
OBJ="$BUILD/kernels163/gemm163_fp32.o $BUILD/kernels163/gemm163_half.o $BUILD/kernels163/gemm163_bias.o $BUILD/kernels163/gemm163_batched.o $BUILD/kernels163/gemm163_pipe.o"
# SA-0174: the trsm cubin is referenced ONLY by cublas174_trsm.c (compiled
# into libcublas, NOT libcublasLt) — kept OUT of the shared $OBJ so
# libcublasLt stays byte-identical (minimal deviation; Lt has no trsm code).
TRSM_OBJ="$BUILD/kernels163/gemm174_trsm.o"
"$CC" -std=gnu11 -Wall -Wextra -O2 -fPIC \
    -I"$SRC/ocrt" -I"$CB" \
    -shared -o "$BUILD/libcublas.so.13" \
    $OCRT_SRC $COMPAT_SRC "$CB/cublas163_classic.c" "$CB/cublas163_stubs.c" \
    "$CB/cublas174_gap.c" "$CB/cublas174_trsm.c" $OBJ $TRSM_OBJ \
    -Wl,-soname,libcublas.so.13 -Wl,-z,noexecstack \
    -Wl,--version-script="$CB/libcublas163.map" -ldl -pthread

"$CC" -std=gnu11 -Wall -Wextra -O2 -fPIC \
    -I"$SRC/ocrt" -I"$CB" \
    -shared -o "$BUILD/libcublasLt.so.13" \
    $OCRT_SRC $COMPAT_SRC "$CB/cublas163_lt.c" $OBJ \
    -Wl,-soname,libcublasLt.so.13 -Wl,-z,noexecstack \
    -Wl,--version-script="$CB/libcublasLt163.map" -ldl -pthread

echo "built OK: $BUILD/libcublas.so.13 + $BUILD/libcublasLt.so.13"

# ----------------------------------------------------------------------
# Red-line self-checks (taskbook SA-0163 §二; SA-0162 battery adapted)
# ----------------------------------------------------------------------
echo "== red-line checks =="

for f in "$CB"/*.c "$CB"/*.h; do
    if grep -nE '#\s*include\s*[<"](cuda|driver_types|cuda_runtime|cublas_api|cublasLt|library_types)' "$f"; then
        echo "RED-LINE VIOLATION: $f includes an official header" >&2
        exit 2
    fi
    if "$CC" -E -I"$SRC/ocrt" -I"$CB" "$f" 2>/dev/null \
        | grep -nE 'OPENCUDA_FORWARD|src/forward|\b(dlopen|dlsym|dlclose)\s*\('; then
        echo "RED-LINE VIOLATION: $f references forward layer or touches the dynamic loader" >&2
        exit 2
    fi
done
# the .cu bias kernel: own design, no official headers beyond nvcc builtin
if grep -nE '#\s*include\s*[<"](cuda|driver_types|cublas)' "$CB/cublas163_bias_kernel.cu"; then
    echo "RED-LINE VIOLATION: bias kernel includes an official header" >&2
    exit 2
fi
# SA-0167 batched kernel: own design derived from OUR OWN clean-room GEMM
# assets (NOT from any NVIDIA implementation). nvcc builtin headers
# (cuda_fp16.h / cuda_bf16.h / mma.h) = toolchain language headers — the
# same class the inherited gemm_half_kernel.cu uses (SA-0094/SA-0163
# precedent); official cublas / cudart / driver headers remain forbidden.
if grep -nE '#\s*include\s*[<"](cublas|driver_types|cuda_runtime)' "$CB/cublas163_batched_kernel.cu"; then
    echo "RED-LINE VIOLATION: batched kernel includes an official header" >&2
    exit 2
fi
# SA-0170 pipe kernel: own design derived from OUR OWN clean-room GEMM
# assets (NOT from any NVIDIA implementation); cp.async = public PTX ISA
# (public documentation). nvcc builtin headers (cuda_fp16.h / cuda_bf16.h /
# mma.h) = toolchain language headers (same class as inherited); official
# cublas / cudart / driver headers remain forbidden.
if grep -nE '#\s*include\s*[<"](cublas|driver_types|cuda_runtime)' "$CB/cublas163_pipe_kernel.cu"; then
    echo "RED-LINE VIOLATION: pipe kernel includes an official header" >&2
    exit 2
fi
# SA-0174 trsm kernel: OWN design (textbook substitution from the public
# BLAS/LAPACK trsm specification — not from any NVIDIA implementation).  It
# carries NO #include at all (pure CUDA C + nvcc-builtin size_t), so the
# strictest form applies: any #include is a violation.
if grep -nE '#\s*include' "$CB/cublas174_trsm_kernel.cu"; then
    echo "RED-LINE VIOLATION: trsm kernel has an #include (expected none)" >&2
    exit 2
fi

for so in "$BUILD/libcublas.so.13" "$BUILD/libcublasLt.so.13"; do
    if ldd "$so" | grep -iE 'libcuda|cudart|cublas'; then
        echo "RED-LINE VIOLATION: $so links a CUDA library" >&2
        exit 2
    fi
    if readelf -d "$so" | grep -iE 'NEEDED.*(libcuda|cudart|cublas)'; then
        echo "RED-LINE VIOLATION: $so DT_NEEDED on a CUDA library" >&2
        exit 2
    fi
done

# exact export surface (map = contract)
check_surface() { # $1=so $2=map $3=nodename
    local so="$1" map="$2" node="$3"
    local expected exported
    expected="$(awk -v node="$node" '
        $0 == node " {" {ing=1; next}
        ing && /global:/ {ing=2; next}
        ing && /local:/ {ing=0}
        ing==2 && /\/\*|\*\// {next}
        ing==2 && /;/ {gsub(/;/,""); gsub(/[ \t]/,""); if (length($0)) print}' "$map" | sort)"
    exported="$(nm -D --defined-only "$so" | awk '$2=="T"{print $3}' | sed 's/@.*//' | sort)"
    if [[ "$exported" != "$expected" ]]; then
        echo "RED-LINE VIOLATION: $so export surface != $map:" >&2
        diff <(echo "$exported") <(echo "$expected") >&2 || true
        exit 2
    fi
    if ! readelf -d "$so" | grep -q "SONAME.*$node"; then
        echo "RED-LINE VIOLATION: $so soname $node missing" >&2
        exit 2
    fi
    if ! readelf -V "$so" | grep -q "Name: $node"; then
        echo "RED-LINE VIOLATION: $so version node $node missing" >&2
        exit 2
    fi
    echo "$exported" | wc -l
}
N1="$(check_surface "$BUILD/libcublas.so.13" "$CB/libcublas163.map" "libcublas.so.13")"
N2="$(check_surface "$BUILD/libcublasLt.so.13" "$CB/libcublasLt163.map" "libcublasLt.so.13")"

if "$CC" -E -I"$SRC/ocrt" "$SRC/ocrt/ocrt.c" "$SRC/ocrt/ocrt_driver.c" \
    | grep -nE 'OPENCUDA_FORWARD|src/forward|libcudart'; then
    echo "RED-LINE VIOLATION: ocrt references cudart/forward" >&2
    exit 2
fi

echo "red-line checks: PASS"
echo "  (1)-(3) source-level clean (no forward/official-header/dl* in compat/cublas);"
echo "  (4) neither .so links/NEEDs any CUDA library;"
echo "  (5) exports exactly $N1 (libcublas.so.13) + $N2 (libcublasLt.so.13)"
echo "      under matching sonames + version nodes;"
echo "  (6) ocrt clean."

md5sum "$BUILD/libcublas.so.13" "$BUILD/libcublasLt.so.13" \
    "$BUILD/kernels163/"*.cubin \
    | tee "$BUILD/artifacts163.md5"

# ----------------------------------------------------------------------
if [[ "${1:-}" == "--run" ]]; then
    LOGDIR="$BUILD/logs/$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$LOGDIR"
    echo "== nvidia-smi (confirm GPU idle before running) =="
    nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv | tee "$LOGDIR/nvidia-smi.csv"
    echo
    rc=0

    DIFF="$TESTS/sa0163_gemm_diff.py"

    # ---- A: official control (no preload)
    echo "== A: sa0163_gemm_diff.py — OFFICIAL (no preload) =="
    ( "$VENV_PY" "$DIFF" > "$LOGDIR/diff_A_official.log" 2>&1 ) || { rc=1; echo "** A FAILED **"; }
    tail -1 "$LOGDIR/diff_A_official.log"

    # ---- B: compat cublas pair ONLY (cudart stays official — isolates the
    #      cublas layer)
    echo "== B: sa0163_gemm_diff.py — compat cublas pair only =="
    ( LD_PRELOAD="$BUILD/libcublas.so.13 $BUILD/libcublasLt.so.13" \
        "$VENV_PY" "$DIFF" > "$LOGDIR/diff_B_cublas.log" 2>&1 ) || { rc=1; echo "** B FAILED **"; }
    tail -1 "$LOGDIR/diff_B_cublas.log"

    # ---- C: FULL stack (compat cudart + compat cublas pair)
    echo "== C: sa0163_gemm_diff.py — FULL compat stack =="
    ( LD_PRELOAD="$CUDART_COMPAT $BUILD/libcublas.so.13 $BUILD/libcublasLt.so.13" \
        "$VENV_PY" "$DIFF" > "$LOGDIR/diff_C_full.log" 2>&1 ) || { rc=1; echo "** C FAILED **"; }
    tail -1 "$LOGDIR/diff_C_full.log"

    # ---- equivalence verdict (SA-0161 criteria, pitfall 1: the criterion
    #      is "compat vs official DIFFERENCE" with per-precision-class
    #      tolerance — NOT byte/string equality. Byte-identity is reported
    #      as a bonus metric: our kernels' accumulation order (Kahan fp32 /
    #      WMMA fp32-acc) legitimately differs from the official's own
    #      order on some shapes → last-bit differences WITHIN tolerance.)
    echo
    echo "== equivalence: digest identity (bonus) + tolerance layer (gate) =="
    extract() { grep -o 'DIGEST [A-Za-z0-9_]* [0-9a-f]*' "$1" | sort; }
    extract "$LOGDIR/diff_A_official.log" > "$LOGDIR/digest_A.txt"
    extract "$LOGDIR/diff_B_cublas.log"   > "$LOGDIR/digest_B.txt"
    extract "$LOGDIR/diff_C_full.log"     > "$LOGDIR/digest_C.txt"
    same_AB="$(comm -12 "$LOGDIR/digest_A.txt" "$LOGDIR/digest_B.txt" | wc -l)"
    same_AC="$(comm -12 "$LOGDIR/digest_A.txt" "$LOGDIR/digest_C.txt" | wc -l)"
    total_d="$(wc -l < "$LOGDIR/digest_A.txt")"
    echo "byte-identical subset: A==B $same_AB/$total_d, A==C $same_AC/$total_d"
    echo "  (the remainder differ in accumulation ORDER — Kahan/WMMA vs"
    echo "   official's own order — judged by the tolerance layer below)"
    diff "$LOGDIR/digest_A.txt" "$LOGDIR/digest_B.txt" > "$LOGDIR/digest_AB.diff" 2>&1 || true
    diff "$LOGDIR/digest_A.txt" "$LOGDIR/digest_C.txt" > "$LOGDIR/digest_AC.diff" 2>&1 || true

    # tolerance layer (the GATE): every check must PASS on BOTH sides
    # (each check asserts its precision-class tolerance vs a CPU fp32
    # reference — pitfall 7 data-verified). rel_err magnitudes side by
    # side = informational table.
    pass_count() { grep -c '\] OK' "$1"; }
    pa="$(pass_count "$LOGDIR/diff_A_official.log")"
    pb="$(pass_count "$LOGDIR/diff_B_cublas.log")"
    pc="$(pass_count "$LOGDIR/diff_C_full.log")"
    echo "PASS counts: A=$pa B=$pb C=$pc (of $total_d)"
    if [[ "$pa" == "$total_d" && "$pb" == "$total_d" && "$pc" == "$total_d" ]]; then
        echo "TOLERANCE LAYER: all checks within precision-class tolerance"
        echo "  on BOTH sides → compat ≡ official (within tolerance)"
        paste <(grep -o 'rel=[0-9.e+-]*' "$LOGDIR/diff_A_official.log") \
              <(grep -o 'rel=[0-9.e+-]*' "$LOGDIR/diff_B_cublas.log") \
              <(grep -o 'rel=[0-9.e+-]*' "$LOGDIR/diff_C_full.log") \
              > "$LOGDIR/rel_table.txt" 2>/dev/null || true
        echo "rel_err table (A | B | C, per check order):"
        head -40 "$LOGDIR/rel_table.txt" 2>/dev/null || true
    else
        echo "TOLERANCE LAYER: FAIL (a check failed on some side)"
        rc=1
    fi

    # ---- A1: official cublas family ZERO-LOADED (maps-based, strongest)
    echo
    echo "== A1: /proc/self/maps provenance under FULL compat =="
    cat > "$LOGDIR/a1_maps_probe.py" <<'EOF'
import torch
x = torch.randn(64, 64, device="cuda")
y = x @ x
torch.cuda.synchronize()
maps = open("/proc/self/maps").read()
paths = sorted({l.split()[-1] for l in maps.splitlines()
                if "libcublas" in l or "libocrt" in l})
print("LIBS-MAPPED:")
for p in paths:
    print("  ", p)
official = [p for p in paths if "nvidia/cu13/lib/libcublas" in p]
print("A1-OFFICIAL-CUBLAS-LOADED:", bool(official))
raise SystemExit(1 if official else 0)
EOF
    ( LD_PRELOAD="$CUDART_COMPAT $BUILD/libcublas.so.13 $BUILD/libcublasLt.so.13" \
        "$VENV_PY" "$LOGDIR/a1_maps_probe.py" > "$LOGDIR/a1_maps.log" 2>&1 ) \
        || { rc=1; echo "** A1 FAILED (official cublas loaded?) **"; }
    cat "$LOGDIR/a1_maps.log"

    # ---- A1 (taskbook wording): LD_DEBUG=libs — the official cublas wheel
    #      paths must not appear in the loader log (soname dedup proof)
    echo
    echo "== A1 (LD_DEBUG=libs): official cublas paths in loader log? =="
    ( LD_PRELOAD="$CUDART_COMPAT $BUILD/libcublas.so.13 $BUILD/libcublasLt.so.13" \
        LD_DEBUG=libs "$VENV_PY" "$LOGDIR/a1_maps_probe.py" \
        > "$LOGDIR/a1_lddebug.log" 2>&1 ) || true
    if grep -q 'nvidia/cu13/lib/libcublas' "$LOGDIR/a1_lddebug.log"; then
        echo "** A1-LDDEBUG FAILED: official cublas path in LD_DEBUG log **"
        grep 'nvidia/cu13/lib/libcublas' "$LOGDIR/a1_lddebug.log" | head -5
        rc=1
    else
        echo "A1-LDDEBUG EVIDENCE: no official cublas path in LD_DEBUG log"
        echo "  (soname dedup confirmed — our pair satisfies both NEEDED)"
        grep -E 'libocrt_cublas|libcublas.*=>|calling init.*cublas' \
            "$LOGDIR/a1_lddebug.log" | head -6 || true
    fi

    # ---- SA-0161 Stage 1/1b re-run (their scripts AS-IS; must stay
    #      IDENTICAL — recorded finding: those probes are CPU-bound)
    echo
    echo "== SA-0161 stage1/stage1b re-run under FULL compat =="
    run_both() { # <tag> <script.py>
        local tag="$1" script="$2"
        ( "$VENV_PY" "$TESTS/$script" > "$LOGDIR/${tag}_official.log" 2>&1 )
        local rco=$?
        ( LD_PRELOAD="$CUDART_COMPAT $BUILD/libcublas.so.13 $BUILD/libcublasLt.so.13" \
            "$VENV_PY" "$TESTS/$script" > "$LOGDIR/${tag}_compat.log" 2>&1 )
        local rcc=$?
        echo "   $tag: rc_official=$rco rc_compat=$rcc"
        if diff "$LOGDIR/${tag}_official.log" "$LOGDIR/${tag}_compat.log" \
            > "$LOGDIR/${tag}_diff.txt" 2>&1; then
            echo "   $tag DIFF: IDENTICAL" | tee -a "$LOGDIR/${tag}_diff.txt"
        else
            echo "   $tag DIFF: DIVERGENCE (see ${tag}_diff.txt)"
            rc=1
        fi
    }
    run_both s163_repro_s1 sa0161_stage1_gemm.py
    run_both s163_repro_s1b sa0161_stage1b_llm_shapes.py

    echo
    echo "== SUMMARY =="
    echo "logs: $LOGDIR"
    echo "artifacts md5: $BUILD/artifacts163.md5"
    exit $rc
fi
