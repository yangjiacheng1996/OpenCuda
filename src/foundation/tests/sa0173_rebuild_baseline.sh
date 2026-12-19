#!/usr/bin/env bash
# SA-0173 — rebuild both compat layers (baseline) + record artifact md5.
set -uo pipefail
REPO=/mnt/d/workspace/github/OpenCuda
LOGDIR="$HOME/sa0173-work/rebuild-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOGDIR"
echo "== pre-build md5 (current artifacts) =="
md5sum "$HOME/ocrt-compat-build/libocrt_compat.so" \
       "$HOME/ocrt-cublas163-build/libcublas.so.13" \
       "$HOME/ocrt-cublas163-build/libcublasLt.so.13" \
       "$HOME/ocrt-cublas163-build/kernels163/"*.cubin 2>/dev/null | tee "$LOGDIR/md5_pre.txt"
echo
echo "== build compat162 (cudart) =="
bash "$REPO/src/foundation/compat/build_compat162.sh" > "$LOGDIR/build162.log" 2>&1
rc1=$?
tail -5 "$LOGDIR/build162.log"
echo "rc162=$rc1"
echo
echo "== build compat163 cublas =="
bash "$REPO/src/foundation/compat/cublas/build_compat163_cublas.sh" > "$LOGDIR/build163.log" 2>&1
rc2=$?
tail -8 "$LOGDIR/build163.log"
echo "rc163=$rc2"
echo
echo "== post-build md5 =="
md5sum "$HOME/ocrt-compat-build/libocrt_compat.so" \
       "$HOME/ocrt-cublas163-build/libcublas.so.13" \
       "$HOME/ocrt-cublas163-build/libcublasLt.so.13" \
       "$HOME/ocrt-cublas163-build/kernels163/"*.cubin 2>/dev/null | tee "$LOGDIR/md5_post.txt"
echo
echo "== SA-0172 recorded values (device-gemm-deepopt.md §3: libcudart 01d2ccba / libcublas 0ea54c9b / libcublasLt 37967259 / pipe cubin df4ba572) =="
echo "SA0173-REBUILD-DONE rc1=$rc1 rc2=$rc2 logdir=$LOGDIR"
