#!/usr/bin/env bash
#
# OpenCuda · E3 · cuDNN backend 边界行为实测采集（SA-0026）
#
# 干什么
# ------
# 编译并运行 tools/cudnn_profile/edge_cases.c —— **不挂任何拦截器**，
# 直接调官方 cuDNN，逐条触发边界输入，把返回的状态码落成 JSON。
#
# 环境变量
# --------
#   OPENCUDA_VENV    venv 路径（默认 $HOME/opencuda-venv）
#   OPENCUDA_OUT_DIR 输出目录（默认 <repo>/docs/cudnn_profile）
#
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV="${OPENCUDA_VENV:-${HOME}/opencuda-venv}"
OUT_DIR="${OPENCUDA_OUT_DIR:-${ROOT}/docs/cudnn_profile}"
BUILD_DIR="${OPENCUDA_BUILD_DIR:-${TMPDIR:-/tmp}/opencuda-cudnn-profile}"
SYS_CUDA_INC="${OPENCUDA_CUDA_INCLUDE:-/usr/local/cuda-13.0/targets/x86_64-linux/include}"

PY="${VENV}/bin/python"
[ -x "$PY" ] || { echo "[FAIL] 找不到 venv 里的 python: $PY" >&2; exit 1; }
mkdir -p "$OUT_DIR" "$BUILD_DIR"

SP="$("$PY" -c 'import site,sysconfig; ps=site.getsitepackages() or []; pl=sysconfig.get_paths().get("purelib"); print((ps+[pl])[0])')"
CUDNN_INC="$(ls -d "${SP}"/nvidia/cudnn/include 2>/dev/null | head -1)"
CUDNN_LIB="$(ls -d "${SP}"/nvidia/cudnn/lib 2>/dev/null | head -1)"
[ -n "$CUDNN_INC" ] && [ -n "$CUDNN_LIB" ] || { echo "[FAIL] venv 里没有 cuDNN" >&2; exit 1; }

BIN="${BUILD_DIR}/cudnn_edge_cases"
gcc -std=c11 -O2 -w \
    -I"${CUDNN_INC}" -I"${SYS_CUDA_INC}" \
    -o "$BIN" "${ROOT}/tools/cudnn_profile/edge_cases.c" \
    -L"${CUDNN_LIB}" -l:libcudnn.so.9 -Wl,-rpath,"${CUDNN_LIB}" || {
        echo "[FAIL] edge_cases 编译失败" >&2; exit 1; }

echo "[INFO] 运行边界行为实测（无拦截器）"
LD_LIBRARY_PATH="${CUDNN_LIB}:${LD_LIBRARY_PATH:-}" \
    "$BIN" "${OUT_DIR}/edge-cases.json" > "${BUILD_DIR}/edge_cases.log" 2>&1 || {
        echo "[FAIL] edge_cases 运行失败，详见 ${BUILD_DIR}/edge_cases.log" >&2
        tail -20 "${BUILD_DIR}/edge_cases.log" >&2; exit 1; }

python3 -c "import json,sys; json.load(open(sys.argv[1], encoding='utf-8')); print('[ OK ] edge-cases.json 合法')" \
    "${OUT_DIR}/edge-cases.json" || { echo "[FAIL] edge-cases.json 非法" >&2; exit 1; }
cat "${BUILD_DIR}/edge_cases.log"
echo "[ OK ] 产出: ${OUT_DIR}/edge-cases.json"
