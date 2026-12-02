#!/usr/bin/env bash
#
# OpenCuda · E3 · cuDNN backend 画像采集（SA-0026 / E9-cudnn-graph-profile）
#
# 干什么
# ------
# 把 **只记录、不改行为** 的 cuDNN backend 探针（probe_cudnn_backend.c）挂到
# 三大框架的模型运行器上，采一份「框架到底怎么用 cuDNN backend API」的画像：
#   描述符类型 / 属性 id / 属性类型 / 元素个数 / 调用顺序 / 图的形状。
#
# 与 tools/callgraph/collect.sh 的关系
# -----------------------------------
#   * 采集**模型**完全复用（同一批 model_runner{,_tf,_jax}.py）；
#   * 但**拦截器不同**：调用图那边只要「符号级计数」，这边要「参数级画像」；
#     两个拦截器都导出 cudnnBackend* 符号 → **不能同时 LD_PRELOAD**，
#     所以本脚本**单独**跑，不与调用图采集叠加。
#
# 环境变量
# --------
#   OPENCUDA_MODEL      模型标识（默认 resnet50）
#   OPENCUDA_FRAMEWORK  pytorch / tensorflow / jax（默认 pytorch）
#   OPENCUDA_VENV       venv 路径（默认 $HOME/opencuda-venv）
#   OPENCUDA_OUT_DIR    原始画像 JSON 输出目录（默认 <repo>/docs/cudnn_profile/raw）
#   OPENCUDA_BUILD_DIR  中间产物（默认 /tmp/opencuda-cudnn-profile，必须在本地 ext4）
#
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

MODEL="${OPENCUDA_MODEL:-resnet50}"
FRAMEWORK="${OPENCUDA_FRAMEWORK:-pytorch}"
VENV="${OPENCUDA_VENV:-${HOME}/opencuda-venv}"
OUT_DIR="${OPENCUDA_OUT_DIR:-${ROOT}/docs/cudnn_profile/raw}"
BUILD_DIR="${OPENCUDA_BUILD_DIR:-${TMPDIR:-/tmp}/opencuda-cudnn-profile}"
# 系统 CUDA 头文件（cuDNN 的 cudnn_graph.h 要 cuda_runtime_api.h；
# venv 的 wheel 里 **没有 crt/** 子目录 → 必须用系统 CUDA 的头文件补齐）
SYS_CUDA_INC="${OPENCUDA_CUDA_INCLUDE:-/usr/local/cuda-13.0/targets/x86_64-linux/include}"

STEM="${MODEL}-${FRAMEWORK}"

if [ -t 1 ]; then
    C_INFO=$'\033[1;36m'; C_OK=$'\033[1;32m'; C_WARN=$'\033[1;33m'
    C_ERR=$'\033[1;31m'; C_OFF=$'\033[0m'
else
    C_INFO=""; C_OK=""; C_WARN=""; C_ERR=""; C_OFF=""
fi
info() { printf '%s[INFO]%s %s\n' "$C_INFO" "$C_OFF" "$*"; }
ok()   { printf '%s[ OK ]%s %s\n' "$C_OK"   "$C_OFF" "$*"; }
warn() { printf '%s[ WARN]%s %s\n' "$C_WARN" "$C_OFF" "$*"; }
err()  { printf '%s[FAIL]%s %s\n' "$C_ERR"  "$C_OFF" "$*" >&2; }
die()  { err "$*"; exit 1; }

case "${FRAMEWORK}" in
    pytorch)    RUNNER="model_runner.py" ;;
    tensorflow) RUNNER="model_runner_tf.py" ;;
    jax)        RUNNER="model_runner_jax.py" ;;
    *) die "未知的框架: ${FRAMEWORK}（可用: pytorch / tensorflow / jax）" ;;
esac

PY="${VENV}/bin/python"
[ -x "$PY" ] || die "找不到 venv 里的 python: $PY（用 OPENCUDA_VENV 指定）"

mkdir -p "$OUT_DIR" || die "无法创建输出目录: $OUT_DIR"
mkdir -p "$BUILD_DIR" || die "无法创建构建目录: $BUILD_DIR"
WORK="${BUILD_DIR}/${STEM}"
rm -rf "$WORK"; mkdir -p "$WORK" || die "无法创建工作目录: $WORK"

info "模型       : ${MODEL}（框架 ${FRAMEWORK}）"
info "运行器     : tools/callgraph/${RUNNER}"
info "venv       : ${VENV}"
info "输出目录   : ${OUT_DIR}"
info "中间产物   : ${WORK}（ext4 本地盘）"

# ── 步骤 1：编译探针 ────────────────────────────────────────────────────────
info "步骤 1/3 · 编译 cuDNN backend 探针"

SP="$("$PY" -c 'import site,sysconfig; ps=site.getsitepackages() or []; pl=sysconfig.get_paths().get("purelib"); print((ps+[pl])[0])')" \
    || die "取 site-packages 失败"

CUDNN_INC="$(ls -d "${SP}"/nvidia/cudnn/include 2>/dev/null | head -1)"
[ -n "$CUDNN_INC" ] || die "venv 里没有 nvidia/cudnn/include（cuDNN 头文件）"
CUDNN_LIB="$(ls -d "${SP}"/nvidia/cudnn/lib 2>/dev/null | head -1)"
[ -n "$CUDNN_LIB" ] || die "venv 里没有 nvidia/cudnn/lib（cuDNN 库）"
[ -f "${SYS_CUDA_INC}/cuda_runtime_api.h" ] || die "系统 CUDA 头文件缺失: ${SYS_CUDA_INC}"

# 候选 soname：**壳库在前**（官方公开入口），子库在后（官方运行时 dlopen 的实现库）
SONAMES="$(cd "$CUDNN_LIB" && ls libcudnn*.so.9 2>/dev/null | paste -sd';' -)"
[ -n "$SONAMES" ] || die "在 ${CUDNN_LIB} 里找不到 libcudnn*.so.9"
info "cuDNN 库   : ${CUDNN_LIB}"
info "候选 soname: ${SONAMES}"

gcc -std=c11 -O2 -fPIC -shared -w \
    -DCUDNN_LIB_DIR="\"${CUDNN_LIB}\"" \
    -DCUDNN_SONAMES="\"${SONAMES}\"" \
    -I"${CUDNN_INC}" -I"${SYS_CUDA_INC}" \
    -o "${WORK}/libopencuda_cudnn_probe.so" \
    "${ROOT}/tools/cudnn_profile/probe_cudnn_backend.c" \
    -ldl -lpthread 2> "${WORK}/compile.log" || {
        err "探针编译失败，详见 ${WORK}/compile.log"; tail -20 "${WORK}/compile.log" >&2; exit 1; }

# 探针绝不能自己链接 CUDA/cuDNN 库（否则会引入第二份实例）
if readelf -d "${WORK}/libopencuda_cudnn_probe.so" | grep -qE 'NEEDED.*(libcudart|libcudnn|libcuda)'; then
    die "探针错误地链接了 CUDA/cuDNN 库 —— 会污染官方基线环境"
fi
ok "探针就绪: ${WORK}/libopencuda_cudnn_probe.so"

# ── 步骤 2：跑模型（探针生效）──────────────────────────────────────────────
info "步骤 2/3 · 跑模型并采集 cuDNN backend 画像"
cp "${ROOT}/tools/callgraph/${RUNNER}" "${WORK}/" || die "复制运行器失败"
cp "${ROOT}/tools/callgraph/model_runner.py" "${WORK}/" || die "复制运行器失败"

# ⚠️ LD_PRELOAD **只给 python 进程**，不要 export 给整个脚本 ——
#    否则脚本自己（bash）退出时也会触发探针的 destructor，把 JSON 覆盖成空。
# ⚠️ OPENCUDA_CALLGRAPH_OUT 同理，只给 python。
LD_PRELOAD="${WORK}/libopencuda_cudnn_probe.so" \
OPENCUDA_CALLGRAPH_OUT="${WORK}/${STEM}.exit.json" \
    "$PY" "${WORK}/${RUNNER}" \
        --model "$MODEL" --framework "$FRAMEWORK" \
        --batch "${OPENCUDA_BATCH:-1}" --warmup "${OPENCUDA_WARMUP:-0}" \
        --iters "${OPENCUDA_ITERS:-1}" \
        --out-dir "$WORK" > "${WORK}/run.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
    err "模型运行失败（rc=${rc}），详见 ${WORK}/run.log"; tail -30 "${WORK}/run.log" >&2; exit 1
fi
tail -3 "${WORK}/run.log" >&2
[ -f "${WORK}/${STEM}.interposer.json" ] || die "探针快照缺失"

# ── 步骤 3：落到仓库 ───────────────────────────────────────────────────────
info "步骤 3/3 · 写出画像 JSON"
cp "${WORK}/${STEM}.interposer.json"      "${OUT_DIR}/${STEM}.cudnnprofile.json" || die "写出画像失败"
cp "${WORK}/${STEM}.interposer.pre.json"  "${OUT_DIR}/${STEM}.cudnnprofile.pre.json" 2>/dev/null || true
cp "${WORK}/${STEM}.run.json"             "${OUT_DIR}/${STEM}.run.json" 2>/dev/null || true
ok "产出: ${OUT_DIR}/${STEM}.cudnnprofile.json"
exit 0
