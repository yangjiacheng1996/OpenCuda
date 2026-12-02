#!/usr/bin/env bash
#
# OpenCuda · E3 调用图采集入口
#
# 接口契约（scripts/run_all.sh 已固化，勿改）：
#   环境变量 OPENCUDA_MODEL    模型标识（决定输出文件名）
#   环境变量 OPENCUDA_OUT_DIR  调用图 JSON 输出目录（默认 docs/callgraph）
#   退出码 0 = 成功，非 0 = 失败
#   产出：${OPENCUDA_OUT_DIR}/<model>-<framework>.json
#
# 采集手段（选型理由见 docs/callgraph/README.md）：
#   主：LD_PRELOAD 符号拦截器 —— 唯一能覆盖 CUDA-X 库入口（cuBLAS/cuDNN/…）的符号级手段
#   辅：PyTorch profiler —— op 级 dtype / shape
#   辅：Nsight Systems 2025.3.2 —— GPU 侧 kernel / memcpy / API 轨迹（交叉验证）
#
# 其它环境变量：
#   OPENCUDA_VENV        venv 路径（默认 $HOME/opencuda-venv）
#   OPENCUDA_BUILD_DIR   中间产物目录（默认 /tmp/opencuda-callgraph-build，必须在本地 ext4）
#   OPENCUDA_FRAMEWORK   框架标识（默认 pytorch）
#   OPENCUDA_WARMUP      预热轮数（默认 3，不计入计数区间）
#   OPENCUDA_ITERS       测量区间推理轮数（默认 1）
#   OPENCUDA_NSYS        1 = 额外跑一遍 nsys（默认自动探测，失败不致命）
#
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

MODEL="${OPENCUDA_MODEL:-resnet50}"
FRAMEWORK="${OPENCUDA_FRAMEWORK:-pytorch}"
OUT_DIR="${OPENCUDA_OUT_DIR:-${ROOT}/docs/callgraph}"
VENV="${OPENCUDA_VENV:-${HOME}/opencuda-venv}"
BUILD_DIR="${OPENCUDA_BUILD_DIR:-${TMPDIR:-/tmp}/opencuda-callgraph-build}"
WARMUP="${OPENCUDA_WARMUP:-0}"
ITERS="${OPENCUDA_ITERS:-1}"
BATCH="${OPENCUDA_BATCH:-1}"

STEM="${MODEL}-${FRAMEWORK}"

if [ -t 1 ]; then
    C_INFO=$'\033[1;36m'; C_OK=$'\033[1;32m'; C_WARN=$'\033[1;33m'
    C_ERR=$'\033[1;31m';  C_OFF=$'\033[0m'
else
    C_INFO=""; C_OK=""; C_WARN=""; C_ERR=""; C_OFF=""
fi
info() { printf '%s[INFO]%s %s\n' "$C_INFO" "$C_OFF" "$*"; }
ok()   { printf '%s[ OK ]%s %s\n' "$C_OK"   "$C_OFF" "$*"; }
warn() { printf '%s[WARN]%s %s\n' "$C_WARN" "$C_OFF" "$*"; }
err()  { printf '%s[FAIL]%s %s\n' "$C_ERR"  "$C_OFF" "$*" >&2; }
step() { printf '\n%s==> %s%s\n' "$C_INFO" "$*" "$C_OFF"; }

die() { err "$*"; exit 1; }

# ── 框架 → 运行器 ──────────────────────────────────────────────────────────
# 每个框架一个**独立**运行器（计数口径一致：pre/post 两次快照相减）。
# PyTorch 的运行器与行为**一个字都不改**（见 tools/callgraph/model_runner.py）。
#
# INTERCEPT_DLSYM：**额外**拦截 dlsym。
#   TensorFlow / JAX(XLA) 有一部分 CUDA 入口是运行时
#   `dlopen` + `dlsym(handle, "xxx")` 取的 —— 这条路**绕过** LD_PRELOAD 的
#   trampoline（实测 JAX 不开时 2167 个符号只命中 1 个）。
#   → TF / JAX **必须开**；PyTorch 走的是 NEEDED 链接路径，不需要，
#     为了**不动它的基线**，PyTorch 保持关闭。
#
#   ⚠️ 实现要点（踩过的坑，见 gen_interposer.py 的注释）：
#     * trampoline 必须按**调用方给的 handle** 取真实实现（不 dlopen），
#       否则会在目标库自己的构造函数里重入加载器 → 段错误；
#     * 同一个符号名可能被**不同的库**各 dlsym 一次（cuDNN / cuDNN_graph），
#       签名可能不同 → handle 变了必须**重新解析**，否则当场段错误。
case "${FRAMEWORK}" in
    pytorch)    RUNNER="model_runner.py";     RUNNER_PROFILE=1; INTERCEPT_DLSYM=0 ;;
    tensorflow) RUNNER="model_runner_tf.py";  RUNNER_PROFILE=0; INTERCEPT_DLSYM=1 ;;
    jax)        RUNNER="model_runner_jax.py"; RUNNER_PROFILE=0; INTERCEPT_DLSYM=1 ;;
    *) die "未知的框架: ${FRAMEWORK}（可用: pytorch / tensorflow / jax）" ;;
esac
# 允许用环境变量覆盖（OPENCUDA_INTERCEPT_DLSYM=0/1）
if [ -n "${OPENCUDA_INTERCEPT_DLSYM:-}" ]; then
    INTERCEPT_DLSYM="${OPENCUDA_INTERCEPT_DLSYM}"
fi

# ── 前置检查 ────────────────────────────────────────────────────────────────
PY="${VENV}/bin/python"
[ -x "$PY" ] || die "找不到 venv 里的 python: $PY（用 OPENCUDA_VENV 指定）"
[ -d "$ROOT/tools/callgraph" ] || die "仓库结构异常"

# 输出目录（仓库在 /mnt/* 时是 9p，小文件 I/O 慢 → 中间产物走 ext4）
mkdir -p "$OUT_DIR" || die "无法创建输出目录: $OUT_DIR"
mkdir -p "$BUILD_DIR" || die "无法创建构建目录: $BUILD_DIR"

WORK="${BUILD_DIR}/${STEM}"
mkdir -p "$WORK"

info "模型       : ${MODEL}（框架 ${FRAMEWORK}）"
info "运行器     : ${RUNNER}"
info "输出目录   : ${OUT_DIR}"
info "中间产物   : ${WORK}（ext4 本地盘，避免 /mnt/* 的 9p 小文件 I/O）"
info "venv       : ${VENV}"

# ── 步骤 1：生成 + 编译拦截器 ──────────────────────────────────────────────
step "步骤 1/4 · 生成 LD_PRELOAD 拦截器（从官方公开头文件派生）"
cp "${ROOT}/tools/callgraph/gen_interposer.py" "${WORK}/" || die "复制生成器失败"

# 拦截器必须对着**被测 venv 里那一份 CUDA 库**生成：
# 它的 trampoline 用**绝对路径 dlopen** 真实实现，路径错了就会拿到
# 另一份 CUDA 运行时的实例（PyTorch 用 cu13、TensorFlow 用 cu12 —— 布局都不同）。
SP="$("$PY" -c 'import site,sysconfig; ps=site.getsitepackages() or []; pl=sysconfig.get_paths().get("purelib"); print((ps+[pl])[0])')" \
    || die "取 site-packages 失败"
GEN_ARGS=(--out-dir "${WORK}" --site-packages "${SP}")
[ "${INTERCEPT_DLSYM}" = "1" ] && GEN_ARGS+=(--intercept-dlsym)

# venv 自带的 CUDA 大版本与系统 CUDA 不一致时（如 TensorFlow 的 cu12 vs 系统的 cu13），
# **绝不能**把系统 CUDA 的头文件混进来 —— 两套头文件会互相打架。
VENV_CUDART_SO="$(ls "${SP}"/nvidia/*/lib/libcudart.so.* 2>/dev/null | head -1)"
VENV_CUDA_MAJOR="$(basename "${VENV_CUDART_SO}" 2>/dev/null | sed -n 's/.*\.so\.\([0-9]\+\).*/\1/p')"
SYS_CUDA_MAJOR="$(printf '%s' "${OPENCUDA_CUDA_INCLUDE:-/usr/local/cuda-13.0/targets/x86_64-linux/include}" \
                  | sed -n 's|.*/cuda-\([0-9]\+\).*|\1|p')"
if [ -n "${VENV_CUDA_MAJOR}" ] && [ -n "${SYS_CUDA_MAJOR}" ] \
   && [ "${VENV_CUDA_MAJOR}" != "${SYS_CUDA_MAJOR}" ]; then
    GEN_ARGS+=(--no-system-cuda)
    info "拦截器头文件 : 仅用 venv 自带的 CUDA ${VENV_CUDA_MAJOR}（系统是 ${SYS_CUDA_MAJOR}，不混用）"
else
    info "拦截器头文件 : venv（CUDA ${VENV_CUDA_MAJOR:-?}）优先，系统 CUDA ${SYS_CUDA_MAJOR:-?} 兜底"
fi

"$PY" "${WORK}/gen_interposer.py" "${GEN_ARGS[@]}" || die "拦截器生成失败"

INC_FLAGS=()
while IFS= read -r d; do INC_FLAGS+=("-I$d"); done < <(
    "$PY" -c "import json,sys;print('\n'.join(json.load(open(sys.argv[1]))['include_dirs']))" \
        "${WORK}/build_meta.json")
[ "${#INC_FLAGS[@]}" -gt 0 ] || die "build_meta.json 没有 include 目录"

# 有些官方头文件要求**先定义**某个宏才能包含
# （例：CUDA 12 的 cublas_api.h 要求先 #define CUBLASAPI）。
# 生成器会自己「试一次、失败就按报错补宏」并把结果记在这里。
# ⚠️ 必须定义成**空值**（`-DCUBLASAPI=` 而不是 `-DCUBLASAPI`）：
#    `-DFOO` 会把 FOO 定义成 `1`，而 cublas_api.h 把它当**装饰器**用
#    （`CUBLASAPI cublasStatus_t cublasCreate_v2(...)`）→ 语法错。
DEF_FLAGS=()
while IFS= read -r d; do [ -n "$d" ] && DEF_FLAGS+=("-D${d}="); done < <(
    "$PY" -c "import json,sys;print('\n'.join(json.load(open(sys.argv[1])).get('required_defines') or []))" \
        "${WORK}/build_meta.json")
[ "${#DEF_FLAGS[@]}" -gt 0 ] && info "头文件要求的宏: ${DEF_FLAGS[*]}"

g++ -std=c++17 -O2 -fPIC -shared -w \
    -o "${WORK}/libopencuda_callgraph.so" "${WORK}/interposer.cc" \
    "${INC_FLAGS[@]}" "${DEF_FLAGS[@]+"${DEF_FLAGS[@]}"}" -ldl -lpthread 2> "${WORK}/compile.log" || {
        err "拦截器编译失败，详见 ${WORK}/compile.log"; tail -20 "${WORK}/compile.log" >&2; exit 1; }

# 拦截器绝不能自己链接 CUDA 库（否则会引入第二份 libcudart）
if readelf -d "${WORK}/libopencuda_callgraph.so" | grep -qE 'NEEDED.*(libcudart|libcublas|libcudnn)'; then
    die "拦截器错误地链接了 CUDA 库 —— 会污染官方基线环境"
fi
ok "拦截器就绪: ${WORK}/libopencuda_callgraph.so"

# ── 步骤 2：跑模型（拦截器生效）────────────────────────────────────────────
step "步骤 2/4 · 跑真实模型推理并采集符号级调用次数"
# model_runner.py 是**共享依赖**（TF / JAX 运行器从它 import 拦截器句柄获取逻辑）
cp "${ROOT}/tools/callgraph/model_runner.py" "${WORK}/" || die "复制运行器失败"
cp "${ROOT}/tools/callgraph/${RUNNER}" "${WORK}/" || die "复制运行器失败"
export LD_PRELOAD="${WORK}/libopencuda_callgraph.so"
# 进程退出时拦截器还会再写一次（含退出清理阶段的调用）—— 写到独立文件，
# 避免与「一次模型运行」的口径混淆。
export OPENCUDA_CALLGRAPH_OUT="${WORK}/${STEM}.interposer.exit.json"

# --profile 是 **PyTorch 专属**（op 级 dtype / shape）—— 对 TF / JAX 不适用
PROFILE_FLAG=()
[ "${RUNNER_PROFILE}" = "1" ] && PROFILE_FLAG=(--profile)

"$PY" "${WORK}/${RUNNER}" \
    --model "$MODEL" --framework "$FRAMEWORK" \
    --batch "$BATCH" --warmup "$WARMUP" --iters "$ITERS" \
    --out-dir "$WORK" "${PROFILE_FLAG[@]+"${PROFILE_FLAG[@]}"}"
rc=$?
[ "$rc" -eq 0 ] || die "模型运行失败（退出码 ${rc}）"
[ -f "${WORK}/${STEM}.interposer.json" ] || die "拦截器快照缺失"

# ── 步骤 3：Nsight Systems 交叉验证（可选）────────────────────────────────
step "步骤 3/4 · Nsight Systems 轨迹（GPU 侧 kernel / memcpy / API）"
NSYS_BIN="$(command -v nsys || true)"
if [ -z "$NSYS_BIN" ]; then
    NSYS_BIN=/usr/local/bin/nsys
fi
if [ -n "${OPENCUDA_NSYS:-}" ] && [ "${OPENCUDA_NSYS}" = "0" ]; then
    warn "按 OPENCUDA_NSYS=0 跳过 nsys"
elif [ ! -x "$NSYS_BIN" ]; then
    warn "未找到 nsys —— 跳过（不影响主流程：符号级计数由拦截器提供）"
else
    # 注意：nsys 需要自己拉起 python；这里不用 LD_PRELOAD，避免两套 hook 叠加
    mkdir -p "${WORK}/nsysrun"
    ( unset LD_PRELOAD
      "$NSYS_BIN" profile --trace=cuda,nvtx --force-overwrite=true \
          -o "${WORK}/${STEM}.nsysrep" \
          "$PY" "${WORK}/${RUNNER}" \
              --model "$MODEL" --framework "$FRAMEWORK" \
              --batch "$BATCH" --warmup "$WARMUP" --iters "$ITERS" \
              --allow-no-interposer --out-dir "${WORK}/nsysrun" > "${WORK}/nsys.log" 2>&1 )
    NSYS_RC=$?
    if [ "$NSYS_RC" -eq 0 ] && [ -f "${WORK}/${STEM}.nsysrep.nsys-rep" ]; then
        for rep in cuda_api_sum cuda_gpu_kern_sum cuda_gpu_mem_time_sum; do
            case "$rep" in
                cuda_api_sum)          out="${WORK}/${STEM}.nsys_api.csv"  ;;
                cuda_gpu_kern_sum)     out="${WORK}/${STEM}.nsys_kern.csv" ;;
                *)                     out="${WORK}/${STEM}.nsys_mem.csv"  ;;
            esac
            rm -f "${out}" "${out}_${rep}.csv"
            # nsys stats 会把报告写成 <output>_<report>.csv，这里再改回约定名
            "$NSYS_BIN" stats --report "$rep" --format csv --force-export=true \
                --output "${out}" "${WORK}/${STEM}.nsysrep.nsys-rep" \
                >> "${WORK}/nsys.log" 2>&1 || warn "nsys stats $rep 失败（忽略）"
            if [ -f "${out}_${rep}.csv" ]; then
                mv -f "${out}_${rep}.csv" "${out}"
            fi
        done
        ok "nsys 轨迹已生成"
    else
        warn "nsys 运行失败（rc=${NSYS_RC}，忽略，不影响主流程）—— 详见 ${WORK}/nsys.log"
    fi
fi

# ── 步骤 4：合并成最终调用图 JSON ─────────────────────────────────────────
step "步骤 4/4 · 合并证据 → 调用图 JSON"
cp "${ROOT}/tools/callgraph/merge_callgraph.py" "${WORK}/" || die "复制合并器失败"
cp "${ROOT}/tools/callgraph/opmap.py" "${WORK}/" || die "复制映射表失败"

NSYS_FLAG=()
[ -f "${WORK}/${STEM}.nsys_api.csv" ] && NSYS_FLAG=(--nsys)

"$PY" "${WORK}/merge_callgraph.py" \
    --out-dir "$WORK" --model "$MODEL" --framework "$FRAMEWORK" \
    "${NSYS_FLAG[@]+"${NSYS_FLAG[@]}"}" \
    --output "${WORK}/${STEM}.merged.json" || die "合并失败"

# 拷回仓库（9p 只写一个大文件，可接受）
cp "${WORK}/${STEM}.merged.json" "${OUT_DIR}/${STEM}.json" || die "写出调用图失败"
for f in "${STEM}.interposer.json" "${STEM}.interposer.pre.json" "${STEM}.profiler.json" \
         "${STEM}.run.json"; do
    [ -f "${WORK}/${f}" ] && cp "${WORK}/${f}" "${OUT_DIR}/${f}"
done
for f in "${STEM}.nsys_api.csv" "${STEM}.nsys_kern.csv" "${STEM}.nsys_mem.csv"; do
    # 空文件说明该报告在本机采不到（如 WSL 下 nsys 拿不到 GPU 侧活动），不留空文件
    if [ -s "${WORK}/${f}" ]; then cp "${WORK}/${f}" "${OUT_DIR}/${f}"; fi
done

ok "产出：${OUT_DIR}/${STEM}.json"
info "附带证据：${STEM}.interposer.json（一次模型运行）/ .interposer.pre.json（模型加载）/ .profiler.json / .run.json"
exit 0
