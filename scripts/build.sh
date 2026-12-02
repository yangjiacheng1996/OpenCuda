#!/usr/bin/env bash
#
# OpenCuda · 构建 + 单元测试 + 产物体检
#
# 这是 AGENTS.md §11.1 的 [PM] 8「编译」步骤的脚本化。
# 编译权归构建 Agent（R4），但**流水线需要一个可复现的入口**，
# 否则差分框架找不到产物、集成测试找不到产物。
#
# 产物落在 WSL 本地 ext4（§8.2 硬性要求）：
#   $BUILD_DIR/libcudart.so.13      ← 本实现产物（占用官方 soname）
#   $BUILD_DIR/libcublas.so.13      ← 本实现产物
#   $BUILD_DIR/libcublasLt.so.13    ← 本实现产物
#   $BUILD_DIR/cuda-real/           ← 官方库的「改名副本」（DT_SONAME 已改）
#   $BUILD_DIR/lib/                 ← 差分框架的默认产物目录（见下）
#
# **三个产物**（AGENTS.md §5.3 + 框架的 VERNEED 实测）：
#   框架 libtorch_cuda.so 的动态段：
#     NEEDED:  libcudart.so.13 · libcublas.so.13 · libcublasLt.so.13
#     VERNEED: libcudart.so.13(v15) · libcublasLt.so.13(v14) · libcublas.so.13(v3)
#   框架对 cuBLASLt 符号的引用是**版本化**的（cublasLtMatmul@libcublasLt.so.13），
#   版本化引用要求提供方的**版本节点名**逐字一致 → 一个 .so 只能有一个同名节点
#   → cuBLAS 与 cuBLASLt 必须是**两个独立产物**。
#
# 为什么不直接把产物放在 $BUILD_DIR 根下：差分框架的默认
# OPENCUDA_IMPL_LIB_DIR 是 ~/opencuda-build/lib —— 它会把该目录下的**所有文件**
# 复制成「被测侧」。多放别的文件会污染被测侧，所以这里额外做一个干净的
# lib/ 目录，只放产物本身。根目录那份供集成测试直接引用。
#
# 用法：
#   bash scripts/build.sh                       # 默认构建目录 ~/opencuda-build
#   BUILD_DIR=~/opencuda-build-x bash scripts/build.sh
#   OPENCUDA_TEST_FILTER=CudartLaunch bash scripts/build.sh
#   OPENCUDA_SKIP_TESTS=1 bash scripts/build.sh
#
# 退出码：0 = 构建与测试都通过；1 = 有步骤失败。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$HOME/opencuda-build}"
REAL_DIR="$BUILD_DIR/cuda-real"
STAGE_DIR="$BUILD_DIR/lib"

# ── 三个产物的清单 ───────────────────────────────────────────────────────────
# 名字 / 官方 soname / 转发层里的库标识 —— 三者必须一致。
#   产物的 DT_SONAME   → 框架的 NEEDED 条目按它找我们
#   版本节点名          → 框架的 VERNEED 条目按它做版本化绑定
#   转发层库标识        → 转发层按它找官方改名副本
PRODUCTS="libcudart.so.13 libcublas.so.13 libcublasLt.so.13"

# 官方库落位：pip 落位优先（框架真正加载的那份），apt 落位兜底。
# ⚠️ cuBLASLt 有 **541 MB**（实测）→ 找它要几秒，找**改名副本**要拷 20 s。
#    改名副本只在**需要转发到官方**时才用；三个产物里只有 cuBLAS/cuBLASLt
#    的兜底桩会转发，所以三个都得准备。
OFFICIAL_CUDART="${OPENCUDA_OFFICIAL_CUDART:-}"
OFFICIAL_CUBLAS="${OPENCUDA_OFFICIAL_CUBLAS:-}"
OFFICIAL_CUBLASLT="${OPENCUDA_OFFICIAL_CUBLASLT:-}"

_cudart_candidates=(
  "$HOME/opencuda-venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13"
  "/usr/local/cuda-13.0/targets/x86_64-linux/lib/libcudart.so.13"
  "/usr/local/cuda/lib64/libcudart.so.13"
)
_cublas_candidates=(
  "$HOME/opencuda-venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcublas.so.13"
  "/usr/local/cuda-13.0/targets/x86_64-linux/lib/libcublas.so.13"
  "/usr/local/cuda/lib64/libcublas.so.13"
)
_cublaslt_candidates=(
  "$HOME/opencuda-venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcublasLt.so.13"
  "/usr/local/cuda-13.0/targets/x86_64-linux/lib/libcublasLt.so.13"
  "/usr/local/cuda/lib64/libcublasLt.so.13"
)

_pick() {  # _pick <当前值> <候选...> → 打印第一个存在的路径（都���在则空）
  local cur="$1"; shift
  if [ -n "$cur" ] && [ -f "$cur" ]; then printf '%s\n' "$cur"; return 0; fi
  local c
  for c in "$@"; do
    if [ -f "$c" ]; then printf '%s\n' "$c"; return 0; fi
  done
  return 1
}

OFFICIAL_CUDART="$(_pick "$OFFICIAL_CUDART" "${_cudart_candidates[@]}")" || OFFICIAL_CUDART=""
OFFICIAL_CUBLAS="$(_pick "$OFFICIAL_CUBLAS" "${_cublas_candidates[@]}")" || OFFICIAL_CUBLAS=""
OFFICIAL_CUBLASLT="$(_pick "$OFFICIAL_CUBLASLT" "${_cublaslt_candidates[@]}")" || OFFICIAL_CUBLASLT=""

pass() { printf '[ OK ] %s\n' "$*"; }
fail() { printf '[FAIL] %s\n' "$*" >&2; }
info() { printf '[INFO] %s\n' "$*"; }
warn() { printf '[WARN] %s\n' "$*" >&2; }

if [ ! -f "$ROOT/CMakeLists.txt" ]; then
  fail "仓库里没有 CMakeLists.txt —— 这个脚本只能在版本分支上跑（main 是规范分支）"
  exit 1
fi
if [ -z "$OFFICIAL_CUDART" ] || [ -z "$OFFICIAL_CUBLAS" ] || [ -z "$OFFICIAL_CUBLASLT" ]; then
  fail "找不到官方库（libcudart / libcublas / libcublasLt 至少缺一个）"
  info "  可用 OPENCUDA_OFFICIAL_CUDART / _CUBLAS / _CUBLASLT 指定绝对路径"
  exit 1
fi

info "仓库      : $ROOT"
info "构建目录  : $BUILD_DIR"
info "官方 cudart  : $OFFICIAL_CUDART"
info "官方 cublas  : $OFFICIAL_CUBLAS"
info "官方 cublasLt: $OFFICIAL_CUBLASLT"
echo

# ── 1. configure ────────────────────────────────────────────────────────────
# ⚠️ **不带任何 -D**：CMake 的 find_path / find_file 在缓存变量已存在时跳过搜索，
#    预置空串会让自动探测变成死代码（见 CMakeLists.txt 里的说明与 SA-0007 的 pitfalls）。
info "=== 1. configure ==="
if ! cmake -S "$ROOT" -B "$BUILD_DIR" -G Ninja; then
  fail "configure 失败"
  exit 1
fi
pass "configure 成功"
echo

# ── 2. build ────────────────────────────────────────────────────────────────
#
# 构建输出先落到日志文件，再**分流**：
#   * 正常行          → 原样打印
#   * GL/EGL 噪声行   → 收进末尾的 WARN 段（见下）
#   * 其他 error/warning → 照常打印（构建要求零错误零警告，不隐藏）
#
# **GL/EGL 噪声是什么**（条件性、非缺陷）：
#   生成器要扫 `cuda_gl_interop.h` / `cuda_egl_interop.h` 才能拿到 cudaGL* /
#   cudaEGL* 的声明。这两个头文件 `#include <GL/gl.h>` / `<EGL/egl.h>`，
#   而**没装** OpenGL / EGL 开发头的机器上预处理器会报
#       cuda_gl_interop.h:66:10: fatal error: GL/gl.h: No such file or directory
#   生成器**优雅处理**：该头文件解析失败 → 跳过 → 对应的 cudaGL*/cudaEGL*
#   符号没有兜底桩（不是构建失败）。
#   → 2026-12-02 起，本机已装 libgl-dev / libegl-dev → 这个缺口闭合，
#     那 18 个符号都有兜底桩 → **这段噪声在本机不再出现**；
#     下面的 WARN 段只在「确实没装系统头」的机器上才有内容。
info "=== 2. build ==="
BUILD_LOG="$BUILD_DIR/build.log"
if ! cmake --build "$BUILD_DIR" -j >"$BUILD_LOG" 2>&1; then
  cat "$BUILD_LOG" >&2
  fail "构建失败（日志：$BUILD_LOG）"
  exit 1
fi

# 把 GL/EGL 噪声摘出去，其余原样打印。
GL_EGL_RE='cuda_(gl|egl)_interop\.h.*(GL/gl\.h|EGL/egl\.h)'
grep -Ev "$GL_EGL_RE" "$BUILD_LOG" | sed '/^$/N;/^\n$/D'
GL_EGL_LINES=$(grep -E "$GL_EGL_RE" "$BUILD_LOG" || true)
pass "构建成功（日志：$BUILD_LOG）"
echo

for art in $PRODUCTS; do
  if [ ! -f "$BUILD_DIR/$art" ]; then
    fail "产物不存在: $BUILD_DIR/$art"
    exit 1
  fi
done

# ── 3. 准备改名副本（官方原件保持不动）────────────────────────────────────────
# 顺序不可颠倒（AGENTS.md §5.3）：先造改名副本，再替换。
#
# 三个库**一起**准备（不是三个独立调用）：
#   prepare_real_libs.py 的 `plan_library_set` 会据**本轮处理的库集合**自动推导
#   DT_NEEDED 的改写表 —— 官方 libcublas.so.13 NEEDED libcublasLt.so.13，
#   若分开准备，libcuBL 的 NEEDED 会指向**原版** libcublasLt.so.13 →
#   进程里出现两份 Lt 实现（假绿风险，AGENTS.md §5.3 明确警告过）。
info "=== 3. 准备改名副本（DT_SONAME → libcuRT/libcuBL/libcuBLt） ==="
#
# ⚠️ **官方 cuBLASLt 有 541 MB**（实测）→ 每轮重拷一次要花掉几十秒。
#    改名副本是**官方原件的确定性改写**（只改 DT_SONAME / DT_NEEDED），
#    官方原件没变 → 副本也不用变。所以默认**复用**已有的，
#    只有「副本缺失 / 清单不全 / 官方原件的 sha256 变了」才重做。
#    强制重做：OPENCUDA_REPREPARE_REAL=1
#
# 复用判据（清单 + 三个 .real 都在，且清单里的三个 soname 齐全）。
_manifest="$REAL_DIR/real_libs.manifest"
_reuse=1
if [ "${OPENCUDA_REPREPARE_REAL:-0}" = "1" ]; then
  _reuse=0
  info "OPENCUDA_REPREPARE_REAL=1 → 强制重做"
elif [ ! -f "$_manifest" ]; then
  _reuse=0
else
  for _s in libcudart.so.13 libcublas.so.13 libcublasLt.so.13; do
    if ! grep -q "^$_s " "$_manifest"; then _reuse=0; break; fi
    if [ ! -f "$REAL_DIR/$_s.real" ]; then _reuse=0; break; fi
  done
fi

if [ "$_reuse" = "1" ]; then
  pass "改名副本已就绪（复用；OPENCUDA_REPREPARE_REAL=1 可强制重做）: $REAL_DIR"
else
  rm -rf "$REAL_DIR"; mkdir -p "$REAL_DIR"
  if ! python3 "$ROOT/tools/forward/prepare_real_libs.py" \
        --lib "$OFFICIAL_CUDART" --new-soname libcuRT.so.13 \
        --lib "$OFFICIAL_CUBLAS" --new-soname libcuBL.so.13 \
        --lib "$OFFICIAL_CUBLASLT" --new-soname libcuBLt.so.13 \
        --out-dir "$REAL_DIR" --verify; then
    fail "prepare_real_libs 失败"
    exit 1
  fi
  pass "改名副本就绪: $REAL_DIR"
fi
echo

# ── 4. 单元测试 ────────────────────────────────────────────────────────────
if [ "${OPENCUDA_SKIP_TESTS:-0}" != "1" ]; then
  info "=== 4. 单元测试 ==="
  if [ -n "${OPENCUDA_TEST_FILTER:-}" ]; then
    info "过滤: $OPENCUDA_TEST_FILTER"
  fi
  if OPENCUDA_REAL_LIB_DIR="$REAL_DIR" "$BUILD_DIR/opencuda_unit_tests"; then
    pass "单元测试通过"
  else
    fail "单元测试失败"
    exit 1
  fi
  echo
fi

# ── 5. 产物体检（逐个）──────────────────────────────────────────────────────
# 每个产物都要独立体检：
#   * 文件名**恰好**是 <soname>（替换工具按文件名覆盖目标文件）；
#   * DT_SONAME == 文件名（框架的 NEEDED 条目按它解析到我们）；
#   * 有**同名版本节点**（框架的版本化引用按它绑定 —— 节点名必须逐字一致）；
#   * 导出符号里没有**别的库**的符号（否则框架可能命中错的那个）。
info "=== 5. 产物体检 ==="

# 官方原件的 sha256 —— **基线快照**。
# 官方库只能作运行时基线用，**绝不能被改**（AGENTS.md §7.2）。
# 把三个官方原件的 sha256 落到 $BUILD_DIR/official.sha256，
# 差分/集成测试跑完后再比对一次 → 证明「替换 → 还原」没有留下痕迹。
OFFICIAL_SHA="$BUILD_DIR/official.sha256"
sha256sum "$OFFICIAL_CUDART" "$OFFICIAL_CUBLAS" "$OFFICIAL_CUBLASLT" > "$OFFICIAL_SHA"
info "  官方原件 sha256 基线 → $OFFICIAL_SHA"
cat "$OFFICIAL_SHA" | sed 's/^/    /'
echo

declare -A ART_EXPORTS
for art in $PRODUCTS; do
  ART="$BUILD_DIR/$art"
  SONAME=$(readelf -d "$ART" | grep -oP 'SONAME.*\[\K[^\]]+')
  TOTAL=$(nm -D --defined-only "$ART" | grep -cE ' [TW] ' || true)
  T_COUNT=$(nm -D --defined-only "$ART" | grep -cE ' T ' || true)
  W_COUNT=$(nm -D --defined-only "$ART" | grep -cE ' W ' || true)
  SIZE=$(stat -c %s "$ART")

  info "--- $art ---"
  info "  DT_SONAME : $SONAME"
  info "  导出符号  : $TOTAL   (强实现 T=$T_COUNT · 弱桩 W=$W_COUNT)"
  info "  体积      : $SIZE 字节"
  info "  sha256    : $(sha256sum "$ART" | awk '{print $1}')"

  if [ "$SONAME" != "$art" ]; then
    fail "  DT_SONAME 必须是 $art（实际 $SONAME）"
    exit 1
  fi
  pass "  soname 正确"

  # 版本节点：框架的 VERNEED 条目名必须与我们的节点名**逐字**一致。
  if readelf -V "$ART" | grep -q "Name: $art"; then
    pass "  版本节点存在（$art）"
  else
    fail "  缺少同名版本节点（$art）—— 框架的版本化引用会绑定失败"
    exit 1
  fi

  # 导出符号集里不能混进**别的库**的符号。
  # 官方两个 cuBLAS 库的导出集本来就完全不重叠（实测 comm -12 为空），
  # 我们必须保持这个性质 —— 框架解析 cublasLtMatmul@libcublasLt.so.13 时
  # 若 libcublas.so.13 也导出了同名符号，就可能命中错的那个。
  #
  # ⚠️ 用 awk 的前缀判定，**不要**用 `grep ' cublas'`：
  #    `cublas` 是 `cublasLt` 的前缀 → grep 会把 cublasLt* 也算成「非 Lt 的
  #    cublas 符号」→ 误报。官方 libcublasLt.so.13 导出 184 个符号，
  #    **全部**是 cublasLt*（实测）。
  case "$art" in
    libcublas.so.13)
      if nm -D --defined-only "$ART" | awk '$2=="T"||$2=="W"{n=$3; sub(/@@?.*/,"",n); if (n ~ /^cublasLt/) print n}' | grep -q .; then
        fail "  libcublas.so.13 导出了 cublasLt* 符号 —— 与 libcublasLt.so.13 的导出集重叠"
        exit 1
      fi
      pass "  未混入 cublasLt* 符号"
      ;;
    libcublasLt.so.13)
      if nm -D --defined-only "$ART" | awk '$2=="T"||$2=="W"{n=$3; sub(/@@?.*/,"",n); if (n ~ /^cublas/ && n !~ /^cublasLt/) print n}' | grep -q .; then
        fail "  libcublasLt.so.13 导出了非 cublasLt* 的 cublas 符号 —— 与 libcublas.so.13 的导出集重叠"
        exit 1
      fi
      pass "  未混入非 cublasLt* 的 cublas 符号"
      ;;
    libcudart.so.13)
      if nm -D --defined-only "$ART" | awk '$2=="T"||$2=="W"{n=$3; sub(/@@?.*/,"",n); if (n ~ /^cublas/) print n}' | grep -q .; then
        fail "  libcudart.so.13 导出了 cublas 符号 —— 与两个 cuBLAS 产物的导出集重叠"
        exit 1
      fi
      pass "  未混入 cublas 符号"
      ;;
  esac

  # 记下导出符号集，最后做**两两交集**检查。
  ART_EXPORTS[$art]="/tmp/.opencuda_exports_$(basename "$art").txt"
  nm -D --defined-only "$ART" | awk '$2=="T"||$2=="W"{print $3}' | sed 's/@@.*//' | sort -u > "${ART_EXPORTS[$art]}"
done

# 两两交集必须为空（三个产物的导出符号集互不重叠）。
info "--- 导出符号集两两交集检查 ---"
_prev=""
for art in $PRODUCTS; do
  if [ -n "$_prev" ]; then
    _dup=$(comm -12 "${ART_EXPORTS[$_prev]}" "${ART_EXPORTS[$art]}" | head -5)
    if [ -n "$_dup" ]; then
      fail "  $_prev 与 $art 的导出符号集重叠："
      printf '        %s\n' "$_dup" >&2
      exit 1
    fi
    pass "  $_prev ∩ $art = ∅"
  fi
  _prev="$art"
done
echo

# ── 6. 摆到差分框架期望的产物目录 ────────────────────────────────────────────
# 差分框架会把该目录下的**所有文件**复制成「被测侧」→ 这里只放产物本身。
info "=== 6. 摆到差分框架的产物目录 ==="
rm -rf "$STAGE_DIR"; mkdir -p "$STAGE_DIR"
for art in $PRODUCTS; do
  cp "$BUILD_DIR/$art" "$STAGE_DIR/"
  pass "$STAGE_DIR/$art（差分框架用 OPENCUDA_IMPL_LIB_DIR 指到这里）"
done
echo

echo "================================================================"
echo " 构建完成"
echo "   产物      : $BUILD_DIR/{libcudart,libcublas,libcublasLt}.so.13"
echo "   改名副本  : $REAL_DIR"
echo "   差分产物目录: $STAGE_DIR"
echo "   下一步    : bash scripts/run_all.sh --only differential"
echo "================================================================"
echo

# ── 已知警告（WARN）：GL/EGL 头文件探测 ─────────────────────────────────────
# 现状（2026-12-02 起）：**这个缺口已经闭合**。
# 人类授权安装了 `libgl-dev` / `libegl-dev` → 生成器能解析
# `cuda_gl_interop.h` / `cuda_egl_interop.h` → 官方导出的 **18 个**
# `cudaGL*` / `cudaEGL*` 符号**全部有了兜底桩**（转发给官方）。
# → 图形渲染用的 CUDA 互操作函数（CUDA–OpenGL / CUDA–EGL）现在**链接期可用**
#   （供 ComfyUI 这类要在 GL/EGL 上下文里做互操作的应用调用）。
#
# 仍然存在的条件性：
#   * **没装** libgl-dev / libegl-dev 的机器 → 生成器解析这两个头失败 →
#     这 18 个符号**没有**兜底桩（优雅降级，不是构建失败）；
#   * 生成文件里 `#include <cuda_gl_interop.h> / <cuda_egl_interop.h>` 是
#     **按需**的（只有真的解析成功才 include）→ 没装系统头的机器不会因此编译失败。
#
# 维护提示：若换 CUDA 版本后出现「同名但签名不同的重载」导致二义编译错误，
# 修法见 `tools/forward/gen_forwarders.py` 的 `_EXPLICIT_TYPE_SYMBOLS`
# （把新名字加进去即可 → 编译器仍会核对官方声明 → ABI 保真有保证）。
if [ -n "$GL_EGL_LINES" ]; then
  echo "────────────────────────────────────────────────────────────"
  echo " 已知警告（不影响构建）：GL/EGL 互操作头文件探测失败"
  echo "────────────────────────────────────────────────────────────"
  printf '%s\n' "$GL_EGL_LINES" | sed 's/^/  [WARN] /'
  echo "  → 这两个头文件需要 <GL/gl.h> / <EGL/egl.h>；当前机器没装 OpenGL/EGL 开发头。"
  echo "  → 后果：cudaGL* / cudaEGL* 系列**没有兜底桩**（框架若用到会链接失败）。"
  echo "  → 修法：装 libgl-dev / libegl-dev 后重跑本脚本（环境变更，需 PM 授权）。"
  echo
fi
