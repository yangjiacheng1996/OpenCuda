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
#   $BUILD_DIR/libcudnn.so.9        ← 本实现产物（M3 新增）
#   $BUILD_DIR/cuda-real/           ← 官方库的「改名副本」（DT_SONAME 已改）
#   $BUILD_DIR/lib/                 ← 差分框架的默认产物目录（见下）
#
# **四个产物**（AGENTS.md §5.3 + 框架的 VERNEED 实测）：
#   框架 libtorch_cuda.so 的动态段：
#     NEEDED:  libcudart.so.13 · libcublas.so.13 · libcublasLt.so.13 · libcudnn.so.9
#     VERNEED: libcudart.so.13(v15) · libcublasLt.so.13(v14) · libcublas.so.13(v3)
#              · libcudnn.so.9(v10)
#   框架对 cuBLASLt / cuDNN 符号的引用是**版本化**的
#   （cublasLtMatmul@libcublasLt.so.13 / cudnnBackendCreateDescriptor@libcudnn.so.9），
#   版本化引用要求提供方的**版本节点名**逐字一致 → 一个 .so 只能有一个同名节点
#   → cuBLAS 与 cuBLASLt 必须是**两个独立产物**；cuDNN 同理是**第三个独立产物**。
#   ⚠️ cuDNN 的 soname 是 **.9** 不是 .13（cuDNN 的主版本与 CUDA toolkit 无关）。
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

# ── 优化级别缺省（SA-0100 CONDITIONAL GO / SA-0101 前置解除，2026-12-08）────────
# CXXFLAGS env 是 CMake 在 configure 期采纳的**唯一零改动 flag 通道**（SA-0100 §1.2 实测；
# 本脚本 configure 不带 -DCMAKE_CXX_FLAGS → env 直达）。
# ⚠️ **勿用 CMAKE_BUILD_TYPE=Release**（默认 -O3 -DNDEBUG ≠ -O2，且 NDEBUG 剥 assert）。
# 评估数据（SA-0100 报告，七项矩阵全绿）：warning 0（= -O0 基线）；SA-0059
# cudaMallocManaged 口径无漂移（O0≡O2 全组合×3）；全套件绿（809/0/7 + 69/69·684 +
# 17/17·207）；数值同一性三重证据；FT -59.8%；decode 0.849×@128tok；体积 -31…-42%。
# 单测 TU 的 -O1 钉死（per-target）天然不受影响。
# ⚠️ CMake 缓存语义：旗标变化只对**干净构建目录的 configure** 生效（复用旧构建目录
# 会保留旧旗标 —— CMake 标准行为；换级别请 rm -rf 构建目录）。
# 覆盖：`CXXFLAGS=-O0 bash scripts/build.sh`（如做 -O0 对照实验）。
: "${CXXFLAGS:=-O2}"
export CXXFLAGS

# ── 产物清单（承载库）────────────────────────────────────────────────────────
#
# ⚠️ **从承载清单读**（docs/versions/carriers.toml，共享规范，ADR-007）：
#    加一个新承载库时**不用**改本脚本。
#    清单是单一来源：每个承载写明 soname、pip 落位、其它官方落位、
#    以及「是不是可选依赖」（cuDNN 就是可选的：官方库/头文件找不到就整体跳过）。
#
# 名字 / 官方 soname / 转发层里的库标识 —— 三者必须一致：
#   产物的 DT_SONAME   → 框架的 NEEDED 条目按它找我们
#   版本节点名          → 框架的 VERNEED 条目按它做版本化绑定
#   转发层库标识        → 转发层按它找官方改名副本
#
# 官方库落位：pip 落位优先（框架真正加载的那份），apt 落位兜底。
# ⚠️ cuBLASLt 有 **541 MB**（实测）→ 找它要几秒，找**改名副本**要拷 20 s。
#    改名副本只在**需要转发到官方**时才用；每个产物都得准备。
# ⚠️ cuDNN 落在**另一个 pip 目录**里（nvidia/cudnn/lib，不是 nvidia/cu13/lib）
#    —— 它的 pip 包名与 CUDA-X 那些不同（nvidia-cudnn-cu13）。

_pick() {  # _pick <当前值> <候选...> → 打印第一个存在的路径（都不在则空）
  local cur="$1"; shift
  if [ -n "$cur" ] && [ -f "$cur" ]; then printf '%s\n' "$cur"; return 0; fi
  local c
  for c in "$@"; do
    if [ -f "$c" ]; then printf '%s\n' "$c"; return 0; fi
  done
  return 1
}

# 读取清单（生成 shell 可 source 的片段）。
_carriers_env="$(python3 "$ROOT/tools/forward/carriers.py" --emit-shell 2>/dev/null)"
if [ -z "$_carriers_env" ]; then
  printf '[FAIL] 读不到承载清单（tools/forward/carriers.py --emit-shell 失败）\n' >&2
  exit 1
fi
eval "$_carriers_env"

# site-packages 根目录（pip 落位的基准）。
SITE_PACKAGES="${OPENCUDA_SITE_PACKAGES:-$HOME/opencuda-venv/lib/python3.12/site-packages}"

# 本轮**实际**构建的产物（清单顺序）。
PRODUCTS=""
for _c in "${OPENCUDA_CARRIER_NAMES[@]}"; do
  PRODUCTS="$PRODUCTS ${OPENCUDA_CARRIER_SONAME[$_c]}"
done
PRODUCTS="${PRODUCTS# }"

# 每个承载的官方件候选路径（pip 优先，apt 兜底）+ 环境变量覆盖。
declare -A OFFICIAL_OF
for _c in "${OPENCUDA_CARRIER_NAMES[@]}"; do
  _son="${OPENCUDA_CARRIER_SONAME[$_c]}"
  _envname="OPENCUDA_OFFICIAL_$(echo "$_c" | sed 's/^lib//' | tr '[:lower:]' '[:upper:]')"
  _cands=()
  for _p in ${OPENCUDA_CARRIER_OFFICIAL_PATHS[$_c]}; do
    case "$_p" in
      /*) _dir="$_p" ;;                 # 绝对路径（apt 落位）
      *)  _dir="$SITE_PACKAGES/$_p" ;;   # 相对 site-packages（pip 落位）
    esac
    _cands+=("$_dir/$_son")
    # 备用文件名（某些 pip 版本不带版本号，如 libcudnn.so）
    for _alt in ${OPENCUDA_CARRIER_ALT_NAMES[$_c]}; do
      _cands+=("$_dir/$_alt")
    done
  done
  OFFICIAL_OF[$_c]="$(_pick "${!_envname:-}" "${_cands[@]}")" || OFFICIAL_OF[$_c]=""
done

# 兼容旧变量名（脚本后半段与外部脚本可能引用）。
OFFICIAL_CUDART="${OFFICIAL_OF[libcudart]}"
OFFICIAL_CUBLAS="${OFFICIAL_OF[cublas]}"
OFFICIAL_CUBLASLT="${OFFICIAL_OF[cublasLt]}"
OFFICIAL_CUDNN="${OFFICIAL_OF[cudnn]}"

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
# cuDNN 是【可选】依赖：找不到官方 libcudnn.so.9 时**不失败**，
# 只是少构建一个产物（CMake 侧同样会跳过）。与前三个库的处理**故意不同**。
HAVE_CUDNN=1
if [ -z "$OFFICIAL_CUDNN" ]; then
  HAVE_CUDNN=0
  warn "找不到官方 libcudnn.so.9 → 本轮【不构建】libcudnn.so.9 产物"
  info "  可用 OPENCUDA_OFFICIAL_CUDNN 指定绝对路径"
fi

# 本轮**实际**构建的产物清单（cuDNN 缺失时少一个）。
# PRODUCTS 是「本项目的四个产物」的**完整清单**（文档用），
# BUILD_PRODUCTS 是「这一轮真的产出」的（脚本用）。
BUILD_PRODUCTS="$PRODUCTS"
if [ "$HAVE_CUDNN" != "1" ]; then
  BUILD_PRODUCTS="libcudart.so.13 libcublas.so.13 libcublasLt.so.13"
fi

info "仓库      : $ROOT"
info "构建目录  : $BUILD_DIR"
info "官方 cudart  : $OFFICIAL_CUDART"
info "官方 cublas  : $OFFICIAL_CUBLAS"
info "官方 cublasLt: $OFFICIAL_CUBLASLT"
info "官方 cudnn  : ${OFFICIAL_CUDNN:-(未找到 → 跳过该产物)}"
echo

# ── 1. configure ────────────────────────────────────────────────────────────
# ⚠️ **不带任何 -D**：CMake 的 find_path / find_file 在缓存变量已存在时跳过搜索，
#    预置空串会让自动探测变成死代码（见 CMakeLists.txt 里的说明与 SA-0007 的 pitfalls）。
#
# ⚠️ **唯一的例外是 cuDNN**：它的头文件**不在 CUDA toolkit 里**（只在 pip 包
#    nvidia/cudnn/include），探测路径与前三个库不同 → 显式传给 CMake，
#    避免「CMake 探测不到 → 静默跳过 cuDNN 产物」。
info "=== 1. configure ==="
_configure_args=()
if [ "$HAVE_CUDNN" = "1" ]; then
  _cudnn_inc="$(dirname "$(dirname "$OFFICIAL_CUDNN")")/include"
  if [ -f "$_cudnn_inc/cudnn.h" ]; then
    _configure_args+=(-DOPENCUDA_OFFICIAL_CUDNN="$OFFICIAL_CUDNN"
                      -DOPENCUDA_CUDNN_INCLUDE_DIR="$_cudnn_inc")
    info "  cuDNN：官方库=$OFFICIAL_CUDNN 头文件=$_cudnn_inc"
  else
    warn "官方 libcudnn.so.9 找到了，但同级的 include/cudnn.h 不存在 → 跳过 cuDNN 产物"
    info "  查过：$_cudnn_inc/cudnn.h"
    HAVE_CUDNN=0
    BUILD_PRODUCTS="libcudart.so.13 libcublas.so.13 libcublasLt.so.13"
  fi
fi
if ! cmake -S "$ROOT" -B "$BUILD_DIR" -G Ninja "${_configure_args[@]}"; then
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

for art in $BUILD_PRODUCTS; do
  if [ ! -f "$BUILD_DIR/$art" ]; then
    fail "产物不存在: $BUILD_DIR/$art"
    exit 1
  fi
done

# ── 3. 准备改名副本（官方原件保持不动）────────────────────────────────────────
# 顺序不可颠倒（AGENTS.md §5.3）：先造改名副本，再替换。
#
# 四个库**一起**准备（不是四个独立调用）：
#   prepare_real_libs.py 的 `plan_library_set` 会据**本轮处理的库集合**自动推导
#   DT_NEEDED 的改写表 —— 官方 libcublas.so.13 NEEDED libcublasLt.so.13，
#   若分开准备，libcuBL 的 NEEDED 会指向**原版** libcublasLt.so.13 →
#   进程里出现两份 Lt 实现（假绿风险，AGENTS.md §5.3 明确警告过）。
#
# ⚠️ cuDNN 官方 libcudnn.so.9 的 NEEDED 里**没有**任何 CUDA 库
#    （实测：只有 libdl / libpthread / librt / libstdc++ / libm / libgcc_s / libc）
#    → 不涉及跨库改名 → 但**仍要一起造**（集合语义统一，避免以后加了依赖再改）。
info "=== 3. 准备改名副本（DT_SONAME → libcuRT/libcuBL/libcuBLt/libcuDN） ==="
#
# ⚠️ **官方 cuBLASLt 有 541 MB**（实测）→ 每轮重拷一次要花掉几十秒。
#    改名副本是**官方原件的确定性改写**（只改 DT_SONAME / DT_NEEDED），
#    官方原件没变 → 副本也不用变。所以默认**复用**已有的，
#    只有「副本缺失 / 清单不全 / 官方原件的 sha256 变了」才重做。
#    强制重做：OPENCUDA_REPREPARE_REAL=1
#
# 复用判据（清单 + 每个 .real 都在，且清单里的 soname 齐全）。
_manifest="$REAL_DIR/real_libs.manifest"
_reuse=1
if [ "${OPENCUDA_REPREPARE_REAL:-0}" = "1" ]; then
  _reuse=0
  info "OPENCUDA_REPREPARE_REAL=1 → 强制重做"
elif [ ! -f "$_manifest" ]; then
  _reuse=0
else
  for _s in $BUILD_PRODUCTS; do
    if ! grep -q "^$_s " "$_manifest"; then _reuse=0; break; fi
    if [ ! -f "$REAL_DIR/$_s.real" ]; then _reuse=0; break; fi
  done
fi

if [ "$_reuse" = "1" ]; then
  pass "改名副本已就绪（复用；OPENCUDA_REPREPARE_REAL=1 可强制重做）: $REAL_DIR"
else
  rm -rf "$REAL_DIR"; mkdir -p "$REAL_DIR"
  _prep_args=(
    --lib "$OFFICIAL_CUDART"    --new-soname libcuRT.so.13
    --lib "$OFFICIAL_CUBLAS"    --new-soname libcuBL.so.13
    --lib "$OFFICIAL_CUBLASLT"  --new-soname libcuBLt.so.13
  )
  # ⚠️ 新 soname 的长度必须 ≤ 原名（DT_STRTAB 不重定位）：
  #    `libcudnn.so.9` = 14 字节 → `libcuDN.so.9` = 14 字节 ✓（刚好等长）
  if [ "$HAVE_CUDNN" = "1" ]; then
    _prep_args+=(--lib "$OFFICIAL_CUDNN" --new-soname libcuDN.so.9)
  fi
  if ! python3 "$ROOT/tools/forward/prepare_real_libs.py" \
        "${_prep_args[@]}" --out-dir "$REAL_DIR" --verify; then
    fail "prepare_real_libs 失败"
    exit 1
  fi
  pass "改名副本就绪: $REAL_DIR"
fi
echo

# ── 3b. cuDNN 的子库链接（$ORIGIN 解析）──────────────────────────────────────
#
# ⚠️ **这一段是 cuDNN 特有的，前三个库不需要**（实测踩出来的）：
#
#   官方 libcudnn.so.9 只有 **129 KB** —— 它是个**调度壳**，真正的算子在
#   同目录的子库里（libcudnn_ops.so.9 / libcudnn_graph.so.9 / libcudnn_cnn.so.9 /
#   libcudnn_adv.so.9 / libcudnn_ext.so.9 / libcudnn_heuristic.so.9 /
#   libcudnn_engines_*.so.9），**运行时 dlopen** 进来（不是 DT_NEEDED）。
#   实测（strings + LD_DEBUG=libs）：它按
#       libcudnn_graph.so.9.24.0 → libcudnn_graph.so.9.24 → libcudnn_graph.so.9
#   的顺序试，前两个找不到就试第三个。
#
#   它的 RPATH 是 **$ORIGIN** → $ORIGIN = 改名区 → **子库不在改名区** →
#   加载器退到 ld.so.cache → 找不到 → **cuDNN 直接 abort()**（实测：
#   进程 Aborted，不是报错返回）。
#
#   → 必须把原件同目录的子库**符号链接**进改名区（与 prepare_real_libs.py
#     对 DT_NEEDED 同级依赖做的处理同一思路，但子库是**运行时 dlopen** 的，
#     不在 DT_NEEDED 里 → prepare_real_libs.py 看不到它们）。
#
#   链接目标用**绝对路径**指向原件 → 副本的 $ORIGIN 解析到与原件**同一文件**
#   （避免混用 apt / pip 两份构建，见 ADR-001 §5.5）。
if [ "$HAVE_CUDNN" = "1" ]; then
  _cudnn_src_dir="$(dirname "$OFFICIAL_CUDNN")"
  _cudnn_linked=0
  for _f in "$_cudnn_src_dir"/libcudnn_*.so*; do
    [ -f "$_f" ] || continue
    _base="$(basename "$_f")"
    [ -e "$REAL_DIR/$_base" ] && continue
    ln -s "$_f" "$REAL_DIR/$_base" && _cudnn_linked=$((_cudnn_linked+1))
  done
  if [ "$_cudnn_linked" -gt 0 ]; then
    pass "cuDNN 子库链接就绪（$_cudnn_linked 个 → $REAL_DIR；否则改名副本会 abort）"
  else
    info "cuDNN 子库链接：无需新建（$REAL_DIR 里已有）"
  fi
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
# 把官方原件的 sha256 落到 $BUILD_DIR/official.sha256，
# 差分/集成测试跑完后再比对一次 → 证明「替换 → 还原」没有留下痕迹。
OFFICIAL_SHA="$BUILD_DIR/official.sha256"
sha256sum "$OFFICIAL_CUDART" "$OFFICIAL_CUBLAS" "$OFFICIAL_CUBLASLT" \
  ${OFFICIAL_CUDNN:+"$OFFICIAL_CUDNN"} > "$OFFICIAL_SHA"
info "  官方原件 sha256 基线 → $OFFICIAL_SHA"
cat "$OFFICIAL_SHA" | sed 's/^/    /'
echo

declare -A ART_EXPORTS
# 「可被替换的库」清单（依赖面检查用；见下面 ADR-002 那段注释）。
_replaceable="libcudart.so.13 libcublas.so.13 libcublasLt.so.13 libcudnn.so.9 libcufft.so.12 libcurand.so.10 libcusparse.so.12 libcufile.so.0 libnvrtc.so.13"
for art in $BUILD_PRODUCTS; do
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
      if nm -D --defined-only "$ART" | awk '$2=="T"||$2=="W"{n=$3; sub(/@@?.*/,"",n); if (n ~ /^cudnn/) print n}' | grep -q .; then
        fail "  libcudart.so.13 导出了 cudnn 符号 —— 与 libcudnn.so.9 的导出集重叠"
        exit 1
      fi
      pass "  未混入 cublas / cudnn 符号"
      ;;
    libcudnn.so.9)
      # cuDNN 的导出集**必须**只含 cudnn* —— 与另外三个产物都不重叠。
      # 官方实测：libcudnn.so.9 导出 232 个符号，**全部**是 cudnn* 前缀。
      if nm -D --defined-only "$ART" | awk '$2=="T"||$2=="W"{n=$3; sub(/@@?.*/,"",n); if (n !~ /^cudnn/ && n !~ /^opencuda_/) print n}' | grep -q .; then
        fail "  libcudnn.so.9 导出了非 cudnn* / 非 opencuda_* 的符号 —— 与其它三个产物重叠"
        exit 1
      fi
      pass "  未混入非 cudnn* 的符号"
      ;;
  esac

  # ── 守卫：改名副本的源必须是【官方原件】，不能是我们自己的产物 ──────────
  #
  # ⚠️ **实测踩过，症状极具误导性**（SA-0023）：
  #   若源文件**已经是我们自己的产物**（比如「先替换、后准备」的顺序颠倒），
  #   改名副本就变成**我们自己的副本** → 转发层 dlopen 到自己 → 桩再转发
  #   → **无限递归 → 栈溢出 → SIGSEGV**（无任何错误信息，极难定位）。
  _real_copy="$REAL_DIR/$art.real"
  if [ -f "$_real_copy" ] \
     && [ "$(sha256sum "$_real_copy" | awk '{print $1}')" = "$(sha256sum "$ART" | awk '{print $1}')" ]; then
    fail "  改名副本 $_real_copy 与我们的产物同哈希 —— 准备阶段用的源【已被替换】"
    fail "  -> 顺序必须是「先 prepare（源=官方原件）-> 再替换」，否则转发层会指向自己"
    exit 1
  fi
  pass "  改名副本的源确为官方原件"

  # ── 依赖面检查（ADR-002 的硬约束）───────────────────────────────────────
  # 我们的产物**不得** NEEDED 任何「可被替换的库」
  # （libcudart / libcublas / libcublasLt / libcudnn / …）。
  # 理由（ADR-002 §3）：一旦 NEEDED 了，动态链接器会把**某个**那份拉进进程 →
  # 差分的隔离检查判 FAIL（SA-0018 的判据：官方原件混进进程）。
  # 官方 libcudnn.so.9 的 NEEDED 实测只有系统库
  # （libdl / libpthread / librt / libstdc++ / libm / libgcc_s / libc）→ 我们同形。
  _bad_needed=""
  for _dep in $(readelf -d "$ART" | grep -oP 'Shared library: \[\K[^\]]+'); do
    for _r in $_replaceable; do
      if [ "$_dep" = "$_r" ]; then
        _bad_needed="$_bad_needed $_dep"
      fi
    done
  done
  if [ -n "$_bad_needed" ]; then
    fail "  $art 的 DT_NEEDED 里出现了【可被替换的库】：$_bad_needed"
    fail "  -> ADR-002 的硬约束：产物一旦 NEEDED 它，加载器会把官方那份拉进进程"
    exit 1
  fi
  pass "  依赖面干净（未 NEEDED 任何可被替换的库）"

  # 记下导出符号集，最后做**两两交集**检查。
  ART_EXPORTS[$art]="/tmp/.opencuda_exports_$(basename "$art").txt"
  nm -D --defined-only "$ART" | awk '$2=="T"||$2=="W"{print $3}' | sed 's/@@.*//' | sort -u > "${ART_EXPORTS[$art]}"
done

# 两两交集必须为空（各产物的导出符号集互不重叠）。
#
# ⚠️ **必须检查【所有】两两组合**，不能只比相邻的两个：
#    只比相邻（A∩B、B∩C）**漏掉** A∩C —— 三个产物时就已经是漏洞，
#    四个产物时组合数从 3 涨到 6，漏检概率更大。
#    （本条是 M3 新增第四个产物时补上的：SA-0017 的版本只比相邻两对。）
info "--- 导出符号集两两交集检查（全组合） ---"
_art_list=($BUILD_PRODUCTS)
_n=${#_art_list[@]}
_checked=0
for ((_i=0; _i<_n; _i++)); do
  for ((_j=_i+1; _j<_n; _j++)); do
    _a="${_art_list[$_i]}"; _b="${_art_list[$_j]}"
    _dup=$(comm -12 "${ART_EXPORTS[$_a]}" "${ART_EXPORTS[$_b]}" | head -5)
    if [ -n "$_dup" ]; then
      fail "  $_a 与 $_b 的导出符号集重叠："
      printf '        %s\n' "$_dup" >&2
      exit 1
    fi
    pass "  $_a ∩ $_b = ∅"
    _checked=$((_checked+1))
  done
done
info "  已检查 $_checked 对组合（$((_n * (_n - 1) / 2)) 对应全组合）"
echo

# ── 6. 摆到差分框架期望的产物目录 ────────────────────────────────────────────
# 差分框架会把该目录下的**所有文件**复制成「被测侧」→ 这里只放产物本身。
info "=== 6. 摆到差分框架的产物目录 ==="
rm -rf "$STAGE_DIR"; mkdir -p "$STAGE_DIR"
for art in $BUILD_PRODUCTS; do
  cp "$BUILD_DIR/$art" "$STAGE_DIR/"
  pass "$STAGE_DIR/$art（差分框架用 OPENCUDA_IMPL_LIB_DIR 指到这里）"
done
echo

echo "================================================================"
echo " 构建完成"
echo "   产物      : $BUILD_DIR/{libcudart,libcublas,libcublasLt}.so.13"
if [ "$HAVE_CUDNN" = "1" ]; then
  echo "               $BUILD_DIR/libcudnn.so.9"
fi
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
