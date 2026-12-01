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
#   $BUILD_DIR/cuda-real/           ← 官方库的「改名副本」（DT_SONAME 已改）
#   $BUILD_DIR/lib/                 ← 差分框架的默认产物目录（见下）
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

# 官方库落位：pip 落位优先（框架真正加载的那份），apt 落位兜底。
OFFICIAL_LIB="${OPENCUDA_OFFICIAL_CUDART:-}"
if [ -z "$OFFICIAL_LIB" ]; then
  for cand in \
    "$HOME/opencuda-venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13" \
    "/usr/local/cuda-13.0/targets/x86_64-linux/lib/libcudart.so.13"; do
    if [ -f "$cand" ]; then OFFICIAL_LIB="$cand"; break; fi
  done
fi

pass() { printf '[ OK ] %s\n' "$*"; }
fail() { printf '[FAIL] %s\n' "$*" >&2; }
info() { printf '[INFO] %s\n' "$*"; }

if [ ! -f "$ROOT/CMakeLists.txt" ]; then
  fail "仓库里没有 CMakeLists.txt —— 这个脚本只能在版本分支上跑（main 是规范分支）"
  exit 1
fi
if [ -z "$OFFICIAL_LIB" ] || [ ! -f "$OFFICIAL_LIB" ]; then
  fail "找不到官方 libcudart.so.13（可用 OPENCUDA_OFFICIAL_CUDART=<路径> 指定）"
  exit 1
fi

info "仓库      : $ROOT"
info "构建目录  : $BUILD_DIR"
info "官方库    : $OFFICIAL_LIB"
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
info "=== 2. build ==="
if ! cmake --build "$BUILD_DIR" -j; then
  fail "构建失败"
  exit 1
fi
pass "构建成功"
echo

ART="$BUILD_DIR/libcudart.so.13"
[ -f "$ART" ] || { fail "产物不存在: $ART"; exit 1; }

# ── 3. 准备改名副本（官方原件保持不动）────────────────────────────────────────
# 顺序不可颠倒（AGENTS.md §5.3）：先造改名副本，再替换。
info "=== 3. 准备改名副本（DT_SONAME → libcuRT.so.13） ==="
rm -rf "$REAL_DIR"; mkdir -p "$REAL_DIR"
if ! python3 "$ROOT/tools/forward/prepare_real_libs.py" \
      --lib "$OFFICIAL_LIB" --new-soname libcuRT.so.13 --out-dir "$REAL_DIR"; then
  fail "prepare_real_libs 失败"
  exit 1
fi
pass "改名副本就绪: $REAL_DIR"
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

# ── 5. 产物体检 ────────────────────────────────────────────────────────────
info "=== 5. 产物体检 ==="
SONAME=$(readelf -d "$ART" | grep -oP 'SONAME.*\[\K[^\]]+')
TOTAL=$(nm -D --defined-only "$ART" | wc -l)
T_COUNT=$(nm -D --defined-only "$ART" | grep -c ' T ' || true)
W_COUNT=$(nm -D --defined-only "$ART" | grep -c ' W ' || true)

info "文件名    : $(basename "$ART")"
info "DT_SONAME : $SONAME"
info "导出符号  : $TOTAL   (强实现 T=$T_COUNT · 弱桩 W=$W_COUNT)"
info "体积      : $(stat -c %s "$ART") 字节"
info "sha256    : $(sha256sum "$ART" | awk '{print $1}')"

if [ "$SONAME" != "libcudart.so.13" ]; then
  fail "DT_SONAME 必须是 libcudart.so.13（实际 $SONAME）"
  exit 1
fi
pass "产物 soname 正确"

# 版本节点：框架的 UND cudaMalloc@libcudart.so.13 带版本号，无同名节点则绑定失败
if readelf -V "$ART" | grep -q 'Name: libcudart.so.13'; then
  pass "版本节点存在（libcudart.so.13）"
else
  fail "缺少同名版本节点"
  exit 1
fi

# ── 6. 摆到差分框架期望的产物目录 ───────────────────────────────────────────
# 差分框架会把该目录下的【所有文件】复制成「被测侧」→ 这里只放产物本身。
info "=== 6. 摆到差分框架的产物目录 ==="
rm -rf "$STAGE_DIR"; mkdir -p "$STAGE_DIR"
cp "$ART" "$STAGE_DIR/"
pass "$STAGE_DIR/libcudart.so.13（差分框架用 OPENCUDA_IMPL_LIB_DIR 指到这里）"

echo
echo "================================================================"
echo " 构建完成"
echo "   产物      : $ART"
echo "   改名副本  : $REAL_DIR"
echo "   差分产物目录: $STAGE_DIR"
echo "   下一步    : bash scripts/run_all.sh --only differential"
echo "================================================================"
