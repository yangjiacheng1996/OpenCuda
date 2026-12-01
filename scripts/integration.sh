#!/usr/bin/env bash
# OpenCuda · 端到端集成测试
#
# 回答唯一的问题 ——
#   「我们的三个产物顶替了官方之后，框架跑出来的东西是不是一模一样？」
#
# 设计（遵循 AGENTS.md §8.3「替换只在专用目录进行」「永不替换宿主与系统的 CUDA 库」）：
#   ~/opencuda-venv        = 官方基线侧，**全程一个字节都不动**
#   ~/opencuda-venv-impl   = 本实现侧（复制品），在其 pip 落位里原地替换
#
# 顺序不可颠倒（§5.3）：
#   ① prepare_real_libs：把【本实现侧】的官方原件复制成改名副本（官方原件保持不动）
#   ② 原地替换：本实现侧的 pip 落位 libcudart.so.13 / libcublas.so.13 /
#      libcublasLt.so.13 → 我们的三个产物
#   ③ 跑基线：本实现侧的 venv 跑模型，与提交的官方基线逐位比对
#   ④ 两侧各跑一次，逐位比对输出摘要
#   ⑤ 复核官方原件指纹未变
#
# **为什么三个库必须一起替换**（M2 / SA-0017）：
#   框架 libtorch_cuda.so 的 NEEDED 是
#       libcudart.so.13 · libcublas.so.13 · libcublasLt.so.13
#   只替换其中一个 → 其余两个仍指向官方 → 进程里两套实现并存，
#   差分结论会掺进「一半官方、一半我们」的噪声。
#   同理，**改名副本也必须三个一起造**：官方 libcublas.so.13 NEEDED
#   libcublasLt.so.13，若分开造，libcuBL 的 NEEDED 会指向**原版** Lt →
#   进程里两份 Lt 实现 → 差分变成「官方 vs 官方」→ 永远全绿（假绿）。
#
# 用法：
#   bash scripts/integration.sh                          # 用默认产物路径
#   ART=/path/to/libcudart.so.13 bash scripts/integration.sh   # 只换 cudart（其余仍替换）
#   BUILD_DIR=~/opencuda-build-multi bash scripts/integration.sh
#   OPENCUDA_MODEL=xxx bash scripts/integration.sh        # 换模型
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OFF_VENV="${OFF_VENV:-$HOME/opencuda-venv}"
IMP_VENV="${IMP_VENV:-$HOME/opencuda-venv-impl}"
REAL_DIR="${REAL_DIR:-$HOME/opencuda-cuda-real}"
BUILD_DIR="${BUILD_DIR:-$HOME/opencuda-build}"

# ── 三个产物 + 它们在 pip 落位里的相对路径 ─────────────────────────────────
# 顺序有意义：改名副本的 NEEDED 改写靠**集合**推导，不依赖顺序。
PRODUCTS="libcudart.so.13 libcublas.so.13 libcublasLt.so.13"
REL_ROOT="lib/python3.12/site-packages/nvidia/cu13/lib"

# 产物路径：默认在 $BUILD_DIR 根下（build.sh 的输出位置）。
# ART 保留为**只覆盖 libcudart** 的后门（历史用法），其余两个走默认。
_cudart_art="${ART:-$BUILD_DIR/libcudart.so.13}"
declare -A ART_OF
ART_OF[libcudart.so.13]="${_cudart_art}"
ART_OF[libcublas.so.13]="${ART_CUBLAS:-$BUILD_DIR/libcublas.so.13}"
ART_OF[libcublasLt.so.13]="${ART_CUBLASLT:-$BUILD_DIR/libcublasLt.so.13}"

# 产物 → 改名副本的新 soname（prepare_real_libs.py 用的表，见其 _NEW_SONAMES）。
declare -A NEW_SONAME_OF
NEW_SONAME_OF[libcudart.so.13]="libcuRT.so.13"
NEW_SONAME_OF[libcublas.so.13]="libcuBL.so.13"
NEW_SONAME_OF[libcublasLt.so.13]="libcuBLt.so.13"

pass() { printf '[ OK ] %s\n' "$*"; }
fail() { printf '[FAIL] %s\n' "$*" >&2; }
info() { printf '[INFO] %s\n' "$*"; }

cleanup() {
  info "清理本实现侧 venv（官方侧始终未动）"
  rm -rf "$IMP_VENV" "$REAL_DIR"
}
trap cleanup EXIT

echo "================================================================"
echo " OpenCuda · 端到端集成测试"
echo "================================================================"
info "仓库       : $ROOT"
info "官方 venv  : $OFF_VENV"
info "本实现 venv: $IMP_VENV"
for p in $PRODUCTS; do
  info "我们的产物 : ${ART_OF[$p]}"
done
echo

# ── 0. 前置：产物与官方原件的指纹 ───────────────────────────────────────
info "=== 0. 取指纹 ==="
declare -A OFF_SHA_BEFORE
declare -A ART_SHA
for p in $PRODUCTS; do
  off="$OFF_VENV/$REL_ROOT/$p"
  art="${ART_OF[$p]}"
  [ -f "$art" ] || { fail "产物不存在: $art"; exit 1; }
  [ -f "$off" ] || { fail "官方库不存在: $off"; exit 1; }
  OFF_SHA_BEFORE[$p]=$(sha256sum "$off" | awk '{print $1}')
  ART_SHA[$p]=$(sha256sum "$art" | awk '{print $1}')
  info "  $p"
  info "    官方原件 sha256 = ${OFF_SHA_BEFORE[$p]}"
  info "    我们的产物 sha256 = ${ART_SHA[$p]}"
  if [ "${OFF_SHA_BEFORE[$p]}" = "${ART_SHA[$p]}" ]; then
    fail "产物与官方原件同哈希（$p）—— 替换将是空操作"
    exit 1
  fi
done
pass "三个产物与官方原件确实不同"

# ── 1. 复制 venv 作为「本实现侧」专用目录 ─────────────────────────────────
info "=== 1. 复制 venv（专用目录；官方侧不动） ==="
rm -rf "$IMP_VENV"
if ! cp -a "$OFF_VENV" "$IMP_VENV"; then fail "复制 venv 失败"; exit 1; fi
pass "已复制到 $IMP_VENV（$(du -sh "$IMP_VENV" | cut -f1)）"

# ── 2. ① 先造改名副本（官方原件不动） ────────────────────────────────────
# **三个库一起造** —— NEEDED 改写表按集合推导（见文件头的说明）。
info "=== 2. ① 造改名副本（DT_SONAME → libcuRT/libcuBL/libcuBLt） ==="
rm -rf "$REAL_DIR"; mkdir -p "$REAL_DIR"
_prep_args=()
for p in $PRODUCTS; do
  _prep_args+=(--lib "$IMP_VENV/$REL_ROOT/$p" --new-soname "${NEW_SONAME_OF[$p]}")
done
if ! python3 "$ROOT/tools/forward/prepare_real_libs.py" \
      "${_prep_args[@]}" --out-dir "$REAL_DIR" --verify > /tmp/opencuda_prepare.log 2>&1; then
  fail "prepare_real_libs 失败"; sed 's/^/  /' /tmp/opencuda_prepare.log; exit 1
fi
sed 's/^/  /' /tmp/opencuda_prepare.log
for p in $PRODUCTS; do
  real="$REAL_DIR/$p.real"
  [ -f "$real" ] || { fail "改名副本不存在: $real"; exit 1; }
  info "  $p.real  DT_SONAME = $(readelf -d "$real" | grep -oP 'SONAME.*\[\K[^\]]+')"
done
pass "三个改名副本就绪"

# ── 3. ② 原地替换本实现侧的 pip 落位 ─────────────────────────────────────
info "=== 3. ② 原地替换本实现侧的 pip 落位 ==="
for p in $PRODUCTS; do
  imp="$IMP_VENV/$REL_ROOT/$p"
  cp "${ART_OF[$p]}" "$imp"
  new_sha=$(sha256sum "$imp" | awk '{print $1}')
  if [ "$new_sha" != "${ART_SHA[$p]}" ]; then fail "替换后哈希不符（$p）"; exit 1; fi
  pass "  $p 已替换（sha256 = $new_sha）"
done

# ── 4. ③ 跑基线（本实现侧） ──────────────────────────────────────────────
info "=== 4. ③ 跑基线（本实现侧） ==="
cd "$ROOT"
OPENCUDA_VENV="$IMP_VENV" OPENCUDA_REAL_LIB_DIR="$REAL_DIR" \
  bash tests/models/run_baseline.sh --check --print > /tmp/opencuda_impl_base.log 2>&1
IMPL_RC=$?
sed 's/^/  /' /tmp/opencuda_impl_base.log | tail -30
if [ "$IMPL_RC" -ne 0 ]; then fail "本实现侧基线未通过（rc=$IMPL_RC）"; fi
pass "本实现侧基线与官方基线逐位一致"

# ── 5. ④ 官方侧复跑，确认环境本身没被污染 ────────────────────────────────
info "=== 5. ④ 官方侧复跑（确认未被污染） ==="
OPENCUDA_VENV="$OFF_VENV" bash tests/models/run_baseline.sh --check > /tmp/opencuda_off_base.log 2>&1
OFF_RC=$?
if [ "$OFF_RC" -eq 0 ]; then
  pass "官方侧基线仍然逐位一致（环境未被污染）"
else
  fail "官方侧基线失败（rc=$OFF_RC）"; sed 's/^/  /' /tmp/opencuda_off_base.log | tail -20
fi

# ── 6. 官方原件指纹复核（全程未动） ───────────────────────────────────────
info "=== 6. 官方原件指纹复核 ==="
SHA_SAME=yes
for p in $PRODUCTS; do
  off="$OFF_VENV/$REL_ROOT/$p"
  after=$(sha256sum "$off" | awk '{print $1}')
  info "  $p  sha256 (后) = $after"
  if [ "$after" != "${OFF_SHA_BEFORE[$p]}" ]; then
    fail "官方原件被改了（$p）！"
    SHA_SAME=no
  fi
done
[ "$SHA_SAME" = "yes" ] && pass "三个官方原件全程未被触碰"

echo
echo "================================================================"
if [ "$IMPL_RC" -eq 0 ] && [ "$OFF_RC" -eq 0 ] && [ "$SHA_SAME" = "yes" ]; then
  echo " 端到端集成测试通过"
  echo "   · 本实现侧（我们的三个 .so 顶替官方）与官方基线逐位一致"
  echo "   · 官方侧环境未被污染"
  echo "   · 三个官方原件 sha256 全程未变"
  echo "================================================================"
  exit 0
else
  echo " 端到端集成测试未通过（impl=$IMPL_RC off=$OFF_RC sha_same=$SHA_SAME）"
  echo "================================================================"
  exit 1
fi
