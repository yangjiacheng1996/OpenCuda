#!/usr/bin/env bash
# OpenCuda · 端到端集成测试
#
# 回答唯一的问题 ——
#   「我们的 libcudart.so.13 顶替了官方的之后，框架跑出来的东西是不是一模一样？」
#
# 设计（遵循 AGENTS.md §8.3「替换只在专用目录进行」「永不替换宿主与系统的 CUDA 库」）：
#   ~/opencuda-venv        = 官方基线侧，**全程一个字节都不动**
#   ~/opencuda-venv-impl   = 本实现侧（复制品），在其 pip 落位里原地替换
#
# 顺序不可颠倒（§5.3）：
#   ① prepare_real_libs：把【本实现侧】的官方原件复制成改名副本（官方原件保持不动）
#   ② 原地替换：本实现侧的 pip 落位 libcudart.so.13 → 我们的产物
#   ③ 跑基线：本实现侧的 venv 跑模型，与提交的官方基线逐位比对
#   ④ 两侧各跑一次，逐位比对输出摘要
#   ⑤ 复核官方原件指纹未变
#
# 用法：
#   bash scripts/integration.sh                          # 用默认产物路径
#   ART=/path/to/libcudart.so.13 bash scripts/integration.sh
#   OPENCUDA_MODEL=xxx bash scripts/integration.sh        # 换模型
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OFF_VENV="${OFF_VENV:-$HOME/opencuda-venv}"
IMP_VENV="${IMP_VENV:-$HOME/opencuda-venv-impl}"
REAL_DIR="${REAL_DIR:-$HOME/opencuda-cuda-real}"
BUILD_DIR="${BUILD_DIR:-$HOME/opencuda-verify-m1}"
ART="${ART:-$BUILD_DIR/libcudart.so.13}"
OFF_VENV_REL=lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13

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
info "我们的产物 : $ART"
echo

# ── 0. 前置：产物与官方原件的指纹 ───────────────────────────────────────
info "=== 0. 取指纹 ==="
OFF_LIB="$OFF_VENV/$OFF_VENV_REL"
[ -f "$ART" ]     || { fail "产物不存在: $ART"; exit 1; }
[ -f "$OFF_LIB" ] || { fail "官方库不存在: $OFF_LIB"; exit 1; }
OFF_SHA_BEFORE=$(sha256sum "$OFF_LIB" | awk '{print $1}')
ART_SHA=$(sha256sum "$ART" | awk '{print $1}')
info "官方原件 sha256 (前) = $OFF_SHA_BEFORE"
info "我们的产物 sha256  = $ART_SHA"
if [ "$OFF_SHA_BEFORE" = "$ART_SHA" ]; then
  fail "产物与官方原件同哈希 —— 替换将是空操作"
  exit 1
fi
pass "产物与官方原件确实不同"

# ── 1. 复制 venv 作为「本实现侧」专用目录 ─────────────────────────────────
info "=== 1. 复制 venv（专用目录；官方侧不动） ==="
rm -rf "$IMP_VENV"
if ! cp -a "$OFF_VENV" "$IMP_VENV"; then fail "复制 venv 失败"; exit 1; fi
pass "已复制到 $IMP_VENV（$(du -sh "$IMP_VENV" | cut -f1)）"
IMP_LIB="$IMP_VENV/$OFF_VENV_REL"
IMP_SHA_BEFORE=$(sha256sum "$IMP_LIB" | awk '{print $1}')
info "本实现侧官方件 sha256 (替换前) = $IMP_SHA_BEFORE"

# ── 2. ① 先造改名副本（官方原件不动） ────────────────────────────────────
info "=== 2. ① 造改名副本（DT_SONAME → libcuRT.so.13） ==="
rm -rf "$REAL_DIR"; mkdir -p "$REAL_DIR"
if ! python3 "$ROOT/tools/forward/prepare_real_libs.py" \
      --lib "$IMP_LIB" --new-soname libcuRT.so.13 --out-dir "$REAL_DIR" > /tmp/opencuda_prepare.log 2>&1; then
  fail "prepare_real_libs 失败"; sed 's/^/  /' /tmp/opencuda_prepare.log; exit 1
fi
sed 's/^/  /' /tmp/opencuda_prepare.log
REAL_LIB="$REAL_DIR/libcudart.so.13.real"
[ -f "$REAL_LIB" ] || { fail "改名副本不存在"; exit 1; }
info "副本 DT_SONAME = $(readelf -d "$REAL_LIB" | grep -oP 'SONAME.*\[\K[^\]]+')"
pass "改名副本就绪"

# ── 3. ② 原地替换本实现侧的 pip 落位 ─────────────────────────────────────
info "=== 3. ② 原地替换本实现侧的 pip 落位 ==="
cp "$ART" "$IMP_LIB"
NEW_SHA=$(sha256sum "$IMP_LIB" | awk '{print $1}')
info "替换后 sha256 = $NEW_SHA"
if [ "$NEW_SHA" != "$ART_SHA" ]; then fail "替换后哈希不符"; exit 1; fi
pass "替换成功"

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
OFF_SHA_AFTER=$(sha256sum "$OFF_LIB" | awk '{print $1}')
info "官方原件 sha256 (后) = $OFF_SHA_AFTER"
if [ "$OFF_SHA_BEFORE" = "$OFF_SHA_AFTER" ]; then
  pass "官方原件全程未被触碰"
else
  fail "官方原件被改了！"
fi

echo
echo "================================================================"
if [ "$IMPL_RC" -eq 0 ] && [ "$OFF_RC" -eq 0 ] && [ "$OFF_SHA_BEFORE" = "$OFF_SHA_AFTER" ]; then
  echo " 端到端集成测试通过"
  echo "   · 本实现侧（我们的 .so 顶替官方）与官方基线逐位一致"
  echo "   · 官方侧环境未被污染"
  echo "   · 官方原件 sha256 全程未变"
  echo "================================================================"
  exit 0
else
  echo " 端到端集成测试未通过（impl=$IMPL_RC off=$OFF_RC sha_same=$([ "$OFF_SHA_BEFORE" = "$OFF_SHA_AFTER" ] && echo yes || echo no)）"
  echo "================================================================"
  exit 1
fi
