#!/usr/bin/env bash
#
# OpenCuda · M2 第二阶段验收（自研 GEMM）
#
# 这是 **PM 侧**的验收脚本（AGENTS.md §1.5 第 8–9 步 + §1.8 测试协调协议）。
# 与 Sub Agent 的「单元测试」是**两回事**：
#   * Agent 只能跑**纯单元测试**（R5：差分/集成测试是 PM 的排他权）；
#   * 本脚本跑**差分**与**端到端**，并且**串行**（R7）。
#
# 它检查的是**一组判据**，不是一个「跑通了」：
#   1. 构建：零错误零警告；单元测试全绿
#   2. **依赖面**：产物**没有**新增任何 NEEDED（ADR-002 的硬约束）
#   3. 导出面：三个产物的导出符号集两两交集 = ∅；同名版本节点在位
#   4. 差分：cuBLAS 侧 42/42 · 386/386 PASS
#   5. **反证**：把官方原件放进产物目录 → 必须**拒绝产出**（退出码 5）
#   6. 端到端：三个产物一起顶替官方 → ResNet-50 与官方基线**逐位一致**
#   7. 官方原件指纹：全程未变
#
# 用法：
#   BUILD_DIR=~/opencuda-build-multi bash scripts/accept_m2_gemm.sh
#   BUILD_DIR=... bash scripts/accept_m2_gemm.sh --skip-integration   # 只跑 1–5
#
# 退出码：0 = 全部通过；非 0 = 有判据没过（逐条打印原因）。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$HOME/opencuda-build-multi}"
SKIP_INTEGRATION=0
for a in "$@"; do
  case "$a" in
    --skip-integration) SKIP_INTEGRATION=1 ;;
    *) echo "未知参数: $a" >&2; exit 2 ;;
  esac
done

PRODUCTS="libcudart.so.13 libcublas.so.13 libcublasLt.so.13"
FAILURES=0

step() { printf '\n\033[1m=== %s ===\033[0m\n' "$*"; }
ok()   { printf '  [ OK ] %s\n' "$*"; }
bad()  { printf '  [FAIL] %s\n' "$*" >&2; FAILURES=$((FAILURES + 1)); }
info() { printf '  [INFO] %s\n' "$*"; }
dim()  { printf '         %s\n' "$*"; }

# ── 1. 构建 + 单元测试 ─────────────────────────────────────────────────────
step "1. 构建 + 单元测试"
if BUILD_DIR="$BUILD_DIR" bash "$ROOT/scripts/build.sh" > /tmp/opencuda_accept_build.log 2>&1; then
  ok "构建 + 单元测试通过（日志：/tmp/opencuda_accept_build.log）"
  grep -E '单元测试：通过' /tmp/opencuda_accept_build.log | sed 's/^/         /'
else
  bad "构建或单元测试失败（看 /tmp/opencuda_accept_build.log）"
  tail -30 /tmp/opencuda_accept_build.log | sed 's/^/         /'
fi

# ── 2. 依赖面：不得新增任何 NEEDED（ADR-002）────────────────────────────────
#
# 规则（不是基线比对，是**规则**）：
#   * 我们的产物**不得**依赖任何一个「可被替换的库」
#     （libcudart.so.13 / libcublas*.so.13 / libcudnn.so.9 / …）——
#     依赖它们就意味着「进程里会有第二份」或「隔离检查会 FAIL」；
#   * 尤其 **cuBLAS / cuBLASLt 产物绝不能 NEED libcudart.so.13**：
#     那正是 ADR-002 否决掉的「运行时 API」路线的标志。
step "2. 依赖面（ADR-002 的硬约束）"
REPLACEABLE="libcudart.so.13 libcublas.so.13 libcublasLt.so.13 libcudnn.so.9 libcufft.so.12 libcurand.so.10 libcusparse.so.12 libcusolver.so.12 libnccl.so.2"
for art in $PRODUCTS; do
  f="$BUILD_DIR/$art"
  [ -f "$f" ] || { bad "产物不存在：$f"; continue; }
  needed=$(readelf -d "$f" 2>/dev/null | grep -oP 'NEEDED.*\[\K[^\]]+')
  echo "  $art:"
  echo "$needed" | sed 's/^/         NEEDED /'
  hits=""
  for r in $REPLACEABLE; do
    if echo "$needed" | grep -qx "$r"; then
      [ "$art" = "$r" ] && continue          # 自己依赖自己不算
      hits="$hits $r"
    fi
  done
  if [ -n "$hits" ]; then
    bad "  $art 依赖了可被替换的库：$hits"
    dim "→ 说明实现里引入了第二套运行时，会破坏隔离（ADR-002 §3）"
  else
    ok "  $art 未依赖任何可被替换的库"
  fi
done

# ── 3. 导出面 ──────────────────────────────────────────────────────────────
step "3. 导出面（soname / 版本节点 / 导出集互不重叠）"
declare -A EXPORTS
for art in $PRODUCTS; do
  f="$BUILD_DIR/$art"
  [ -f "$f" ] || continue
  soname=$(readelf -d "$f" | grep -oP 'SONAME.*\[\K[^\]]+')
  [ "$soname" = "$art" ] && ok "  $art 的 DT_SONAME 正确" || bad "  $art 的 DT_SONAME 是 $soname"
  if readelf -V "$f" | grep -q "Name: $art"; then
    ok "  $art 有同名版本节点"
  else
    bad "  $art 缺少同名版本节点 $art"
  fi
  EXPORTS[$art]="/tmp/.accept_exports_$art.txt"
  nm -D --defined-only "$f" | awk '$2=="T"||$2=="W"{print $3}' | sed 's/@@.*//' | sort -u > "${EXPORTS[$art]}"
done
prev=""
for art in $PRODUCTS; do
  [ -z "${EXPORTS[$art]:-}" ] && continue
  if [ -n "$prev" ]; then
    dup=$(comm -12 "${EXPORTS[$prev]}" "${EXPORTS[$art]}" | head -5)
    if [ -n "$dup" ]; then
      bad "  $prev 与 $art 的导出集重叠：$(echo "$dup" | tr '\n' ' ')"
    else
      ok "  $prev ∩ $art = ∅"
    fi
  fi
  prev="$art"
done

# ── 4. 差分（cuBLAS 侧）────────────────────────────────────────────────────
step "4. 差分（--target cublas）"
if OPENCUDA_IMPL_LIB_DIR="$BUILD_DIR/lib" OPENCUDA_TARGET=cublas \
   bash "$ROOT/tests/differential/run.sh" --target cublas > /tmp/opencuda_accept_diff.log 2>&1; then
  ok "差分 PASS"
  # ⚠️ **数字要从日志里读，不要写死** —— 写死过一次：新增用例后脚本仍打印
  # 上一轮的「42/42 · 386/386」，而真实数字已经是 47/47 · 411/411 → 误导。
  _verdict=$(grep -oE '判定=[A-Z]+ 用例 [0-9]+/[0-9]+ 通过 · 检查项 [0-9]+/[0-9]+ 通过' \
              /tmp/opencuda_accept_diff.log | tail -1)
  if [ -n "$_verdict" ]; then
    echo "         $_verdict"
  else
    warn "日志里没找到判定行 → 数字自己看 /tmp/opencuda_accept_diff.log"
  fi
else
  rc=$?
  bad "差分未通过（退出码 $rc）"
  tail -40 /tmp/opencuda_accept_diff.log | sed 's/^/         /'
fi

# ── 5. 反证：产物目录里放官方原件 → 必须拒绝产出 ───────────────────────────
#
# 这是 SA-0018 建的「产物放错」防线。**这一轮改的是 cuBLASLt 的实现**，
# 所以必须确认这条防线**没有被改坏** ——
# 否则「差分全绿」可能只是因为被测侧其实就是官方代码。
step "5. 反证（产物放错 → 必须退出码 5）"
WRONG_DIR="$(mktemp -d /tmp/opencuda-accept-wrong.XXXXXX)"
VENV="${OPENCUDA_VENV:-/home/lucy/opencuda-venv-diff}"
SP="$VENV/lib/python3.12/site-packages/nvidia/cu13/lib"
if [ -f "$SP/libcublasLt.so.13" ] && [ -f "$SP/libcublas.so.13" ]; then
  cp -f "$SP/libcublasLt.so.13" "$SP/libcublas.so.13" "$WRONG_DIR/"
  OPENCUDA_IMPL_LIB_DIR="$WRONG_DIR" OPENCUDA_TARGET=cublas \
    bash "$ROOT/tests/differential/run.sh" --target cublas > /tmp/opencuda_accept_wrong.log 2>&1
  wrc=$?
  if [ $wrc -eq 5 ]; then
    ok "反证生效：放入官方原件后正确拒绝产出（退出码 5）"
  else
    bad "反证未生效：退出码 $wrc（应为 5）—— 差分结论不可信"
    tail -20 /tmp/opencuda_accept_wrong.log | sed 's/^/         /'
  fi
  rm -rf "$WRONG_DIR"
else
  bad "找不到官方 cuBLAS 落位（$SP）—— 反证没跑成"
fi

# ── 6. 端到端 ──────────────────────────────────────────────────────────────
if [ "$SKIP_INTEGRATION" = "0" ]; then
  step "6. 端到端（三个产物顶替官方 → ResNet-50 逐位比对）"
  if BUILD_DIR="$BUILD_DIR" bash "$ROOT/scripts/integration.sh" > /tmp/opencuda_accept_integ.log 2>&1; then
    ok "端到端通过（逐位一致）"
    tail -12 /tmp/opencuda_accept_integ.log | sed 's/^/         /'
  else
    bad "端到端未通过"
    tail -30 /tmp/opencuda_accept_integ.log | sed 's/^/         /'
  fi
else
  step "6. 端到端 —— 跳过（--skip-integration）"
fi

# ── 7. 官方原件指纹 ────────────────────────────────────────────────────────
step "7. 官方原件指纹（全程未变）"
if [ -f "$BUILD_DIR/official.sha256" ]; then
  while read -r sha path; do
    [ -f "$path" ] || { bad "官方原件不见了：$path"; continue; }
    now=$(sha256sum "$path" | awk '{print $1}')
    if [ "$now" = "$sha" ]; then
      ok "  $(basename "$path") 未变"
    else
      bad "  $(basename "$path") 变了！$sha → $now"
    fi
  done < "$BUILD_DIR/official.sha256"
else
  bad "找不到指纹基线 $BUILD_DIR/official.sha256"
fi

# ── 汇总 ───────────────────────────────────────────────────────────────────
printf '\n============================================================\n'
if [ "$FAILURES" -eq 0 ]; then
  echo " 验收通过 —— 全部判据满足"
  echo "============================================================"
  exit 0
fi
echo " 验收未通过 —— $FAILURES 项判据没过"
echo "============================================================"
exit 1
