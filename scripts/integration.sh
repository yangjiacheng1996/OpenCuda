#!/usr/bin/env bash
# OpenCuda · 端到端集成测试
#
# 回答唯一的问题 ——
#   「我们的四个产物顶替了官方之后，框架跑出来的东西是不是一模一样？」
#
# 设计（遵循 AGENTS.md §8.3「替换只在专用目录进行」「永不替换宿主与系统的 CUDA 库」）：
#   ~/opencuda-venv        = 官方基线侧，**全程一个字节都不动**
#   ~/opencuda-venv-impl   = 本实现侧（复制品），在其 pip 落位里原地替换
#
# 顺序不可颠倒（§5.3）：
#   ① prepare_real_libs：把【本实现侧】的官方原件复制成改名副本（官方原件保持不动）
#   ② 原地替换：本实现侧的 pip 落位 libcudart.so.13 / libcublas.so.13 /
#      libcublasLt.so.13 / libcudnn.so.9 → 我们的四个产物
#   ③ 跑基线：本实现侧的 venv 跑模型，与提交的官方基线逐位比对
#   ④ 两侧各跑一次，逐位比对输出摘要
#   ⑤ 复核官方原件指纹未变
#
# **为什么四个库必须一起替换**（M2 / SA-0017，M3 扩展到 cuDNN）：
#   框架 libtorch_cuda.so 的 NEEDED 是
#       libcudart.so.13 · libcublas.so.13 · libcublasLt.so.13 · libcudnn.so.9
#   只替换其中一个 → 其余三个仍指向官方 → 进程里两套实现并存，
#   差分结论会掺进「一半官方、一半我们」的噪声。
#   同理，**改名副本也必须四个一起造**：官方 libcublas.so.13 NEEDED
#   libcublasLt.so.13，若分开造，libcuBL 的 NEEDED 会指向**原版** Lt →
#   进程里两份 Lt 实现 → 差分变成「官方 vs 官方」→ 永远全绿（假绿）。
#
# ⚠️ **cuDNN 落在【另一个 pip 目录】里**（不是 nvidia/cu13/lib）：
#   nvidia/cu13/lib   → libcudart / libcublas / libcublasLt …
#   nvidia/cudnn/lib  → libcudnn.so.9 + 它的子库
#   （pip 包名不同：nvidia-cudnn-cu13 vs cuda-toolkit[cublas,cudart,…]）
#   → 每个产物的**相对路径是各自的**，不能共用一个 REL_ROOT。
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

# ── 产物 + 它们在 pip 落位里的相对路径 ─────────────────────────────────────
#
# ⚠️ **从承载清单读**（docs/versions/carriers.toml，共享规范，ADR-007）：
#    加一个新承载库时**不用**改本脚本。
# 顺序有意义：改名副本的 NEEDED 改写靠**集合**推导，不依赖顺序。
eval "$(python3 "$ROOT/tools/forward/carriers.py" --emit-shell 2>/dev/null)"
if [ -z "${OPENCUDA_CARRIER_NAMES:-}" ]; then
  # ⚠️ 这里不能用 fail() —— 它在下面才定义。
  printf '[FAIL] 读不到承载清单（tools/forward/carriers.py --emit-shell 失败）\n' >&2
  exit 1
fi

PRODUCTS=""
for _c in "${OPENCUDA_CARRIER_NAMES[@]}"; do
  PRODUCTS="$PRODUCTS ${OPENCUDA_CARRIER_SONAME[$_c]}"
done
PRODUCTS="${PRODUCTS# }"

# 每个产物在 pip 落位里的相对目录（cuDNN 与其它三个不在同一个目录）。
declare -A REL_OF
for _c in "${OPENCUDA_CARRIER_NAMES[@]}"; do
  REL_OF[${OPENCUDA_CARRIER_SONAME[$_c]}]="lib/python3.12/site-packages/${OPENCUDA_CARRIER_PIP_PATH[$_c]}"
done

# 产物路径：默认在 $BUILD_DIR 根下（build.sh 的输出位置）。
# ART 保留为**只覆盖 libcudart** 的后门（历史用法），其余走默认。
declare -A ART_OF
for _c in "${OPENCUDA_CARRIER_NAMES[@]}"; do
  _son="${OPENCUDA_CARRIER_SONAME[$_c]}"
  _var="ART_$(echo "$_c" | sed 's/^lib//' | tr '[:lower:]' '[:upper:]')"
  ART_OF[$_son]="${!_var:-$BUILD_DIR/$_son}"
done
# 历史用法：ART 只覆盖 libcudart（其它 ART_* 变量仍可用）。
ART_OF[libcudart.so.13]="${ART:-$BUILD_DIR/libcudart.so.13}"

# 产物 → 改名副本的新 soname（**从清单读**；prepare_real_libs.py 用的是同一张表）。
declare -A NEW_SONAME_OF
for _c in "${OPENCUDA_CARRIER_NAMES[@]}"; do
  NEW_SONAME_OF[${OPENCUDA_CARRIER_SONAME[$_c]}]="${OPENCUDA_CARRIER_NEW_SONAME[$_c]}"
done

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
  off="$OFF_VENV/${REL_OF[$p]}/$p"
  art="${ART_OF[$p]}"
  [ -f "$art" ] || { fail "产物不存在: $art"; exit 1; }
  [ -f "$off" ] || { fail "官方库不存在: $off"; exit 1; }
  OFF_SHA_BEFORE[$p]=$(sha256sum "$off" | awk '{print $1}')
  ART_SHA[$p]=$(sha256sum "$art" | awk '{print $1}')
  info "  $p  (${REL_OF[$p]})"
  info "    官方原件 sha256 = ${OFF_SHA_BEFORE[$p]}"
  info "    我们的产物 sha256 = ${ART_SHA[$p]}"
  if [ "${OFF_SHA_BEFORE[$p]}" = "${ART_SHA[$p]}" ]; then
    fail "产物与官方原件同哈希（$p）—— 替换将是空操作"
    exit 1
  fi
done
pass "四个产物与官方原件确实不同"

# ── 1. 复制 venv 作为「本实现侧」专用目录 ─────────────────────────────────
info "=== 1. 复制 venv（专用目录；官方侧不动） ==="
rm -rf "$IMP_VENV"
if ! cp -a "$OFF_VENV" "$IMP_VENV"; then fail "复制 venv 失败"; exit 1; fi
pass "已复制到 $IMP_VENV（$(du -sh "$IMP_VENV" | cut -f1)）"

# ── 2. ① 先造改名副本（官方原件不动） ────────────────────────────────────
# **四个库一起造** —— NEEDED 改写表按集合推导（见文件头的说明）。
info "=== 2. ① 造改名副本（DT_SONAME → libcuRT/libcuBL/libcuBLt/libcuDN） ==="
rm -rf "$REAL_DIR"; mkdir -p "$REAL_DIR"
_prep_args=()
for p in $PRODUCTS; do
  _prep_args+=(--lib "$IMP_VENV/${REL_OF[$p]}/$p" --new-soname "${NEW_SONAME_OF[$p]}")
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
pass "四个改名副本就绪"

# ── 2a. 守卫：改名副本的源必须是【官方原件】，不能是我们自己的产物 ──────────
#
# ⚠️ **这个坑实测踩过，症状极具误导性**（SA-0023 实测）：
#   若**先替换、再 prepare**（顺序颠倒），prepare 拿到的「官方原件」其实
#   **已经是我们自己的产物** → 改名副本变成**我们自己的副本**
#   → 转发层 dlopen 到自己 → 桩再转发 → **无限递归 → 栈溢出 → SIGSEGV**。
#   症状：进程无任何错误信息直接崩（不是「库找不到」），极难定位。
#   正确顺序（AGENTS.md §5.3）：**先 prepare（源 = 官方原件）→ 再替换**。
for p in $PRODUCTS; do
  _real="$REAL_DIR/$p.real"
  _real_sha=$(sha256sum "$_real" | awk '{print $1}')
  _art_sha=$(sha256sum "${ART_OF[$p]}" | awk '{print $1}')
  if [ "$_real_sha" = "$_art_sha" ]; then
    fail "改名副本 $_real 与我们的产物同哈希 —— 准备阶段用的源【已被替换】"
    fail "  -> 顺序必须是「先 prepare（源=官方原件）-> 再替换」，否则转发层会指向自己"
    fail "  -> 症状是无限递归导致的 SIGSEGV（无错误信息），极难定位"
    exit 1
  fi
done
pass "改名副本的源确为官方原件（与我们的产物哈希不同）"

# ── 2b. cuDNN 的子库链接（$ORIGIN 解析）────────────────────────────────────
#
# ⚠️ **cuDNN 特有**：官方 libcudnn.so.9 只有 129 KB，是个**调度壳** ——
#    真正的算子在同目录的子库里（libcudnn_ops.so.9 / libcudnn_graph.so.9 /
#    libcudnn_cnn.so.9 / libcudnn_adv.so.9 / libcudnn_ext.so.9 /
#    libcudnn_heuristic.so.9 / libcudnn_engines_*.so.9），
#    **运行时 dlopen**（不是 DT_NEEDED → prepare_real_libs.py 看不到它们）。
#    它的 RPATH 是 $ORIGIN → 改名区里没有子库 → **cuDNN 直接 abort()**（实测）。
#    → 把原件同目录的子库符号链接进改名区（指向**本实现侧**的原件）。
_cudnn_src_dir="$IMP_VENV/$REL_ROOT_CUDNN"
_cudnn_linked=0
for _f in "$_cudnn_src_dir"/libcudnn_*.so*; do
  [ -f "$_f" ] || continue
  _base="$(basename "$_f")"
  [ -e "$REAL_DIR/$_base" ] && continue
  ln -s "$_f" "$REAL_DIR/$_base" && _cudnn_linked=$((_cudnn_linked+1))
done
pass "cuDNN 子库链接就绪（$_cudnn_linked 个 → $REAL_DIR；否则改名副本会 abort）"
echo

# ── 3. ② 原地替换本实现侧的 pip 落位 ─────────────────────────────────────
info "=== 3. ② 原地替换本实现侧的 pip 落位 ==="
for p in $PRODUCTS; do
  imp="$IMP_VENV/${REL_OF[$p]}/$p"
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
  off="$OFF_VENV/${REL_OF[$p]}/$p"
  after=$(sha256sum "$off" | awk '{print $1}')
  info "  $p  sha256 (后) = $after"
  if [ "$after" != "${OFF_SHA_BEFORE[$p]}" ]; then
    fail "官方原件被改了（$p）！"
    SHA_SAME=no
  fi
done
[ "$SHA_SAME" = "yes" ] && pass "四个官方原件全程未被触碰"

echo
echo "================================================================"
if [ "$IMPL_RC" -eq 0 ] && [ "$OFF_RC" -eq 0 ] && [ "$SHA_SAME" = "yes" ]; then
  echo " 端到端集成测试通过"
  echo "   · 本实现侧（我们的四个 .so 顶替官方）与官方基线逐位一致"
  echo "   · 官方侧环境未被污染"
  echo "   · 四个官方原件 sha256 全程未变"
  echo "================================================================"
  exit 0
else
  echo " 端到端集成测试未通过（impl=$IMPL_RC off=$OFF_RC sha_same=$SHA_SAME）"
  echo "================================================================"
  exit 1
fi
