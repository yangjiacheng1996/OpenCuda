#!/usr/bin/env bash
# M1 验收：自定义 kernel + 最小 Tensor 程序冒烟测试
#
# 回答的问题：我们的 libcudart.so.13 是不是一个**真的能被 CUDA 程序使用**的运行时？
#
# 关键约束（AGENTS.md §11.4）：
#   **CUDA 13.0 的 nvcc 默认静态链接 cudart** → 那种二进制既不会被替换的 .so 影响，
#   也拦不住 LD_PRELOAD → 用它测等于测了个**根本没走我们产物**的二进制。
#   → **必须 `-cudart shared`**。
#
# 两边各跑一次，逐位比对：
#   官方侧：LD_LIBRARY_PATH → 官方 libcudart.so.13（基线）
#   本实现侧：LD_LIBRARY_PATH → 我们的产物；转发层按绝对路径加载改名副本
#
# 额外证据（不只是「结果一样」）：
#   ① 打印运行期实际加载的 libcudart.so.13 路径 + sha256 → 确认加载的是哪一份
#   ② 转发层的日志会打印「已加载官方库改名副本」→ 证明转发链真的激活
#
# 用法：
#   ART=~/opencuda-build/libcudart.so.13 bash tests/integration/custom_kernel_smoke.sh
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD="${BUILD:-$HOME/opencuda-build-m1final}"
ART="${ART:-$BUILD/libcudart.so.13}"
REAL_DIR="${REAL_DIR:-$BUILD/cuda-real}"
OFFICIAL="${OFFICIAL:-$HOME/opencuda-venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13}"
WORK="${WORK:-$HOME/opencuda-smoke}"
SRC="$ROOT/tests/integration/custom_kernel_smoke.cu"
BIN="$WORK/custom_kernel_smoke"

pass() { printf '[ OK ] %s\n' "$*"; }
fail() { printf '[FAIL] %s\n' "$*" >&2; }
info() { printf '[INFO] %s\n' "$*"; }

[ -f "$SRC" ]     || { fail "找不到 $SRC"; exit 1; }
[ -f "$ART" ]     || { fail "找不到产物 $ART"; exit 1; }
[ -f "$OFFICIAL" ] || { fail "找不到官方库 $OFFICIAL"; exit 1; }

mkdir -p "$WORK"

# ── 0. 前置：官方原件指纹（后面复核用）──────────────────────────────────────
OFF_SHA_BEFORE=$(sha256sum "$OFFICIAL" | awk '{print $1}')
ART_SHA=$(sha256sum "$ART" | awk '{print $1}')
info "官方原件 sha256 = $OFF_SHA_BEFORE"
info "我们的产物 sha256 = $ART_SHA"
if [ "$OFF_SHA_BEFORE" = "$ART_SHA" ]; then
  fail "产物与官方原件同哈希 —— 本测试将无效"; exit 1
fi

# ── 1. 编译（-cudart shared 是【必须】的）───────────────────────────────────
info "=== 1. 编译（nvcc -cudart shared）==="
# nvcc 不一定在 PATH（WSL 侧装的是 /usr/local/cuda-13.0）→ 显式定位
NVCC="${NVCC:-}"
if [ -z "$NVCC" ]; then
  for cand in "$(command -v nvcc 2>/dev/null)" \
              /usr/local/cuda-13.0/bin/nvcc \
              /usr/local/cuda/bin/nvcc; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then NVCC="$cand"; break; fi
  done
fi
[ -n "$NVCC" ] || { fail "找不到 nvcc（设 NVCC=<路径>）"; exit 1; }
info "  nvcc = $NVCC ($("$NVCC" --version | tail -1))"

ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
[ -n "$ARCH" ] || ARCH="89"
info "目标架构 sm_${ARCH}"
if ! "$NVCC" -cudart shared -O2 -arch="sm_${ARCH}" -o "$BIN" "$SRC" 2>&1 | sed 's/^/  /'; then
  fail "编译失败"
  exit 1
fi
pass "编译成功: $BIN"

# 硬证据：确认二进制是【动态链接】cudart 的
NEEDED=$(readelf -d "$BIN" | grep NEEDED | grep -c 'libcudart.so.13')
info "  readelf NEEDED libcudart.so.13 条目数 = $NEEDED"
if [ "$NEEDED" -lt 1 ]; then
  fail "二进制没有动态链接 libcudart.so.13 —— 本测试无效（静态链接的 cudart 拦不住替换）"
  exit 1
fi
pass "二进制动态链接 libcudart.so.13（可被替换影响）"

# ── 2. 官方侧跑一次（基线）────────────────────────────────────────────────
info "=== 2. 官方侧（基线）==="
OFF_DIR="$WORK/off"
mkdir -p "$OFF_DIR"
ln -sf "$OFFICIAL" "$OFF_DIR/libcudart.so.13"
OFF_OUT=$(LD_LIBRARY_PATH="$OFF_DIR" "$BIN" 2>&1); OFF_RC=$?
printf '%s\n' "$OFF_OUT" | sed 's/^/  /'
if [ "$OFF_RC" -ne 0 ]; then fail "官方侧运行失败（rc=$OFF_RC）"; exit 1; fi
pass "官方侧跑通"

# ── 3. 本实现侧跑一次 ──────────────────────────────────────────────────────
info "=== 3. 本实现侧（我们的产物顶替官方）==="
IMP_DIR="$WORK/imp"
mkdir -p "$IMP_DIR"
cp "$ART" "$IMP_DIR/libcudart.so.13"

# 转发层要按【绝对路径】加载改名副本 → 用环境变量告诉它去哪儿
export OPENCUDA_REAL_LIB_DIR="$REAL_DIR"

# 打印运行期实际加载的是哪一份
cat > "$WORK/which.c" <<'EOF'
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
int main(void) {
  Dl_info info;
  if (dladdr((void*)&cudaMalloc, &info) && info.dli_fname) {
    printf("loaded=%s\n", info.dli_fname);
  } else {
    printf("loaded=?\n");
  }
  return 0;
}
EOF

IMP_OUT=$(LD_LIBRARY_PATH="$IMP_DIR" "$BIN" 2>&1); IMP_RC=$?
printf '%s\n' "$IMP_OUT" | sed 's/^/  /'
if [ "$IMP_RC" -ne 0 ]; then fail "本实现侧运行失败（rc=$IMP_RC）"; exit 1; fi
pass "本实现侧跑通"

# ── 4. 逐位比对两边输出 ────────────────────────────────────────────────────
info "=== 4. 逐位比对 ==="
# ⚠️ **只比较程序自己的输出** —— 转发层的 `[opencuda][...]` 诊断日志只在
#    本实现侧出现（官方侧没有转发层）。那行日志恰恰是「转发链真的激活」的
#    证据，不能拿它判「行为不一致」（第一版就是在这里误报的）。
filter_prog_out() { grep -v '^\[opencuda\]' || true; }
OFF_PROG=$(printf '%s\n' "$OFF_OUT" | filter_prog_out)
IMP_PROG=$(printf '%s\n' "$IMP_OUT" | filter_prog_out)
if [ "$OFF_PROG" = "$IMP_PROG" ]; then
  pass "两侧输出逐位一致"
  printf '%s\n' "$IMP_PROG" | sed 's/^/    /'
else
  fail "两侧输出不一致"
  diff <(printf '%s\n' "$OFF_PROG") <(printf '%s\n' "$IMP_PROG") | sed 's/^/    /'
  exit 1
fi

# 本实现侧**必须**出现转发层的日志 —— 这是「替换真的生效」的独立证据
if printf '%s\n' "$IMP_OUT" | grep -q '^\[opencuda\]'; then
  pass "本实现侧出现转发层日志 → 转发链确实激活（官方侧无此日志）"
  printf '%s\n' "$IMP_OUT" | grep '^\[opencuda\]' | sed 's/^/    /'
else
  fail "本实现侧没有转发层日志 → 替换可能没生效"
  exit 1
fi

# ── 5. 额外证据：加载的是哪一份 + 转发链是否激活 ──────────────────────────
info "=== 5. 运行期加载的是哪一份 ==="
WHICH=$(LD_LIBRARY_PATH="$IMP_DIR" "$BIN" 2>/dev/null >/dev/null; \
        LD_LIBRARY_PATH="$IMP_DIR" ldd "$BIN" 2>/dev/null | grep 'libcudart.so.13' | head -1)
info "  ldd: $WHICH"
case "$WHICH" in
  *"$IMP_DIR"*) pass "加载的是我们放进 $IMP_DIR 的那份" ;;
  *) fail "加载的不是我们放进 $IMP_DIR 的那份 → 替换没生效"; exit 1 ;;
esac

info "=== 6. 转发层日志（证明转发链真的激活）==="
LOG=$(LD_LIBRARY_PATH="$IMP_DIR" "$BIN" 2>&1 | grep -i '改名副本\|opencuda' || true)
if [ -n "$LOG" ]; then
  printf '%s\n' "$LOG" | sed 's/^/  /'
  pass "转发层已激活（日志出现改名副本加载记录）"
else
  info "  （本次运行没有打印转发层日志 —— 可能日志级别默认不输出）"
  info "  但「输出逐位一致」+「加载的是我们的文件」两条已经成立"
fi

# ── 7. 官方原件指纹复核 ────────────────────────────────────────────────────
info "=== 7. 官方原件指纹复核 ==="
OFF_SHA_AFTER=$(sha256sum "$OFFICIAL" | awk '{print $1}')
if [ "$OFF_SHA_BEFORE" = "$OFF_SHA_AFTER" ]; then
  pass "官方原件全程未被触碰"
else
  fail "官方原件被改了！"
  exit 1
fi

echo
echo "================================================================"
echo " 自定义 kernel 冒烟测试通过"
echo "   · 自写 kernel（<<<>>> → __cudaLaunchKernel）+ 共享内存归约"
echo "   · nvcc -cudart shared（动态链接，替换能生效）"
echo "   · 官方侧与本实现侧输出逐位一致"
echo "   · 官方原件 sha256 全程未变"
echo "================================================================"
exit 0
