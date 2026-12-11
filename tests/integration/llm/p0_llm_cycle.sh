#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════════════
# p0_llm_cycle.sh —— LLM/VLM 验证的 P0 替换周期通用包装器
#   backup → replace → 跑指定 runner → finally restore + verify（P0 不可跳过）
#
# 阶段 2.3 实测背书（周报 §7.46/§7.47，2026-12-11）：MinerU2.5-Pro-1.2B（bf16 VLM）
# 与 Qwen3.5-2B（bf16 Gated DeltaNet）的 A/B 周期均按此结构执行，全绿 ×3
# （MinerU B、Qwen3.5 B、Qwen3.5 B2 复跑），官方指纹每次净零还原。
#
# 用法（所有变量必设，缺失即中止 —— 红线设计同 replace_libs.py --allow-root）：
#   REPO=/mnt/d/workspace/github/OpenCuda \
#   VM=$HOME/opencuda-venv-manual \
#   BUILD_DIR=$HOME/opencuda-build-xxx-land \
#   RUNNER=tests/integration/llm/run_qwen35.py \
#   MODEL_DIR=$HOME/phase23/models/Qwen3.5-2B \
#   OUT_DIR=$HOME/phase23/runs/q35B \
#   BAK_DIR=$HOME/phase23/bak-q35 \
#   PHASE_TAG=B RUN_EXTRA_ARGS="--max-new-tokens 64" \
#   bash tests/integration/llm/p0_llm_cycle.sh
#
# 可选：TIMEOUT_S（默认 600，runner 守卫超时）；LIBFILES（覆盖四库自动探测）。
# 前提：OUT_DIR 在跑 A（官方基线）之后使用；venv 当前必须是官方原件（A 跑完的状态）。
# ═══════════════════════════════════════════════════════════════════════════
set -uo pipefail

: "${REPO:?REPO 未设（仓库根，WSL 路径）}"
: "${VM:?VM 未设（副本 venv）}"
: "${BUILD_DIR:?BUILD_DIR 未设（构建产物目录：四库 + cuda-real/）}"
: "${RUNNER:?RUNNER 未设（runner .py，相对仓库根或绝对）}"
: "${MODEL_DIR:?MODEL_DIR 未设}"
: "${OUT_DIR:?OUT_DIR 未设}"
: "${BAK_DIR:?BAK_DIR 未设}"
PHASE_TAG="${PHASE_TAG:-B}"
TIMEOUT_S="${TIMEOUT_S:-600}"
[[ "$RUNNER" = /* ]] || RUNNER="$REPO/$RUNNER"

# site-packages 自动探测（python3.x）
SITE=$(ls -d "$VM"/lib/python3*/site-packages 2>/dev/null | head -1)
[ -n "$SITE" ] || { echo "✗ 探测不到 $VM/lib/python3*/site-packages"; exit 1; }

# 四库自动探测（nvidia/*/lib 下按文件名）；LIBFILES 可覆盖（空格分隔的 --libfile 串）
if [ -z "${LIBFILES:-}" ]; then
  LIBFILES=""
  for L in libcudart.so.13 libcublas.so.13 libcublasLt.so.13 libcudnn.so.9; do
    P=$(find "$SITE/nvidia" -name "$L" -type f 2>/dev/null | head -1)
    [ -n "$P" ] || { echo "✗ 探测不到 $L（用 LIBFILES 覆盖）"; exit 1; }
    LIBFILES="$LIBFILES --libfile $P"
  done
fi

REPL="python3 $REPO/tests/differential/lib/replace_libs.py --allow-root $SITE"
BACKUP_OK=0

restore_verify() {
  local rc=$?
  echo ""
  echo "════════ [finally] 还原官方库 + 校验（P0 不可跳过）════════"
  if [ "$BACKUP_OK" -eq 1 ] && [ -f "$BAK_DIR/backup.json" ]; then
    # shellcheck disable=SC2086
    $REPL restore --backup "$BAK_DIR"; echo "restore rc=$?"
    # shellcheck disable=SC2086
    $REPL verify --backup "$BAK_DIR"; local vrc=$?; echo "verify rc=$vrc"
    if [ $vrc -ne 0 ]; then
      echo "╔══════════════════════════════════════════════════╗"
      echo "║  P0 事故：还原校验失败！立即停止一切操作并上报人类  ║"
      echo "╚══════════════════════════════════════════════════╝"
    else
      echo "✓ 还原校验通过（官方库已恢复）"
    fi
  else
    echo "  （备份未成功或不存在，跳过还原 —— 库未被触及）"
  fi
  return $rc
}
trap restore_verify EXIT

echo "════════ ① 备份官方库（四件，--libfile 定向；备份范围 = 替换范围）════════"
mkdir -p "$BAK_DIR"
# shellcheck disable=SC2086
$REPL backup $LIBFILES --out "$BAK_DIR"; BK_RC=$?
echo "backup rc=$BK_RC"
if [ $BK_RC -ne 0 ]; then echo "✗ 备份失败，中止（库未触及）"; exit 1; fi
BACKUP_OK=1
echo "  备份 sha256（对照官方基准：cudart=96c42e418cec1905 cublas=25cde43210854362"
echo "                Lt=1489aeb75d55ee55 cudnn=0f43113ec6b171f9；对不上 = 停）:"
grep -oE '"sha256": "[a-f0-9]{16}' "$BAK_DIR/backup.json" 2>/dev/null | head -4 | sed 's/^/    /'

echo ""
echo "════════ ② 替换为 OpenCuda（soname 匹配，原子拷贝 + 事后校验）════════"
# shellcheck disable=SC2086
$REPL replace --backup "$BAK_DIR" --source-dir "$BUILD_DIR"; RP_RC=$?
echo "replace rc=$RP_RC"
if [ $RP_RC -ne 0 ]; then echo "✗ 替换失败"; exit 1; fi

echo ""
echo "════════ ③ 跑 $PHASE_TAG（timeout ${TIMEOUT_S}s 守卫；OPENCUDA_REAL_LIB_DIR=\$BUILD_DIR/cuda-real）════════"
export OPENCUDA_REAL_LIB_DIR="$BUILD_DIR/cuda-real"
mkdir -p "$OUT_DIR"
# shellcheck disable=SC2086
timeout "$TIMEOUT_S" "$VM/bin/python" "$RUNNER" \
  --phase-tag "$PHASE_TAG" --model-dir "$MODEL_DIR" --out-dir "$OUT_DIR" $RUN_EXTRA_ARGS 2>&1
RC=$?
echo "  run $PHASE_TAG rc=$RC"
echo ""
echo "════════ P0 周期主体完成（rc=$RC）→ finally 还原 ════════"
exit $RC