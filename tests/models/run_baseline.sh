#!/usr/bin/env bash
#
# OpenCuda · E5 官方基线 —— 一键运行入口
#
# 在**未经 OpenCuda 改动的官方 CUDA 13.0** 上跑 ResNet-50 (IMAGENET1K_V1) 推理，
# 产出带运行指纹的基线输出，供 E4 的差分测试作为对照侧。
#
# 用法：
#   bash tests/models/run_baseline.sh                # 生成 / 刷新基线
#   bash tests/models/run_baseline.sh --check        # 复跑并与已有基线比对
#   bash tests/models/run_baseline.sh --print        # 顺便把摘要打到 stdout
#
# 环境变量：
#   OPENCUDA_VENV        官方 venv 路径（默认 $HOME/opencuda-venv）
#   OPENCUDA_MODEL_CACHE 外部图片资产缓存（默认 $HOME/.cache/opencuda/models）
#
# 退出码：0 成功 · 1 比对失败/运行失败 · 2 环境不可用
#
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

VENV="${OPENCUDA_VENV:-$HOME/opencuda-venv}"
PY="$VENV/bin/python"
SPEC="$HERE/resnet50_imagenet1k_v1.json"
BASELINE="$HERE/baseline/resnet50_imagenet1k_v1.json"

# 不要在仓库里落下 __pycache__
export PYTHONDONTWRITEBYTECODE=1

MODE="write"
PRINT=0
for a in "$@"; do
    case "$a" in
        --check) MODE="check" ;;
        --print) PRINT=1 ;;
        -h|--help)
            sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        *) echo "未知参数: $a" >&2; exit 2 ;;
    esac
done

info() { printf '[INFO] %s\n' "$*"; }
ok()   { printf '[ OK ] %s\n' "$*"; }
err()  { printf '[FAIL] %s\n' "$*" >&2; }

echo "=============================================================="
echo " OpenCuda · E5 官方基线复现"
echo "=============================================================="
info "仓库根    : $ROOT"
info "官方 venv : $VENV"

# ── 环境检查 ───────────────────────────────────────────────────────────────
if [ ! -x "$PY" ]; then
    err "找不到 venv 的 python: $PY"
    err "请设置 OPENCUDA_VENV 指向官方 venv（默认 \$HOME/opencuda-venv）"
    exit 2
fi

if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    err "CUDA 不可用 —— 这不是官方基线运行环境"
    err "（检查 nvidia-smi、WSL 驱动透传，以及是否误把 compat 目录放进了 LD_LIBRARY_PATH）"
    exit 2
fi

"$PY" -c "import torchvision" 2>/dev/null || {
    err "缺少 torchvision。安装（注意 --no-deps，避免动到已锁定的 torch）："
    err "  $PY -m pip install --no-deps 'torchvision==0.29.1+cu130' --index-url https://download.pytorch.org/whl/cu130"
    err "  $PY -m pip install pillow"
    exit 2
}

# ── 资产就绪（权重 / 示例图）────────────────────────────────────────────────
bash "$HERE/download_weights.sh" || exit 1

# ── 链接方式证据（AGENTS.md §5.3 要求 E5 必须先确认）─────────────────────────
mkdir -p "$HERE/baseline"
bash "$HERE/verify_linkage.sh" > "$HERE/baseline/linkage_evidence.txt" 2>&1
if [ $? -ne 0 ]; then
    err "链接方式证据采集失败，详见 $HERE/baseline/linkage_evidence.txt"
    cat "$HERE/baseline/linkage_evidence.txt" >&2
    exit 1
fi
ok "链接方式证据: baseline/linkage_evidence.txt"

# ── 跑基线 ─────────────────────────────────────────────────────────────────
if [ "$MODE" = "check" ]; then
    if [ ! -f "$BASELINE" ]; then
        err "没有基线文件可比对: $BASELINE"
        err "先执行：bash tests/models/run_baseline.sh"
        exit 1
    fi
    info "复跑并与基线比对（官方 ↔ 官方，要求逐位一致）"
    "$PY" "$HERE/run_baseline.py" --spec "$SPEC" --check "$BASELINE" --print
    rc=$?
    [ $rc -eq 0 ] && ok "复跑结果与基线逐位一致" || err "复跑结果与基线不一致"
    exit $rc
fi

info "生成基线输出"
"$PY" "$HERE/run_baseline.py" --spec "$SPEC" --out "$BASELINE" --print
rc=$?
[ $rc -eq 0 ] || { err "基线运行失败"; exit $rc; }

ok "基线输出: $BASELINE"
echo
echo "=============================================================="
echo " 完成。基线摘要："
echo "=============================================================="
"$PY" - "$BASELINE" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
fp = d["fingerprint"]
print(f"  torch            : {fp['torch_version']}  (torch.version.cuda={fp['torch_vision_cuda']})")
print(f"  驱动             : KMD {fp.get('driver_kmd_version')} / CUDA UMD {fp.get('driver_cuda_umd_version')}")
print(f"  GPU              : {fp.get('gpu_name')}  {fp.get('gpu_compute_cap')}  {fp.get('gpu_total_memory_mib')} MiB")
print(f"  权重 sha256      : {fp['weights_sha256']}")
print(f"  seed             : {fp['seed']}")
for iid, r in d["results"].items():
    t1 = r["top5"][0]
    print(f"  [{iid}] top1 = {t1['class']} (idx {t1['index']}, p={t1['probability']:.6f})")
    print(f"          input  sha256 = {r['input_sha256']}")
    print(f"          logits sha256 = {r['logits']['sha256']}")
PY
exit 0
