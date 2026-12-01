#!/usr/bin/env bash
#
# OpenCuda · E5 官方基线 —— 权重与示例图下载（幂等）
#
# 只下载、不入库：AGENTS.md §10.2「不提交模型权重与大型二进制」。
# 每次下载都按 sha256 强校验 —— 上游若变动会**显式失败**，
# 而不是悄悄换掉基线的对照内容。
#
# 用法：
#   bash tests/models/download_weights.sh            # 缺什么下什么
#   bash tests/models/download_weights.sh --force    # 强制重新下载
#
set -euo pipefail

FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

# ── 资产清单（URL + sha256 + 落位）──────────────────────────────────────────
WEIGHTS_URL="https://download.pytorch.org/models/resnet50-0676ba61.pth"
WEIGHTS_SHA256="0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a"
WEIGHTS_SIZE="102530333"

DOG_URL="https://github.com/pytorch/hub/raw/master/images/dog.jpg"
DOG_SHA256="f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a"
DOG_SIZE="661378"

# 落位：权重放在 torch hub 的规范位置，torchvision 会直接命中缓存、不会重复下载；
#       示例图放在 OpenCuda 自己的资产目录。
TORCH_HOME_DIR="${TORCH_HOME:-$HOME/.cache/torch}"
WEIGHTS_DIR="$TORCH_HOME_DIR/hub/checkpoints"
WEIGHTS_PATH="$WEIGHTS_DIR/resnet50-0676ba61.pth"

MODEL_CACHE="${OPENCUDA_MODEL_CACHE:-$HOME/.cache/opencuda/models}"
DOG_PATH="$MODEL_CACHE/dog.jpg"

info() { printf '[INFO] %s\n' "$*"; }
ok()   { printf '[ OK ] %s\n' "$*"; }
err()  { printf '[FAIL] %s\n' "$*" >&2; }

# 下载一个资产并校验 sha256 / 大小
fetch() {
    local url="$1" dest="$2" want_sha="$3" want_size="$4" label="$5"
    if [ -f "$dest" ] && [ "$FORCE" -eq 0 ]; then
        local have_sha have_size
        have_sha="$(sha256sum "$dest" | cut -d' ' -f1)"
        have_size="$(stat -c%s "$dest")"
        if [ "$have_sha" = "$want_sha" ] && [ "$have_size" = "$want_size" ]; then
            ok "$label 已就绪（sha256 匹配）: $dest"
            return 0
        fi
        err "$label 校验和不符，删除后重下: $dest"
        rm -f "$dest"
    fi

    mkdir -p "$(dirname "$dest")"
    info "下载 $label ..."
    info "  url  : $url"
    info "  dest : $dest"
    curl -fL --retry 3 --retry-delay 2 --max-time 1800 -o "$dest" "$url"

    local got_sha got_size
    got_sha="$(sha256sum "$dest" | cut -d' ' -f1)"
    got_size="$(stat -c%s "$dest")"
    if [ "$got_sha" != "$want_sha" ]; then
        err "$label sha256 不符"
        err "  期望: $want_sha"
        err "  实际: $got_sha"
        rm -f "$dest"
        exit 1
    fi
    if [ "$got_size" != "$want_size" ]; then
        err "$label 大小不符：期望 $want_size，实际 $got_size"
        rm -f "$dest"
        exit 1
    fi
    ok "$label 下载完成并通过 sha256 校验"
}

echo "=============================================================="
echo " OpenCuda · E5 基线资产下载"
echo "=============================================================="

fetch "$WEIGHTS_URL" "$WEIGHTS_PATH" "$WEIGHTS_SHA256" "$WEIGHTS_SIZE" "ResNet-50 IMAGENET1K_V1 权重"
fetch "$DOG_URL"       "$DOG_PATH"    "$DOG_SHA256"    "$DOG_SIZE"    "示例图 dog.jpg"

echo
info "资产落位："
info "  权重 : $WEIGHTS_PATH"
info "  示例图: $DOG_PATH"
echo
ok "全部资产就绪"
