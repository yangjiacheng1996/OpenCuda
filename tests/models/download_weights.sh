#!/usr/bin/env bash
#
# OpenCuda · E5 官方基线 —— 权重与示例图下载（幂等）
#
# 只下载、不入库：AGENTS.md §10.2「不提交模型权重与大型二进制」。
# 每次下载都按 sha256 强校验 —— 上游若变动会**显式失败**，
# 而不是悄悄换掉基线的对照内容。
#
# **资产清单来自「模型规格 JSON」**（--spec）—— 不在本脚本里写死任何 URL /
# sha256 / 落位路径，因此「加第二个模型」只需要加一份规格。
#
# 用法：
#   bash tests/models/download_weights.sh                          # 默认 ResNet-50 那份规格
#   bash tests/models/download_weights.sh --spec vit_b16_imagenet1k_v1.json
#   bash tests/models/download_weights.sh --force                  # 强制重新下载
#
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

FORCE=0
SPEC="$HERE/resnet50_imagenet1k_v1.json"
while [ $# -gt 0 ]; do
    case "$1" in
        --force) FORCE=1; shift ;;
        --spec)
            [ $# -ge 2 ] || { echo "--spec 需要一个路径参数" >&2; exit 2; }
            SPEC="$2"; shift 2 ;;
        --spec=*) SPEC="${1#--spec=}"; shift ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
done

# 解析规格里的资产清单需要 python —— 优先用官方 venv，其次系统 python3
VENV="${OPENCUDA_VENV:-$HOME/opencuda-venv}"
if [ -x "$VENV/bin/python" ]; then
    PY="$VENV/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PY="python3"
else
    echo "[FAIL] 找不到 python（用于解析规格里的资产清单）" >&2
    exit 2
fi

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
        if [ "$have_sha" = "$want_sha" ] \
           && { [ -z "$want_size" ] || [ "$have_size" = "$want_size" ]; }; then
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
    curl -fL --retry 3 --retry-delay 2 --max-time 3600 -o "$dest" "$url"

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
    if [ -n "$want_size" ] && [ "$got_size" != "$want_size" ]; then
        err "$label 大小不符：期望 $want_size，实际 $got_size"
        rm -f "$dest"
        exit 1
    fi
    ok "$label 下载完成并通过 sha256 校验"
}

echo "=============================================================="
echo " OpenCuda · E5 基线资产下载"
echo "=============================================================="
info "模型规格: $SPEC"

# ── 从规格里读出资产清单 ───────────────────────────────────────────────────
# 每行 6 个字段（制表符分隔）：<label> <url> <sha256> <size_bytes> <cache_dir> <filename>
ASSETS="$("$PY" - "$SPEC" <<'PY'
import json, os, sys

spec = json.load(open(sys.argv[1], encoding="utf-8"))

TEMPLATES = {
    "${TORCH_HOME:-~/.cache/torch}":
        os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch")),
    "${OPENCUDA_MODEL_CACHE:-~/.cache/opencuda/models}":
        os.environ.get("OPENCUDA_MODEL_CACHE",
                       os.path.expanduser("~/.cache/opencuda/models")),
}


def expand(path):
    for tpl, real in TEMPLATES.items():
        path = path.replace(tpl, real)
    return path.replace("~", os.path.expanduser("~"))


def emit(label, a, cache_key="cache_dir"):
    url = a.get("url")
    if not url:
        return
    print("\t".join([
        label,
        url,
        a.get("sha256", ""),
        str(a.get("size_bytes", "")),
        expand(a.get(cache_key, "")),
        a.get("cache_filename", os.path.basename(url)),
    ]))


m = spec.get("model", {})
emit("权重 (%s)" % m.get("arch", "?"), m.get("weights") or {})
for inp in spec.get("inputs", []):
    asset = inp.get("asset") or {}
    if asset.get("url"):
        emit("输入资产 %s" % inp.get("id"), asset)
PY
)"

if [ -z "$ASSETS" ]; then
    err "规格里没有可下载的资产：$SPEC"
    exit 1
fi

while IFS=$'\t' read -r label url want_sha want_size cache_dir filename; do
    [ -n "${url:-}" ] || continue
    [ -n "${filename:-}" ] || continue
    fetch "$url" "$cache_dir/$filename" "$want_sha" "$want_size" "$label"
done <<< "$ASSETS"

echo
info "资产落位："
while IFS=$'\t' read -r label url want_sha want_size cache_dir filename; do
    [ -n "${url:-}" ] || continue
    [ -n "${filename:-}" ] || continue
    info "  $label -> $cache_dir/$filename"
done <<< "$ASSETS"
echo
ok "全部资产就绪"
