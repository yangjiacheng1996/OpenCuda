#!/usr/bin/env bash
#
# 创建新的 CUDA 版本分支（策略 A）。
#
# 流程：
#   1. 从 main 切出 <major>_<minor>
#   2. 从已有版本分支 cherry-pick 共享文档（AGENTS.md / VERSIONS.md / docs/）
#   3. 提示人工完成版本相关的收尾工作（§13 基线、VERSIONS.md、分支列表）
#
# 用法：
#   ./scripts/new_version_branch.sh <major>_<minor> [source_branch]
#
# 示例：
#   ./scripts/new_version_branch.sh 14_0 13_0
#
set -euo pipefail

TARGET="${1:-}"
SOURCE="${2:-13_0}"

if [[ -z "$TARGET" ]]; then
    echo "用法: $0 <major>_<minor> [source_branch]" >&2
    echo "示例: $0 14_0 13_0" >&2
    exit 2
fi

if [[ ! "$TARGET" =~ ^[0-9]+_[0-9]+$ ]]; then
    echo "错误: 分支名 '$TARGET' 不符合 <major>_<minor> 格式" >&2
    exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! git rev-parse --verify --quiet "refs/heads/main" >/dev/null; then
    echo "错误: 本地没有 main 分支" >&2
    exit 1
fi

if ! git rev-parse --verify --quiet "refs/heads/$SOURCE" >/dev/null; then
    echo "错误: 源分支 '$SOURCE' 不存在" >&2
    exit 1
fi

if git show-ref --verify --quiet "refs/heads/$TARGET"; then
    echo "错误: 分支 '$TARGET' 已存在" >&2
    exit 1
fi

# 共享文档提交 = main..SOURCE 中触及共享文件的提交，按拓扑序（最旧在前）
# 注意：.gitattributes / scripts/ / .harness/ 同样是跨版本共享的，必须一并继承
DOC_PATHS=(AGENTS.md VERSIONS.md docs/ scripts/ .gitattributes .harness/)
DOC_COMMITS="$(git log --reverse --format='%H' "main..$SOURCE" -- "${DOC_PATHS[@]}")"

if [[ -z "$DOC_COMMITS" ]]; then
    echo "错误: 在 main..$SOURCE 中没有找到共享文档提交" >&2
    echo "提示: 请确认 '$SOURCE' 分支已包含 AGENTS.md / VERSIONS.md / docs/ / scripts/ / .gitattributes / .harness/" >&2
    exit 1
fi

# 过滤掉「只包含周报正文」的提交：周报属于各分支自己的历史，不继承
# （.harness/weekly_reports/README.md 是格式约定，必须继承）
INHERIT_COMMITS=()
SKIPPED_COMMITS=()
while read -r sha; do
    [ -z "$sha" ] && continue
    keep=1
    while read -r f; do
        [ -z "$f" ] && continue
        case "$f" in
            .harness/weekly_reports/README.md) continue ;;
            .harness/weekly_reports/*) keep=0; break ;;
            *) keep=1; break ;;
        esac
    done < <(git show --name-only --format= "$sha")
    if [ "$keep" -eq 1 ]; then
        INHERIT_COMMITS+=("$sha")
    else
        SKIPPED_COMMITS+=("$sha")
    fi
done <<< "$DOC_COMMITS"

if [ "${#SKIPPED_COMMITS[@]}" -gt 0 ]; then
    echo "跳过（周报正文，属各分支自己的历史）："
    for sha in "${SKIPPED_COMMITS[@]}"; do git show -s --format='  %h %s' "$sha"; done
    echo
fi

if [ "${#INHERIT_COMMITS[@]}" -eq 0 ]; then
    echo "错误: 没有可继承的共享文档提交" >&2
    exit 1
fi

echo "源分支    : $SOURCE"
echo "目标分支  : $TARGET"
echo "基线      : main ($(git rev-parse --short main))"
echo
echo "将继承以下共享文档提交："
for sha in "${INHERIT_COMMITS[@]}"; do git show -s --format='  %h %s' "$sha"; done
echo

echo "==> 创建分支 $TARGET"
git switch -c "$TARGET" main

echo "==> cherry-pick 共享文档"
git cherry-pick "${INHERIT_COMMITS[@]}"

echo
echo "✅ 分支 $TARGET 已创建（基于 main + 共享文档）"
echo
echo "接下来必须人工完成（见 AGENTS.md §10.1 步骤 3-7）："
echo "  [ ] 修改 AGENTS.md §13 当前分支基线：CUDA 版本 / GPU 架构 / Driver / cuDNN·NCCL 等"
echo "  [ ] 在 VERSIONS.md 增加该版本一节（版本矩阵）"
echo "  [ ] 更新 AGENTS.md §10.1 与 §5.6 的分支列表"
echo "  [ ] 提交：docs: bootstrap $TARGET branch from $SOURCE"
