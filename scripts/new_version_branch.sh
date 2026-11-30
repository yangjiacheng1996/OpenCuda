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
#   ./scripts/new_version_branch.sh 12_8 13_0
#
set -euo pipefail

TARGET="${1:-}"
SOURCE="${2:-13_0}"

if [[ -z "$TARGET" ]]; then
    echo "用法: $0 <major>_<minor> [source_branch]" >&2
    echo "示例: $0 12_8 13_0" >&2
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

echo "源分支    : $SOURCE"
echo "目标分支  : $TARGET"
echo "基线      : main ($(git rev-parse --short main))"
echo
echo "将继承以下共享文档提交："
git log --reverse --oneline "main..$SOURCE" -- "${DOC_PATHS[@]}"
echo

echo "==> 创建分支 $TARGET"
git switch -c "$TARGET" main

echo "==> cherry-pick 共享文档"
# shellcheck disable=SC2086  # 需要按空格展开成多个参数
git cherry-pick $DOC_COMMITS

# 周报正文属于各分支自己的历史，不继承；只保留周报格式约定
if [ -d .harness/weekly_reports ]; then
    while IFS= read -r -d '' f; do
        echo "    丢弃继承的周报：$f"
        git rm -q --cached "$f" 2>/dev/null || true
        rm -f "$f"
    done < <(find .harness/weekly_reports -maxdepth 1 -name '*.md' ! -name 'README.md' -print0)
fi

echo
echo "✅ 分支 $TARGET 已创建（基于 main + 共享文档）"
echo
echo "接下来必须人工完成（见 AGENTS.md §10.1 步骤 3-7）："
echo "  [ ] 修改 AGENTS.md §13 当前分支基线：CUDA 版本 / GPU 架构 / Driver / cuDNN·NCCL 等"
echo "  [ ] 在 VERSIONS.md 增加该版本一节（版本矩阵）"
echo "  [ ] 更新 AGENTS.md §10.1 与 §5.6 的分支列表"
echo "  [ ] 提交：docs: bootstrap $TARGET branch from $SOURCE"
