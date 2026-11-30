#!/usr/bin/env bash
#
# 创建新的 CUDA 版本分支。
#
# 流程（共享规范已随 main 分发，无需 cherry-pick）：
#   1. 从 main 切出 <major>_<minor>
#   2. 提示人工填写 BASELINE.md、VERSIONS.md 与分支列表
#
# 用法：
#   ./scripts/new_version_branch.sh <major>_<minor>
#
# 示例：
#   ./scripts/new_version_branch.sh 14_0
#
set -euo pipefail

TARGET="${1:-}"

if [[ -z "$TARGET" ]]; then
    echo "用法: $0 <major>_<minor>" >&2
    echo "示例: $0 14_0" >&2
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

if git show-ref --verify --quiet "refs/heads/$TARGET"; then
    echo "错误: 分支 '$TARGET' 已存在" >&2
    exit 1
fi

# main 必须与远端一致，否则新分支会基于过期的共享规范
if git rev-parse --verify --quiet "refs/remotes/origin/main" >/dev/null; then
    if [ "$(git rev-parse main)" != "$(git rev-parse origin/main)" ]; then
        echo "警告: 本地 main 与 origin/main 不一致" >&2
        echo "      请先执行: git pull --ff-only origin main" >&2
        echo >&2
    fi
fi

echo "源分支    : main ($(git rev-parse --short main))"
echo "目标分支  : $TARGET"
echo

echo "==> 创建分支 $TARGET"
git switch -c "$TARGET" main

echo
echo "✅ 分支 $TARGET 已创建（基于 main，已自带全部共享规范）"
echo
echo "接下来必须人工完成（见 AGENTS.md §10.1 步骤 2-6）："
echo "  [ ] 填写 BASELINE.md：CUDA 版本 / GPU 架构 / Driver / 框架版本（替换 main 上的模板）"
echo "  [ ] 在 VERSIONS.md 增加该版本一节（版本矩阵）+ 更新分支总览表"
echo "  [ ] 更新 AGENTS.md §10.1 与 §5.6 的分支列表"
echo "  [ ] 提交：docs: bootstrap $TARGET branch from main"
