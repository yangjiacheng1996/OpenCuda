#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · 提交目录树体检（tree gate）

为什么需要它（周报 §79 的事故）
────────────────────────────
2026-12-04，`13_0` 的 tip 提交里**目录树只有 1 个文件** —— 等于「删掉了」其余 320 个文件。
根因不是恶意删除，而是脚本里 `GIT_INDEX_FILE` 泄漏：plumbing 用的临时索引被 `rm` 之后
环境变量仍然导出，后半段常规 `git add`/`git commit` 就在临时路径上**从零建了一个只含
一个文件的索引**，git 把它当成完整目录树提交了。

关键教训：**一次提交的「完整目录树」= 你恰好往索引里放了什么。**
所以判据不能只看 `git status`，必须**数提交里的文件数**：

    git ls-tree -r --name-only <commit> | wc -l

骤降 = 事故。本工具把这条判据变成可执行的门禁。

跨平台（重要）
──────────────
本仓库的构建与测试都在 **WSL2**，但 SSH 推送密钥只在 **Windows** 侧（见
`scripts/prepush_check.sh` 末尾的说明），自动化 shell 也是 Windows PowerShell。
所以本工具是**纯 Python + 只读 git 命令**，两侧都能跑：

    WSL:       python3 tools/repo/tree_gate.py
    PowerShell: python tools/repo/tree_gate.py

用法
────
    python3 tools/repo/tree_gate.py                     # 默认查 main 与 13_0 的待推提交
    python3 tools/repo/tree_gate.py --branches 13_0     # 只查一个分支
    python3 tools/repo/tree_gate.py --max-drop 5        # 收紧阈值
    python3 tools/repo/tree_gate.py --allow-shrink "删除 docs/callgraph 旧 json"

退出码：0 = 通过；1 = 不通过；2 = 用法/环境错误（git 不可用、分支不存在）。
"""
import argparse
import subprocess
import sys

DEFAULT_BRANCHES = ["main", "13_0"]
# 单个提交里删除超过这么多文件就该停下来看一眼：本仓库的正常提交（一个函数族、
# 一份文档）不会一次删掉几十个文件；真要删是**显式的**决定，必须带 --allow-shrink。
DEFAULT_MAX_DROP = 20
SAMPLE = 10


def _git(args, repo=None):
    """跑一条只读 git 命令，返回 stdout 文本（失败抛异常，不静默）。"""
    cmd = ["git", "-c", "core.quotepath=off"] + args
    if repo:
        cmd[1:1] = ["-C", repo]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(
            "git %s 失败: %s" % (" ".join(args), r.stderr.decode("utf-8", "replace").strip())
        )
    return r.stdout.decode("utf-8", "replace").splitlines()


def tree_paths(rev, repo=None):
    """某提交（或 ref）的完整目录树：全部 blob 路径。"""
    return set(p for p in _git(["ls-tree", "-r", "--name-only", rev], repo) if p)


def check_commit(rev, repo, max_drop):
    """单个提交 vs 其第一父提交。返回 (删除数, 新增数, 样例列表, 说明)。"""
    parents = _git(["rev-parse", "%s^@" % rev], repo)
    if not parents:
        return 0, len(tree_paths(rev, repo)), [], "根提交（无父）"
    before = tree_paths(parents[0], repo)
    after = tree_paths(rev, repo)
    deleted = sorted(before - after)
    added = sorted(after - before)
    return len(deleted), len(added), deleted[:SAMPLE], "vs %s" % parents[0][:9]


def gate(branches, max_drop, allow_shrink, repo):
    bad = 0
    for b in branches:
        try:
            _git(["rev-parse", "--verify", b], repo)
        except RuntimeError:
            print("[SKIP] 本地分支不存在: %s" % b)
            continue
        try:
            base = _git(["rev-parse", "--verify", "origin/%s" % b], repo)[0]
        except RuntimeError:
            print("[INFO] 远端无 origin/%s —— 跳过（首次推送前没有基线可比）" % b)
            continue

        try:
            pending = list(reversed(_git(["rev-list", "origin/%s..%s" % (b, b)], repo)))
        except RuntimeError as e:
            print("[FAIL] %s: %s" % (b, e))
            bad += 1
            continue

        print("-- %s：%d 个待推提交（基线 origin/%s）" % (b, len(pending), b))
        for c in pending:
            short = c[:7]
            subj = _git(["log", "-1", "--format=%s", c], repo)
            subj = subj[0][:60] if subj else ""
            try:
                ndel, nadd, sample, note = check_commit(c, repo, max_drop)
            except RuntimeError as e:
                print("  [FAIL] %s 无法读取目录树: %s" % (short, e))
                bad += 1
                continue
            if ndel > max_drop:
                print("  [FAIL] %s 在 %s 里删除 %d 个文件（阈值 %d）  %s" % (short, note, ndel, max_drop, subj))
                for p in sample:
                    print("         删: %s" % p)
                if ndel and len(sample) < ndel:
                    print("         …还有 %d 个" % (ndel - len(sample)))
                bad += 1
            elif ndel:
                print("  [ OK ] %s  -%d/+%d  %s" % (short, ndel, nadd, subj))
            else:
                print("  [ OK ] %s  +%d  %s" % (short, nadd, subj))

        # 整条待推区间的净删除（防「一个提交删一点、分摊到多个提交」绕过单提交阈值）
        try:
            t0 = tree_paths("origin/%s" % b, repo)
            t1 = tree_paths(b, repo)
            net = sorted(t0 - t1)
            if len(net) > max_drop:
                if allow_shrink:
                    print("  [WARN] %s 整段净删除 %d 个文件 —— 已显式放行: %s"
                          % (b, len(net), allow_shrink))
                else:
                    print("  [FAIL] %s 相对 origin/%s 净删除 %d 个文件（阈值 %d）" % (b, b, len(net), max_drop))
                    for p in net[:SAMPLE]:
                        print("         净删: %s" % p)
                    if len(net) > SAMPLE:
                        print("         …还有 %d 个" % (len(net) - SAMPLE))
                    print("         确属有意删除再放行: --allow-shrink \"<原因>\"")
                    bad += 1
            else:
                print("  [ OK ] %s 相对 origin/%s 净删除 %d / 净新增 %d" % (b, b, len(net), len(t1 - t0)))
        except RuntimeError as e:
            print("  [FAIL] %s 区间对比失败: %s" % (b, e))
            bad += 1

    return bad


def main():
    # Windows 控制台默认不是 UTF-8（PowerShell 按码页）→ 中文与中文路径会炸
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            try:
                s.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    ap = argparse.ArgumentParser(description="提交目录树体检：文件数骤降 = 事故")
    ap.add_argument("--branches", nargs="+", default=DEFAULT_BRANCHES,
                    help="要查的本地分支（默认 %s）" % " ".join(DEFAULT_BRANCHES))
    ap.add_argument("--max-drop", type=int, default=DEFAULT_MAX_DROP,
                    help="单提交/整段允许的最大删除数（默认 %d）" % DEFAULT_MAX_DROP)
    ap.add_argument("--allow-shrink", metavar="原因",
                    help="显式放行整段净删除，并记录原因（单提交骤降仍算失败）")
    ap.add_argument("--check-rev", nargs="+", metavar="REV",
                    help="只查指定提交（对比其第一父提交）—— 用于事后取证，不走分支区间")
    ap.add_argument("--repo", default=None, help="仓库路径（默认当前目录）")
    a = ap.parse_args()

    try:
        _git(["rev-parse", "--is-inside-work-tree"], a.repo)
    except Exception as e:
        print("[ERROR] 这里不是 git 仓库或 git 不可用: %s" % e)
        return 2

    if a.check_rev:
        bad = 0
        for rev in a.check_rev:
            try:
                ndel, nadd, sample, note = check_commit(rev, a.repo, a.max_drop)
            except Exception as e:
                print("[FAIL] %s: %s" % (rev, e))
                bad += 1
                continue
            subj = _git(["log", "-1", "--format=%s", rev], a.repo)
            subj = subj[0][:60] if subj else ""
            verdict = "FAIL" if ndel > a.max_drop else " OK "
            print("[%s] %s %s  删除 %d / 新增 %d  %s"
                  % (verdict, rev[:9], note, ndel, nadd, subj))
            for p in sample:
                print("       删: %s" % p)
            if ndel > len(sample):
                print("       …还有 %d 个" % (ndel - len(sample)))
            bad += 1 if ndel > a.max_drop else 0
        print("=" * 64)
        print(" 目录树体检：%d 项不通过" % bad if bad else " 目录树体检：通过")
        return 1 if bad else 0

    bad = gate(a.branches, a.max_drop, a.allow_shrink, a.repo)
    print("=" * 64)
    if bad:
        print(" 目录树体检：%d 项不通过 —— 先查清再推" % bad)
    else:
        print(" 目录树体检：通过（没有异常骤降）")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
