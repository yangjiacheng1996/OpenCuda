#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · 全量实现进度表（full_surface.csv）

人类 2026-12-03 定下的路线（周报 §54）：

    阶段 1  实现**强符号 T** 的相关函数（把已经接管的做扎实）
    阶段 2  实现**全部 cuda runtime 函数**（runtime 是基座，不能漏任何基座函数）
    阶段 3  补齐**剩余 cuda-x 函数**（最终：全部函数都由我们实现）

本工具把这条路线变成**可度量的表**：
对每个承载库，列出**官方导出的全部符号**，标出我们当前的绑定形态：

    T        我们自己的强定义（= 已实现）
    W        自动生成的弱桩（= 转发官方，尚未实现）
    missing  官方有、我们**既没实现也没转发**（= 连兜底都没有，框架一调就崩）

并给每个符号标上**阶段**与**是否在实测调用图里出现过**。

用法（在 WSL 里跑）：
    python3 tools/coverage/full_surface.py \
        --real-dir  ~/opencuda-build-pm-s2v/cuda-real \
        --prod-dir  ~/opencuda-build-pm-s2v \
        --coverage   docs/callgraph/coverage.csv \
        --out        docs/callgraph/full_surface.csv
"""
import argparse
import csv
import os
import subprocess
import sys

# 承载库 → (官方 soname, 我们的产物文件名, 阶段)
# 阶段 1 = 现有强符号相关；阶段 2 = runtime 基座；阶段 3 = 其余 CUDA-X。
CARRIERS = [
    ("libcudart.so.13", "libcudart.so.13", 2),
    ("libcublas.so.13", "libcublas.so.13", 3),
    ("libcublasLt.so.13", "libcublasLt.so.13", 3),
    ("libcudnn.so.9", "libcudnn.so.9", 3),
]

LIBRARY_LABEL = {
    "libcudart.so.13": "libcudart",
    "libcublas.so.13": "cublas",
    "libcublasLt.so.13": "cublasLt",
    "libcudnn.so.9": "cudnn",
}


def nm_symbols(path, defined_only=True):
    """返回 {符号名: 绑定形态}；绑定形态取自 nm 的第二列（T/W/...）。"""
    cmd = ["nm", "-D", "--defined-only", path] if defined_only else ["nm", "-D", path]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit("nm 失败：%s\n%s" % (path, out.stderr))
    result = {}
    for line in out.stdout.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        kind, name = parts[1], parts[2]
        if kind in ("T", "W", "V", "D", "B", "R"):
            result[name.split("@")[0]] = kind
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-dir", required=True, help="改名副本目录（官方原件的副本）")
    ap.add_argument("--prod-dir", required=True, help="我们的产物目录")
    ap.add_argument("--coverage", default="docs/callgraph/coverage.csv")
    ap.add_argument("--out", default="docs/callgraph/full_surface.csv")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args(argv)

    # 实测调用图：symbol → calls
    observed = {}
    if os.path.exists(args.coverage):
        with open(args.coverage, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    observed[row["symbol"]] = int(row.get("calls") or 0)
                except ValueError:
                    observed[row["symbol"]] = 0

    # ── 保留人工填写的两列（owner / notes）─────────────────────────────────
    #
    # ⚠️ 这两列是**人工维护**的：
    #   owner = Sub Agent 登记表里的句柄（SA-xxxx）；
    #   notes = 「这个符号最终为什么还是转发」「行为差异」「待办」等。
    # AGENTS.md §3.3 / §3.4 要求「转发只保留给少数无法自研的符号，
    # 且**必须逐个记录原因**」—— 原因就记在这里。
    #
    # 生成器每次都会重写整张表 → 若不做「带过来」，这些记录会被**静默清空**。
    # → 重生成前先读旧表，按 symbol 把 owner/notes 带过来。
    carried = {}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row.get("library", ""), row.get("symbol", ""))
                owner = (row.get("owner") or "").strip()
                notes = (row.get("notes") or "").strip()
                if owner or notes:
                    carried[key] = (owner, notes)

    rows = []
    summary = []
    unscan = []  # SSOT 护栏：扫不了的承载库（路径错/产物缺）
    for soname, prod_name, stage in CARRIERS:
        real_path = os.path.join(args.real_dir, soname + ".real")
        prod_path = os.path.join(args.prod_dir, prod_name)
        if not os.path.exists(real_path):
            real_path = os.path.join(args.real_dir, soname)
        if not os.path.exists(real_path) or not os.path.exists(prod_path):
            unscan.append((soname, real_path, prod_path))
            summary.append((LIBRARY_LABEL.get(soname, soname), -1, -1, -1, -1))
            continue
        official = nm_symbols(real_path)
        ours = nm_symbols(prod_path)
        counts = {"T": 0, "W": 0, "missing": 0}
        for sym, kind in sorted(official.items()):
            binding = ours.get(sym, "missing")
            if binding == "T":
                counts["T"] += 1
            elif binding == "W":
                counts["W"] += 1
            else:
                counts["missing"] += 1
                binding = "missing"
            # 阶段 1 = 我们**已经**接管的（T）；其余按库归属阶段 2/3
            sym_stage = 1 if binding == "T" else stage
            lib = LIBRARY_LABEL.get(soname, soname)
            owner, notes = carried.get((lib, sym), ("", ""))
            rows.append({
                "library": lib,
                "soname": soname,
                "symbol": sym,
                "binding": binding,
                "stage": sym_stage,
                "observed": "1" if sym in observed else "0",
                "calls": observed.get(sym, 0),
                "owner": owner,
                "notes": notes,
            })
        summary.append((LIBRARY_LABEL.get(soname, soname), len(official),
                        counts["T"], counts["W"], counts["missing"]))

    if not args.summary_only:
        # ── SSOT 护栏（2026-12-06 空表事故的教训）──────────────────────────
        # full_surface.csv 是 SSOT-2：部分扫描就落盘 = 该库的行整体消失，
        # 且人工维护的 owner/notes 的 carry-over 来源也被销毁（下次再生成
        # 读旧表带不动）。所以：**任何承载库扫不了 → 拒绝写、非零退出**。
        if unscan:
            print("拒绝写出 %s：以下承载库无法扫描（--real-dir/--prod-dir 路径错或产物缺失？）：" % args.out)
            for soname, rp, pp in unscan:
                print("  %s" % LIBRARY_LABEL.get(soname, soname))
                print("    real 不存在: %s" % rp)
                print("    prod 不存在: %s" % pp)
            print("修正路径后重跑。部分表会删除该库的现有行并销毁 owner/notes 记录。")
            return 2
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        fields = ["library", "soname", "symbol", "binding", "stage", "observed",
                  "calls", "owner", "notes"]
        with open(args.out, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields,
                                    lineterminator="\n")  # 仓库统一 LF
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    print("库            官方导出   T(已实现)  W(转发)   missing(无兜底)")
    tot = [0, 0, 0, 0]
    for name, total, t, w, m in summary:
        print("  %-12s %6s %9s %9s %9s" % (name, total, t, w, m))
        if total >= 0:
            tot[0] += total
            tot[1] += t
            tot[2] += w
            tot[3] += m
    print("  %-12s %6d %9d %9d %9d" % ("合计", tot[0], tot[1], tot[2], tot[3]))
    if tot[0]:
        print("  已实现率（官方导出里我们自己有实现的）= %.1f%%" % (100.0 * tot[1] / tot[0]))
        print("  兜底覆盖率（含转发）              = %.1f%%" % (100.0 * (tot[1] + tot[2]) / tot[0]))
    if not args.summary_only:
        print("  已写出：%s（%d 行）" % (args.out, len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
