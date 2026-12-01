#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · E3 · 覆盖率报告生成器

读 `docs/callgraph/coverage.csv`（SSOT）→ 生成 `docs/reports/coverage.md`。

报告必须给出 `AGENTS.md` §4.2 的三个派生指标：

* **覆盖率** = `implemented` 行数 / 总行数（按库、按 priority 分别统计）
* **转发率** = `forwarded` / 总行数
* **关键路径未覆盖率** = `priority=P0 且 status≠implemented` 的行数
  —— 这是**唯一的「能否跑通」红线指标**

接口契约（`scripts/run_all.sh` 已固化）：
  环境变量 OPENCUDA_OUT_DIR        报告输出目录（默认 docs/reports）
  环境变量 OPENCUDA_COVERAGE_CSV   覆盖率矩阵路径（默认 docs/callgraph/coverage.csv）
  产出：${OPENCUDA_OUT_DIR}/coverage.md
"""

from __future__ import annotations

import csv
import os
import sys
from typing import Dict, List

EXPECTED_HEADER = [
    "library", "symbol", "calls", "priority", "dtypes", "shapes", "status",
    "owner", "impl_path", "test_path", "tolerance", "notes",
]

VALID_STATUS = {"uncovered", "forwarded", "implemented", "blocked"}
VALID_PRIORITY = {"P0", "P1", "P2"}


def pct(num: int, den: int) -> str:
    if den == 0:
        return "n/a"
    return "%.1f%%" % (100.0 * num / den)


def main() -> int:
    out_dir = os.environ.get("OPENCUDA_OUT_DIR", "docs/reports")
    csv_path = os.environ.get("OPENCUDA_COVERAGE_CSV", "docs/callgraph/coverage.csv")
    out_path = os.path.join(out_dir, "coverage.md")

    if not os.path.exists(csv_path):
        print("[gen_coverage] 找不到覆盖率矩阵：%s" % csv_path, file=sys.stderr)
        return 2

    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        rows = [r for r in reader if r and any(c.strip() for c in r)]

    problems: List[str] = []
    if header != EXPECTED_HEADER:
        problems.append("表头与 AGENTS.md §4.2 的 12 列不一致：\n  期望 %s\n  实际 %s"
                        % (",".join(EXPECTED_HEADER), ",".join(header)))
    for i, r in enumerate(rows, start=2):
        if len(r) != len(EXPECTED_HEADER):
            problems.append("第 %d 行字段数 %d ≠ %d" % (i, len(r), len(EXPECTED_HEADER)))
            continue
        if r[6] not in VALID_STATUS:
            problems.append("第 %d 行 status=%r 非法" % (i, r[6]))
        if r[3] not in VALID_PRIORITY:
            problems.append("第 %d 行 priority=%r 非法" % (i, r[3]))
        if r[6] == "implemented" and not (r[8] and r[9]):
            problems.append("第 %d 行 status=implemented 但 impl_path/test_path 为空" % i)

    total = len(rows)
    by_status: Dict[str, int] = {s: 0 for s in VALID_STATUS}
    by_lib: Dict[str, Dict[str, int]] = {}
    by_prio: Dict[str, Dict[str, int]] = {p: {s: 0 for s in VALID_STATUS} for p in VALID_PRIORITY}
    for r in rows:
        if len(r) != len(EXPECTED_HEADER):
            continue
        lib, status, prio = r[0], r[6], r[3]
        by_status[status] = by_status.get(status, 0) + 1
        by_lib.setdefault(lib, {s: 0 for s in VALID_STATUS})[status] += 1
        by_prio.setdefault(prio, {s: 0 for s in VALID_STATUS})[status] += 1

    implemented = by_status.get("implemented", 0)
    forwarded = by_status.get("forwarded", 0)
    uncovered = by_status.get("uncovered", 0)
    blocked = by_status.get("blocked", 0)

    p0_total = by_prio.get("P0", {}).get("uncovered", 0) + \
        by_prio.get("P0", {}).get("forwarded", 0) + \
        by_prio.get("P0", {}).get("implemented", 0) + \
        by_prio.get("P0", {}).get("blocked", 0)
    p0_missing = sum(1 for r in rows
                     if len(r) == len(EXPECTED_HEADER) and r[3] == "P0" and r[6] != "implemented")

    lines: List[str] = []
    lines.append("# OpenCuda 覆盖率报告")
    lines.append("")
    lines.append("> 数据来源：`%s`（SSOT，AGENTS.md §4.2）" % csv_path)
    lines.append("> 本报告由 `tools/coverage/gen_coverage.py` 生成，请勿手工编辑。")
    lines.append("")

    lines.append("## 1. 结论先行")
    lines.append("")
    lines.append("| 指标 | 数值 | 说明 |")
    lines.append("| --- | --- | --- |")
    lines.append("| 符号总数 | %d | 覆盖率矩阵的行数 |" % total)
    lines.append("| **覆盖率** | %s | `implemented` / 总行数 |" % pct(implemented, total))
    lines.append("| 转发率 | %s | `forwarded` / 总行数 |" % pct(forwarded, total))
    lines.append("| 未覆盖 | %s | `uncovered` / 总行数 |" % pct(uncovered, total))
    lines.append("| 阻塞 | %s | `blocked` / 总行数 |" % pct(blocked, total))
    lines.append("| **关键路径未覆盖率** | **%d** | `priority=P0 且 status≠implemented` 的行数（**唯一红线指标**） |"
                 % p0_missing)
    lines.append("| P0 符号总数 | %d | 阻塞级符号的规模 |" % p0_total)
    lines.append("")

    if problems:
        lines.append("> ⚠️ **矩阵自检未通过**（CI 应拦住这些问题）：")
        lines.append(">")
        for p in problems[:20]:
            lines.append("> - %s" % p.replace("\n", " "))
        lines.append("")

    lines.append("## 2. 按库统计")
    lines.append("")
    lines.append("| 库 | 总数 | implemented | forwarded | uncovered | blocked | 覆盖率 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for lib in sorted(by_lib):
        c = by_lib[lib]
        n = sum(c.values())
        lines.append("| `%s` | %d | %d | %d | %d | %d | %s |"
                     % (lib, n, c["implemented"], c["forwarded"], c["uncovered"],
                        c["blocked"], pct(c["implemented"], n)))
    lines.append("")

    lines.append("## 3. 按 priority 统计")
    lines.append("")
    lines.append("| priority | 总数 | implemented | forwarded | uncovered | blocked | 未覆盖率 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for p in ("P0", "P1", "P2"):
        c = by_prio.get(p, {s: 0 for s in VALID_STATUS})
        n = sum(c.values())
        miss = n - c["implemented"]
        lines.append("| **%s** | %d | %d | %d | %d | %d | %s |"
                     % (p, n, c["implemented"], c["forwarded"], c["uncovered"],
                        c["blocked"], pct(miss, n)))
    lines.append("")

    lines.append("## 4. 关键路径未覆盖清单（P0 且 status≠implemented）")
    lines.append("")
    p0_rows = [r for r in rows if len(r) == len(EXPECTED_HEADER)
               and r[3] == "P0" and r[6] != "implemented"]
    if not p0_rows:
        lines.append("（空）关键路径上的符号已全部实现。")
    else:
        lines.append("| 库 | 符号 | calls | status | 容差 | owner | 备注 |")
        lines.append("| --- | --- | ---: | --- | --- | --- | --- |")
        for r in sorted(p0_rows, key=lambda x: -int(x[2] or 0)):
            lines.append("| `%s` | `%s` | %s | %s | %s | %s | %s |"
                         % (r[0], r[1], r[2], r[6], r[10], r[7] or "-", r[11][:120]))
    lines.append("")

    lines.append("## 5. 高频符号 Top 20（实测调用次数）")
    lines.append("")
    top = sorted([r for r in rows if len(r) == len(EXPECTED_HEADER)],
                 key=lambda x: -int(x[2] or 0))[:20]
    lines.append("| 库 | 符号 | calls | priority | status | dtypes |")
    lines.append("| --- | --- | ---: | --- | --- | --- |")
    for r in top:
        lines.append("| `%s` | `%s` | %s | %s | %s | %s |"
                     % (r[0], r[1], r[2], r[3], r[6], r[4]))
    lines.append("")

    lines.append("## 6. 状态分布")
    lines.append("")
    lines.append("```")
    for s in sorted(VALID_STATUS):
        lines.append("%-12s %5d  %s" % (s, by_status.get(s, 0), "#" * (by_status.get(s, 0) // 2)))
    lines.append("```")
    lines.append("")

    lines.append("## 7. 指标口径")
    lines.append("")
    lines.append("* **覆盖率** = `implemented` 行数 / 总行数（按库、按 priority 分别统计）")
    lines.append("* **转发率** = `forwarded` / 总行数 —— 转发率高不是失败，是阶段性状态")
    lines.append("* **关键路径未覆盖率** = `priority=P0 且 status≠implemented` 的行数 —— "
                 "唯一的「能否跑通」红线指标")
    lines.append("* `calls` 列来自实测（调用图 JSON），禁止手填；容差与测试代码引用同一份配置")
    lines.append("")

    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")

    print("[gen_coverage] 写出 %s" % out_path)
    print("[gen_coverage] 总数=%d 覆盖率=%s 转发率=%s **关键路径未覆盖率=%d**"
          % (total, pct(implemented, total), pct(forwarded, total), p0_missing))
    if problems:
        for p in problems[:10]:
            print("[gen_coverage] ⚠️ %s" % p.replace("\n", " "), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
