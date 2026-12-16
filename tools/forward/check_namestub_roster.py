#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""名称级转发桩 roster 完整性守卫（P1 教训 · 2026-12-16）。

背景
----
gen_forwarders 的名称级桩名单 = full_surface.csv 的 `binding=missing` 行
∪ `binding=W` 且 notes 含 `_NAMESTUB_NOTES_MARKER`（「名称级转发桩」）的行
（名单持久化机制，见 gen_forwarders.py L729-783）。

**P1 事故（2026-12-16）**：PM 三次重写 W 符号 notes（ba1801b / 807083a /
SA-0136）丢弃了「名称级转发桩」标记串 → 干净构建 roster 静默缩小 13 个
（5 cublas Backdoor/EnvMode + 4 cudnn + 4 bdmm）→ 名称级桩丢失 →
**Qwen3.5 的 cusolver 需要 cublasSetEnvironmentMode@libcublas.so.13 →
dlopen 失败**。生成器 docstring 明文警告过这种漂移（「名单会静默变空，
守卫拦不住」）—— 本脚本就是那个守卫。

判据
----
当前 roster（W + 标记）的符号集合 vs 基线快照
（docs/callgraph/namestub_roster.baseline）。任何差异（丢/多）→ 失败：
- 丢 = 疑似重写 notes 丢标记（恢复标记，或若 legitimately 变 T/重分类则 --update）；
- 多 = 新名称级桩（确认合法后 --update 重建基线）。

合法变更（桩→T / 新 EP / 重分类）→ `python3 tools/forward/check_namestub_roster.py --update`
重建基线（基线随分支提交，变更可追溯）。

用法
----
    python3 tools/forward/check_namestub_roster.py          # 校验（prepush ⑧ 调用）
    python3 tools/forward/check_namestub_roster.py --update # 重建基线（合法变更后）
"""
from __future__ import annotations

import csv
import io
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SURFACE = os.path.join(_REPO, "docs", "callgraph", "full_surface.csv")
_BASELINE = os.path.join(_REPO, "docs", "callgraph", "namestub_roster.baseline")
_MARKER = "名称级转发桩"  # 必须与 gen_forwarders._NAMESTUB_NOTES_MARKER 逐字一致


def _current_roster():
    """full_surface.csv → 排序的 (library,symbol) 列表（W + 标记）。"""
    if not os.path.exists(_SURFACE):
        sys.stderr.write(f"[roster-guard] 找不到 {_SURFACE}\n")
        sys.exit(2)
    with io.open(_SURFACE, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return sorted(
        f"{r['library']},{r['symbol']}"
        for r in rows
        if r.get("binding") == "W" and _MARKER in (r.get("notes") or "")
    )


def _write_baseline(roster):
    with io.open(_BASELINE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(roster) + "\n")


def _read_baseline():
    if not os.path.exists(_BASELINE):
        sys.stderr.write(f"[roster-guard] 找不到基线 {_BASELINE}\n")
        sys.exit(2)
    with io.open(_BASELINE, "r", encoding="utf-8") as fh:
        return sorted(line.strip() for line in fh if line.strip())


def main(argv):
    roster = _current_roster()

    if "--update" in argv:
        old = _read_baseline() if os.path.exists(_BASELINE) else []
        _write_baseline(roster)
        print(f"[roster-guard] 基线已重建：{len(old)} → {len(roster)} 符号")
        lost = sorted(set(old) - set(roster))
        gained = sorted(set(roster) - set(old))
        for s in lost:
            print(f"    - {s}")
        for s in gained:
            print(f"    + {s}")
        return 0

    base = _read_baseline()
    cur_set, base_set = set(roster), set(base)
    lost = sorted(base_set - cur_set)
    gained = sorted(cur_set - base_set)

    if not lost and not gained:
        print(f"[roster-guard] ✓ 名称级桩 roster 完整：{len(roster)} 符号 == 基线")
        return 0

    print(f"[roster-guard] ✗ 名称级桩 roster 变化！基线={len(base)} 当前={len(roster)}", file=sys.stderr)
    if lost:
        print(f"  丢失 {len(lost)} 个（疑似重写 notes 丢「{_MARKER}」标记）：", file=sys.stderr)
        for s in lost:
            print(f"    - {s}", file=sys.stderr)
    if gained:
        print(f"  新增 {len(gained)} 个（新名称级桩？）：", file=sys.stderr)
        for s in gained:
            print(f"    + {s}", file=sys.stderr)
    print("", file=sys.stderr)
    print("  → 非合法变更：恢复丢失符号 notes 里的「%s」标记（gen_forwarders roster 键）。" % _MARKER, file=sys.stderr)
    print("  → 合法变更（桩→T / 新 EP / 重分类）：python3 tools/forward/check_namestub_roster.py --update", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
