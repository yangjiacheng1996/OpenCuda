#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PM 派单前的登记：registry.jsonl 追加一行 + coverage.csv 回填 owner。

用法：
    python3 tools/agents/register_dispatch.py --id SA-0019 --task T-m2-gemm-fp32 \
        --role impl --symbols cublasLtMatmul --files "src/kernels/,src/libcudart/cublaslt/..." \
        --notes "..."

只做两件事（AGENTS.md §1.15）：
  1. registry.jsonl 追加一行 status="dispatched"；
  2. coverage.csv 里对应符号的 owner 列填上该 id。

⚠️ **只追加，不重写历史行**（§1.11 / §1.15）。
"""
import argparse
import csv
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REGISTRY = os.path.join(ROOT, "docs", "agents", "registry.jsonl")
COVERAGE = os.path.join(ROOT, "docs", "callgraph", "coverage.csv")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--role", required=True)
    ap.add_argument("--symbols", default="", help="逗号分隔")
    ap.add_argument("--files", default="", help="逗号分隔")
    ap.add_argument("--notes", default="")
    ap.add_argument("--dispatched", default="")
    args = ap.parse_args(argv)

    entry = {
        "id": args.id,
        "role": args.role,
        "task": args.task,
        "status": "dispatched",
        "session": "",
        "dispatched": args.dispatched,
        "commits": [],
        "files": [f for f in args.files.split(",") if f],
        "symbols": [s for s in args.symbols.split(",") if s],
        "pitfalls": [],
        "notes": args.notes,
        "verified": False,
    }

    # 1) 登记表：只追加
    with io.open(REGISTRY, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print("[登记] registry.jsonl 追加 %s（%s）" % (args.id, args.task))

    # 2) 覆盖率矩阵：回填 owner
    if args.symbols:
        with io.open(COVERAGE, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
            fields = list(rows[0].keys())
        targets = set(s for s in args.symbols.split(",") if s)
        hit = []
        for r in rows:
            if r["symbol"] in targets:
                r["owner"] = args.id
                hit.append(r["symbol"])
        with io.open(COVERAGE, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print("[登记] coverage.csv owner ← %s：%s" % (args.id, ", ".join(hit) or "（无匹配）"))

    # 3) 回读校验：追加的那行必须真的在文件里
    with io.open(REGISTRY, encoding="utf-8") as fh:
        last = [l for l in fh if l.strip()][-1]
    got = json.loads(last)
    if got.get("id") != args.id:
        print("[FAIL] 回读校验失败：最后一行是 %s" % got.get("id"), file=sys.stderr)
        return 1
    print("[登记] 回读校验通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
