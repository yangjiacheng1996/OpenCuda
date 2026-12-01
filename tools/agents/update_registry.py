#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""更新 registry.jsonl 里**指定 id** 那一行的字段（其余行逐字节保留）。

AGENTS.md §1.15：派单后回填 session；验收后回填 status/verified/finished/commits/pitfalls。
「只追加，不重写历史行」指的是**不删行、不动别人的行** —— 本脚本只改目标行。
"""
import argparse
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REGISTRY = os.path.join(ROOT, "docs", "agents", "registry.jsonl")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--set", action="append", default=[],
                    help="key=value（value 是 JSON 字面量，字符串请加引号）")
    ap.add_argument("--append-list", action="append", default=[],
                    help="key=元素（追加到列表字段）")
    args = ap.parse_args(argv)

    with io.open(REGISTRY, encoding="utf-8", newline="") as fh:
        raw = fh.read()
    lines = raw.split("\n")
    trailing_newline = raw.endswith("\n")

    target = None
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if obj.get("id") == args.id:
            target = (i, obj)
            break
    if target is None:
        print("找不到 id=%s" % args.id, file=sys.stderr)
        return 1

    idx, obj = target
    for item in args.set:
        key, _, value = item.partition("=")
        try:
            obj[key] = json.loads(value)
        except ValueError:
            obj[key] = value
    for item in args.append_list:
        key, _, value = item.partition("=")
        obj.setdefault(key, []).append(value)

    lines[idx] = json.dumps(obj, ensure_ascii=False)
    out = "\n".join(lines)
    if trailing_newline and not out.endswith("\n"):
        out += "\n"
    with io.open(REGISTRY, "w", encoding="utf-8", newline="") as fh:
        fh.write(out)

    # 回读校验
    with io.open(REGISTRY, encoding="utf-8") as fh:
        check = [json.loads(l) for l in fh if l.strip()]
    got = [o for o in check if o.get("id") == args.id]
    if len(got) != 1:
        print("回读校验失败：%s 出现 %d 次" % (args.id, len(got)), file=sys.stderr)
        return 1
    print("[登记] %s 已更新：status=%s session=%s"
          % (args.id, got[0].get("status"), got[0].get("session")))
    print("[登记] 全表 %d 条，id 唯一 OK" % len(check))
    return 0


if __name__ == "__main__":
    sys.exit(main())
