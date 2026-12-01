#!/usr/bin/env python3
"""Sub Agent 登记表查询助手（无第三方依赖）。

用法示例：
    python3 docs/agents/query.py --list
    python3 docs/agents/query.py --symbol cudaMalloc
    python3 docs/agents/query.py --session ses_xxx
    python3 docs/agents/query.py --file tests/differential/
    python3 docs/agents/query.py --status doing
    python3 docs/agents/query.py --role impl
    python3 docs/agents/query.py --pitfall
    python3 docs/agents/query.py --id SA-0004
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REGISTRY = os.path.join(HERE, "registry.jsonl")


def load():
    if not os.path.exists(REGISTRY):
        return []
    rows = []
    with open(REGISTRY, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[警告] registry.jsonl 第 {lineno} 行解析失败：{exc}", file=sys.stderr)
    return rows


def brief(r):
    sym = ",".join(r.get("symbols") or []) or "-"
    return (f"{r.get('id','?'):<9}{r.get('status','?'):<11}{r.get('role','?'):<6}"
            f"{r.get('task','?'):<22}{sym[:46]:<46}{r.get('title','')[:44]}")


def show(r, verbose=False):
    print(f"── {r.get('id')}  {r.get('title')}  [{r.get('status')}]")
    print(f"   session : {r.get('session')}")
    print(f"   role    : {r.get('role')}    task: {r.get('task')}    branch: {r.get('branch')}")
    if r.get("symbols"):
        print(f"   symbols : {', '.join(r['symbols'])}")
    if r.get("files"):
        print(f"   files   : {', '.join(r['files'])}")
    if r.get("commits"):
        print(f"   commits : {', '.join(r['commits'])}")
    print(f"   时间    : {r.get('dispatched','?')} → {r.get('finished','(进行中)')}")
    print(f"   验收    : {r.get('verified')}")
    if r.get("reuse"):
        print(f"   可复用  : {r['reuse']}")
    for p in r.get("pitfalls") or []:
        print(f"   ⚠ 坑    : {p}")
    print()


def main():
    ap = argparse.ArgumentParser(description="查询 Sub Agent 登记表")
    ap.add_argument("--list", action="store_true", help="列出全部（简表）")
    ap.add_argument("--symbol", help="按 CUDA 符号查")
    ap.add_argument("--session", help="按会话 ID 查")
    ap.add_argument("--id", help="按句柄查")
    ap.add_argument("--file", help="按文件路径前缀查")
    ap.add_argument("--status", help="按状态查（dispatched/doing/done/failed/reverted）")
    ap.add_argument("--role", help="按角色查（E1..E5/build/impl/test/pm）")
    ap.add_argument("--pitfall", action="store_true", help="只列踩过坑的 Agent")
    ap.add_argument("--verbose", "-v", action="store_true", help="显示详情而非简表")
    args = ap.parse_args()

    rows = load()
    if not rows:
        print("登记表为空")
        return

    if args.list:
        print(f"{'ID':<9}{'STATUS':<11}{'ROLE':<6}{'TASK':<22}{'SYMBOLS':<46}TITLE")
        for r in rows:
            print(brief(r))
        print(f"\n共 {len(rows)} 个 Agent")
        return

    hit = []
    for r in rows:
        if args.symbol and args.symbol not in (r.get("symbols") or []):
            continue
        if args.session and args.session != r.get("session"):
            continue
        if args.id and args.id != r.get("id"):
            continue
        if args.file and not any(f.startswith(args.file) for f in (r.get("files") or [])):
            continue
        if args.status and r.get("status") != args.status:
            continue
        if args.role and r.get("role") != args.role:
            continue
        if args.pitfall and not (r.get("pitfalls") or []):
            continue
        hit.append(r)

    if not hit:
        print("无匹配")
        return
    if args.verbose:
        for r in hit:
            show(r)
    else:
        print(f"{'ID':<9}{'STATUS':<11}{'ROLE':<6}{'TASK':<22}{'SYMBOLS':<46}TITLE")
        for r in hit:
            print(brief(r))
        print(f"\n共 {len(hit)} 条")


if __name__ == "__main__":
    main()
