#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""差分驱动器（E4）。

负责把「官方基线」与「被测实现」两段跑起来，并保证两段确实是**两个不同的
共享对象**。

为什么需要它
------------
`AGENTS.md` §9.2 要求「基线与被测跑在**同一个进程生命周期内的两段**」。
但 glibc 的 ``dlopen()`` 按 **DT_SONAME 去重**：进程里已经有一个
``DT_SONAME=libcudart.so.13`` 的对象时，再 ``dlopen()`` 另一路径下同 soname
的文件，拿到的是**第一个对象**。

若不处理，「被测」那段其实又跑了一遍「基线」→ 差分永远全绿 → **假阴性**。
这是差分框架最危险的失效模式，必须在框架层堵死。

做法
----
把两份库各复制一份到临时目录，用 :mod:`elf_soname` 把**副本**的 DT_SONAME 改成
唯一名字（``oc_base_0`` / ``oc_subj_0``），于是 glibc 会把它们当成两个对象同时
加载；两段在**同一个进程**里依次执行。

安全网
------
跑完后用 ``dladdr()`` 反查两段**真正被加载**的文件路径。若两者相同 → 说明隔离
失败 → **直接中止**（退出码 5），绝不产出「全绿」的假结果。

子命令
------
``two-segment``  同一进程内跑两段（首选）
``probe``        只跑一段（用于「替换后」那次端到端验证）
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import elf_soname  # noqa: E402
import probe_cudart  # noqa: E402

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2
EXIT_ISOLATION_FAILED = 5


def _isolated_name(original: str, role: str, index: int) -> str:
    """造一个不比原名长、且唯一的新 soname。"""
    candidate = f"oc_{role}_{index}"
    if len(candidate) > len(original):
        candidate = candidate[:len(original)]
    return candidate


def _prepare_isolated(src: str, dst: str, role: str, index: int) -> Dict[str, Any]:
    """复制并改写 DT_SONAME，返回隔离信息。"""
    original = elf_soname.read_soname(src)
    info: Dict[str, Any] = {
        "source": os.path.realpath(src),
        "source_soname": original,
        "isolated_path": os.path.abspath(dst),
    }
    if original is None:
        info["isolated"] = False
        info["reason"] = "该库没有 DT_SONAME，无法隔离（glibc 会按路径去重）"
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o755)
        return info
    new_name = _isolated_name(original, role, index)
    elf_soname.patch_soname(src, dst, new_name)
    info["isolated"] = True
    info["isolated_soname"] = new_name
    return info


def _run_segment(lib_path: str, catalogue: Dict[str, Any]) -> Dict[str, Any]:
    return probe_cudart.run_probe(lib_path, catalogue)


def cmd_two_segment(args: argparse.Namespace) -> int:
    with open(args.cases, "r", encoding="utf-8") as fh:
        catalogue = json.load(fh)

    os.makedirs(args.work_dir, exist_ok=True)
    iso_dir = os.path.join(args.work_dir, "isolated")
    os.makedirs(iso_dir, exist_ok=True)

    isolation: Dict[str, Any] = {"mode": "two-segment", "segments": {}}

    base_iso = os.path.join(iso_dir, "base")
    subj_iso = os.path.join(iso_dir, "subj")
    try:
        isolation["segments"]["baseline"] = _prepare_isolated(args.baseline_lib, base_iso, "base", 0)
        isolation["segments"]["subject"] = _prepare_isolated(args.subject_lib, subj_iso, "subj", 0)
    except elf_soname.ElfError as exc:
        print(f"[driver] 隔离失败：{exc}", file=sys.stderr)
        isolation["error"] = str(exc)
        isolation["mode"] = "failed"
        _write_json(os.path.join(args.out_dir, "isolation.json"), isolation)
        return EXIT_ISOLATION_FAILED

    # 两段在**同一个进程**里依次执行
    baseline_doc = _run_segment(base_iso, catalogue)
    subject_doc = _run_segment(subj_iso, catalogue)

    b_dl = (baseline_doc.get("library_under_test") or {}).get("dladdr_fname")
    s_dl = (subject_doc.get("library_under_test") or {}).get("dladdr_fname")
    distinct = bool(b_dl and s_dl and os.path.realpath(b_dl) != os.path.realpath(s_dl))
    isolation["baseline_dladdr_fname"] = b_dl
    isolation["subject_dladdr_fname"] = s_dl
    isolation["distinct_objects"] = distinct

    os.makedirs(args.out_dir, exist_ok=True)
    _write_json(os.path.join(args.out_dir, "baseline.json"), baseline_doc)
    _write_json(os.path.join(args.out_dir, "subject.json"), subject_doc)
    _write_json(os.path.join(args.out_dir, "isolation.json"), isolation)

    if not distinct:
        print("", file=sys.stderr)
        print("╔══════════════════════════════════════════════════════════════╗", file=sys.stderr)
        print("║  P0：两段加载到的是同一个共享对象 —— 差分结果无效（假阴性）    ║", file=sys.stderr)
        print("╚══════════════════════════════════════════════════════════════╝", file=sys.stderr)
        print(f"[driver] baseline={b_dl}", file=sys.stderr)
        print(f"[driver] subject ={s_dl}", file=sys.stderr)
        return EXIT_ISOLATION_FAILED

    print(f"[driver] 两段同一进程完成（对象互异已确认）：baseline={b_dl} / subject={s_dl}")
    return EXIT_OK


def cmd_probe(args: argparse.Namespace) -> int:
    """单段运行（子进程），用于「替换后」那次端到端验证。"""
    with open(args.cases, "r", encoding="utf-8") as fh:
        catalogue = json.load(fh)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    doc = _run_segment(args.lib, catalogue)
    _write_json(os.path.abspath(args.out), doc)
    dl = (doc.get("library_under_test") or {}).get("dladdr_fname")
    print(f"[driver] 单段完成：{args.lib} -> {args.out}（实际加载 {dl}）")
    return EXIT_OK


def _write_json(path: str, doc: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="OpenCuda 差分驱动器")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("two-segment", help="同一进程内跑「官方基线」与「被测」两段")
    p.add_argument("--baseline-lib", required=True)
    p.add_argument("--subject-lib", required=True)
    p.add_argument("--cases", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--work-dir", required=True)
    p.set_defaults(func=cmd_two_segment)

    p = sub.add_parser("probe", help="单段运行（子进程）")
    p.add_argument("--lib", required=True)
    p.add_argument("--cases", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_probe)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
