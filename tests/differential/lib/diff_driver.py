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

图族用例的**逐用例子进程隔离**（ISSUE-0007 · SA-0068）
------------------------------------------------------
图生命周期链（Create→…→Destroy）在「同一进程跑两遍」时会**间歇性段错误**
（PM 实测 rc=139，official-vs-official 也崩；与加载哪个库无关）。根因未完全
钉死（与具体序列 / 时序相关），因此 harness 不再赌它不发生：

* 用例 id 匹配 ``--isolate-prefix``（默认 ``runtime.graph_``）的，**每条用例
  每个侧各起一个独立子进程**（复用 :mod:`probe_cudart` 的单段 CLI）；
* 其余用例保持现有双段模式（语义不变）；
* 子进程段错误 / 超时 → 该用例记为 ``status=error`` 并保留证据（比对会判
  FAIL），**不再带崩整个运行**；
* 每个子进程同样做 dladdr 归属反查：加载的不是该侧隔离副本 → 隔离失败
  （退出码 5），绝不产出假结果。

子命令
------
``two-segment``  同一进程内跑两段（首选；图族用例自动走子进程隔离）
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

# 图族用例的默认隔离前缀（ISSUE-0007 · SA-0068）：匹配的用例**每条每个侧
# 各起一个独立子进程**。可用 --isolate-prefix 覆盖 / 追加。
DEFAULT_ISOLATE_PREFIXES = ("runtime.graph_",)

# 单个隔离子进程的最长等待（秒）。CUDA 初始化通常 1~3 秒，这里给足余量；
# 超时按「子进程异常」处理（记 error，不带崩整个运行）。
ISOLATED_CASE_TIMEOUT = 600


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


def _split_catalogue(catalogue: Dict[str, Any],
                     prefixes: Sequence[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """按 id 前缀把目录拆成（双段用例, 隔离子进程用例），各自保持原顺序。"""
    inproc: List[Dict[str, Any]] = []
    isolated: List[Dict[str, Any]] = []
    for spec in catalogue.get("cases", []):
        cid = str(spec.get("id", ""))
        if prefixes and cid.startswith(tuple(prefixes)):
            isolated.append(spec)
        else:
            inproc.append(spec)
    return inproc, isolated


def _sub_catalogue(catalogue: Dict[str, Any], specs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """用同一份目录元数据 + 指定的用例子集，造一个子目录。"""
    doc = dict(catalogue)
    doc["cases"] = specs
    return doc


def _error_record(spec: Dict[str, Any], library: Optional[str], error: str) -> Dict[str, Any]:
    """造一条「用例执行失败」的记录（字段形态与探针的正常记录一致）。"""
    return {
        "id": spec["id"],
        "library": spec.get("library", library),
        "symbol": spec.get("symbol", ""),
        "title": spec.get("title", spec["id"]),
        "expect": spec.get("expect", "success"),
        "expect_error_code": spec.get("expect_error_code"),
        "tags": spec.get("tags", []),
        "status": "error",
        "error": error,
        "checks": {},
    }


def _run_isolated_case(probe_py: str, lib_path: str, catalogue: Dict[str, Any],
                       spec: Dict[str, Any], iso_dir: str, side: str,
                       index: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """在**独立子进程**里跑一条用例（探针的单段 CLI），返回（记录, 运行信息）。

    子进程段错误 / 超时 / 探针异常 → 记录 status=error 并保留证据；
    dladdr 归属反查交给调用方（run_info["dladdr_matches"]）。
    """
    case_id = spec["id"]
    cat_path = os.path.join(iso_dir, f"case_{side}_{index}.catalogue.json")
    out_path = os.path.join(iso_dir, f"case_{side}_{index}.json")
    _write_json(cat_path, _sub_catalogue(catalogue, [spec]))

    cmd = [sys.executable, probe_py, "--lib", lib_path, "--cases", cat_path, "--out", out_path]
    run_info: Dict[str, Any] = {
        "side": side,
        "case_id": case_id,
        "lib": os.path.abspath(lib_path),
        "rc": None,
        "dladdr_fname": None,
        "dladdr_matches": None,
    }
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=ISOLATED_CASE_TIMEOUT)
    except subprocess.TimeoutExpired:
        run_info["rc"] = "timeout"
        err = (f"隔离子进程超时（>{ISOLATED_CASE_TIMEOUT}s）：{case_id}")
        return _error_record(spec, catalogue.get("library"), err), run_info
    except OSError as exc:
        run_info["rc"] = "spawn-error"
        err = f"隔离子进程无法启动：{type(exc).__name__}: {exc}"
        return _error_record(spec, catalogue.get("library"), err), run_info

    run_info["rc"] = proc.returncode
    if proc.returncode != 0:
        # 段错误（负 rc / 139 等）、探针致命错误（2）……全部留证据
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        tail_str = " | ".join(tail[-3:]) if tail else ""
        err = (f"隔离子进程异常退出 rc={proc.returncode}"
               + (f"：{tail_str}" if tail_str else ""))
        return _error_record(spec, catalogue.get("library"), err), run_info

    try:
        with open(out_path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        run_info["rc"] = "unreadable-output"
        err = f"隔离子进程输出不可读：{type(exc).__name__}: {exc}"
        return _error_record(spec, catalogue.get("library"), err), run_info

    cases = doc.get("cases") or []
    if len(cases) != 1 or cases[0].get("id") != case_id:
        err = f"隔离子进程输出与用例不符（期望 1 条 {case_id}）"
        return _error_record(spec, catalogue.get("library"), err), run_info

    dl = (doc.get("library_under_test") or {}).get("dladdr_fname")
    run_info["dladdr_fname"] = dl
    if dl:
        run_info["dladdr_matches"] = (
            os.path.realpath(dl) == os.path.realpath(lib_path))
    return cases[0], run_info


def cmd_two_segment(args: argparse.Namespace) -> int:
    with open(args.cases, "r", encoding="utf-8") as fh:
        catalogue = json.load(fh)

    prefixes = tuple(args.isolate_prefix) if args.isolate_prefix else DEFAULT_ISOLATE_PREFIXES
    inproc_specs, iso_specs = _split_catalogue(catalogue, prefixes)

    os.makedirs(args.work_dir, exist_ok=True)
    iso_dir = os.path.join(args.work_dir, "isolated")
    os.makedirs(iso_dir, exist_ok=True)

    isolation: Dict[str, Any] = {"mode": "two-segment", "segments": {},
                                 "isolate_prefixes": list(prefixes)}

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

    # ① 双段用例：两段在**同一个进程**里依次执行（语义与原来完全一致）
    inproc_catalogue = _sub_catalogue(catalogue, inproc_specs)
    baseline_doc = _run_segment(base_iso, inproc_catalogue)
    subject_doc = _run_segment(subj_iso, inproc_catalogue)

    b_dl = (baseline_doc.get("library_under_test") or {}).get("dladdr_fname")
    s_dl = (subject_doc.get("library_under_test") or {}).get("dladdr_fname")
    distinct = bool(b_dl and s_dl and os.path.realpath(b_dl) != os.path.realpath(s_dl))
    isolation["baseline_dladdr_fname"] = b_dl
    isolation["subject_dladdr_fname"] = s_dl
    isolation["distinct_objects"] = distinct

    os.makedirs(args.out_dir, exist_ok=True)
    if not distinct:
        print("", file=sys.stderr)
        print("╔══════════════════════════════════════════════════════════════╗", file=sys.stderr)
        print("║  P0：两段加载到的是同一个共享对象 —— 差分结果无效（假阴性）    ║", file=sys.stderr)
        print("╚══════════════════════════════════════════════════════════════╝", file=sys.stderr)
        print(f"[driver] baseline={b_dl}", file=sys.stderr)
        print(f"[driver] subject ={s_dl}", file=sys.stderr)
        _write_json(os.path.join(args.out_dir, "isolation.json"), isolation)
        return EXIT_ISOLATION_FAILED

    # ② 图族（前缀匹配）用例：**每条用例每个侧各起一个独立子进程**
    #    （ISSUE-0007：图生命周期链在同进程跑两遍会间歇性段错误）
    isolated_runs: List[Dict[str, Any]] = []
    if iso_specs:
        probe_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_cudart.py")
        b_by_id: Dict[str, Dict[str, Any]] = {c["id"]: c for c in baseline_doc.get("cases", [])}
        s_by_id: Dict[str, Dict[str, Any]] = {c["id"]: c for c in subject_doc.get("cases", [])}
        isolation_failure: Optional[str] = None
        for side, lib in (("baseline", base_iso), ("subject", subj_iso)):
            for idx, spec in enumerate(iso_specs):
                rec, run_info = _run_isolated_case(
                    probe_py, lib, catalogue, spec, iso_dir, side, idx)
                isolated_runs.append(run_info)
                if side == "baseline":
                    b_by_id[spec["id"]] = rec
                else:
                    s_by_id[spec["id"]] = rec
                # 归属反查：子进程加载的必须正是该侧的隔离副本
                if run_info["dladdr_matches"] is False and isolation_failure is None:
                    isolation_failure = (
                        f"隔离子进程归属反查失败（{side}/{spec['id']}）："
                        f"dladdr={run_info['dladdr_fname']} 期望={lib}"
                    )
        isolation["isolated_cases"] = {
            "count": len(iso_specs),
            "runs": isolated_runs,
        }

        if isolation_failure is not None:
            print(f"[driver] P0：{isolation_failure}", file=sys.stderr)
            isolation["error"] = isolation_failure
            isolation["mode"] = "failed"
            _write_json(os.path.join(args.out_dir, "isolation.json"), isolation)
            return EXIT_ISOLATION_FAILED

        # ③ 按目录原顺序合并（双段记录 + 隔离记录）
        for doc, by_id in ((baseline_doc, b_by_id), (subject_doc, s_by_id)):
            merged: List[Dict[str, Any]] = []
            for spec in catalogue.get("cases", []):
                rec = by_id.get(spec["id"])
                if rec is None:
                    rec = _error_record(spec, catalogue.get("library"),
                                        "driver 内部错误：用例记录丢失")
                merged.append(rec)
            doc["cases"] = merged

    _write_json(os.path.join(args.out_dir, "baseline.json"), baseline_doc)
    _write_json(os.path.join(args.out_dir, "subject.json"), subject_doc)
    _write_json(os.path.join(args.out_dir, "isolation.json"), isolation)

    if iso_specs:
        crashed = [r for r in isolated_runs if r["rc"] != 0]
        print(f"[driver] 两段同一进程完成（对象互异已确认）：baseline={b_dl} / subject={s_dl}")
        print(f"[driver] 图族隔离：{len(iso_specs)} 条用例 × 2 侧 = {len(isolated_runs)} "
              f"个独立子进程完成（异常 {len(crashed)} 个）")
    else:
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
    p.add_argument(
        "--isolate-prefix", action="append", default=None, metavar="PREFIX",
        help="用例 id 以此前缀开头的，每条用例每个侧各起一个独立子进程"
             f"（可重复；默认 {list(DEFAULT_ISOLATE_PREFIXES)} —— 图族用例，ISSUE-0007）",
    )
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
