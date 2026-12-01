#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""官方 CUDA 库的**替换 / 还原**工具（E4）。

这是本项目风险最高的一环：替换官方 CUDA 库。红线踩中即 P0 事故。
本工具按 `AGENTS.md` §1.8「测试协调协议」实现：

  ③ 备份官方 CUDA（目录清单 + 每个文件的 sha256）
  ④ 执行替换
  ⑥ 还原官方 CUDA            ← finally 语义
  ⑦ 校验还原（文件存在 + 校验和匹配 + 可 dlopen）← 失败即 P0 事故

安全护栏（**硬失败**，不是警告）
--------------------------------
* 禁止触碰：``/usr/lib/wsl/``（WSL loader / 真实 Driver API / PTX JIT / GSP 固件）、
  ``/usr/local/cuda*``（apt 落位，含 ``compat/`` 与 ``stubs/``）、
  ``/usr/lib64/``、``/lib/x86_64-linux-gnu/``、``/opt/cuda*``；
* 目标必须落在 ``--allow-root`` 之内（默认：差分专用 venv 的 site-packages）；
* 任何路径里含 ``compat`` / ``stubs`` 段 → 直接拒绝；
* 替换只发生在**专用 venv** 里，绝不动 E3/E5 正在使用的 ``opencuda-venv``。

演练模式
--------
``drill`` 子命令会**故意制造还原失败**，确认本工具能检出并告警（而不是静默通过）。
按设计，演练在成功检出注入故障时**以非 0 退出**（退出码 3）——
这是「检出成功」，不是「工具坏了」。见 README「演练模式」。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_DRILL_DETECTED = 3      # 演练按预期检出注入的故障（**设计上就是非 0**）
EXIT_DRILL_MISSED = 4        # 演练没能检出注入的故障 —— 工具本身有问题
EXIT_USAGE = 2

# ── 红线：绝对禁止触碰的前缀 ─────────────────────────────────────────────
DENY_PREFIXES = (
    "/usr/lib/wsl/",            # WSL loader shim + 真实 Driver API + PTX JIT + GSP 固件
    "/usr/local/cuda",          # apt 落位（含 compat/ 与 stubs/）
    "/usr/local/cuda-13.0",
    "/opt/cuda",
    "/usr/lib64/",
    "/lib/x86_64-linux-gnu/",
    "/usr/lib/x86_64-linux-gnu/",
)
DENY_SEGMENTS = ("compat", "stubs")

DEFAULT_ALLOW_ROOT = "/home/lucy/opencuda-venv-diff/lib/python3.12/site-packages"


class GuardError(RuntimeError):
    """触碰红线 —— 立即失败，绝不继续。"""


class VerifyError(RuntimeError):
    """还原校验失败 —— P0 事故。"""


# ── 基础工具 ─────────────────────────────────────────────────────────────
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def guard_path(path: str, allow_root: str) -> str:
    """红线检查。返回规范化后的绝对路径；触碰红线直接抛 :class:`GuardError`。"""
    real = os.path.realpath(path)
    for prefix in DENY_PREFIXES:
        if real.startswith(prefix):
            raise GuardError(
                f"红线：禁止触碰 {real}（命中禁止前缀 {prefix}）—— "
                "WSL 驱动栈 / apt 落位 / compat / stubs 一律不动"
            )
    parts = real.split(os.sep)
    for seg in parts:
        if seg in DENY_SEGMENTS:
            raise GuardError(
                f"红线：路径 {real} 含 {seg}/ 段 —— compat 与 stubs 绝不可进库搜索路径"
            )
    root = os.path.realpath(allow_root)
    if not (real == root or real.startswith(root + os.sep)):
        raise GuardError(
            f"红线：{real} 不在允许根 {root} 之内 —— 替换只允许发生在专用目录内"
        )
    return real


def copy_atomic(src: str, dst: str) -> None:
    """同目录临时文件 + os.replace → 替换过程不会留下「半个文件」。"""
    dst_dir = os.path.dirname(dst)
    tmp = os.path.join(dst_dir, f".{os.path.basename(dst)}.opencuda-tmp.{os.getpid()}")
    shutil.copyfile(src, tmp)
    try:
        mode = os.stat(src).st_mode & 0o7777
        os.chmod(tmp, mode)
    except OSError:
        pass
    os.replace(tmp, dst)


def dlopen_ok(path: str, python: Optional[str] = None) -> Tuple[bool, str]:
    """在**子进程**里 dlopen —— 崩了也不会拖垮本工具。"""
    py = python or sys.executable
    code = (
        "import ctypes,os,sys\n"
        "try:\n"
        "    ctypes.CDLL(sys.argv[1], mode=os.RTLD_NOW|os.RTLD_LOCAL)\n"
        "except OSError as e:\n"
        "    print(e, file=sys.stderr); sys.exit(3)\n"
    )
    try:
        proc = subprocess.run(
            [py, "-c", code, path], capture_output=True, text=True, timeout=120
        )
    except subprocess.TimeoutExpired:
        return False, "dlopen 超时（120s）"
    except OSError as exc:
        return False, f"dlopen 无法启动子进程：{exc}"
    if proc.returncode == 0:
        return True, "ok"
    return False, (proc.stderr or "").strip() or f"dlopen 退出码 {proc.returncode}"


# ── 备份 ─────────────────────────────────────────────────────────────────
def _backup_one(real: str, name: str, allow_root: str,
                files_dir: str, manifest: List[Dict[str, Any]]) -> str:
    """把一个文件复制进备份区并登记到 manifest，返回它的 sha256。"""
    rel = os.path.relpath(real, allow_root)
    backup_path = os.path.join(files_dir, rel)
    os.makedirs(os.path.dirname(backup_path), exist_ok=True)
    copy_atomic(real, backup_path)
    digest = sha256_file(backup_path)
    manifest.append({
        "rel": rel,
        "target": real,
        "backup": backup_path,
        "sha256": digest,
        "size": os.path.getsize(backup_path),
        "mode": os.stat(backup_path).st_mode & 0o7777,
        "soname": name,
    })
    return digest


def cmd_backup(args: argparse.Namespace) -> int:
    allow_root = os.path.realpath(args.allow_root)
    out = os.path.abspath(args.out)
    files_dir = os.path.join(out, "files")
    os.makedirs(files_dir, exist_ok=True)

    manifest: List[Dict[str, Any]] = []
    listing: List[str] = []

    # 显式指定的文件（run.sh 传入 locate_libs.py 解析出的实际路径）
    for raw in args.libfile:
        real = guard_path(raw, allow_root)
        name = os.path.basename(real)
        src_dir = os.path.dirname(real)
        listing.append(f"# libfile {src_dir}")
        digest = _backup_one(real, name, allow_root, files_dir, manifest)
        listing.append(f"{digest}  {real}")

    for libdir in args.libdir:
        real_dir = os.path.realpath(libdir)
        guard_path(real_dir, allow_root)
        listing.append(f"# libdir {real_dir}")
        for name in sorted(os.listdir(real_dir)):
            src = os.path.join(real_dir, name)
            if not os.path.isfile(src) or os.path.islink(src):
                continue
            if args.match and not any(name.startswith(m) for m in args.match):
                continue
            real = guard_path(src, allow_root)
            digest = _backup_one(real, name, allow_root, files_dir, manifest)
            listing.append(f"{digest}  {real}")

    with open(os.path.join(out, "manifest.tsv"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("rel\ttarget\tsha256\tsize\tsoname\n")
        for m in manifest:
            fh.write(f"{m['rel']}\t{m['target']}\t{m['sha256']}\t{m['size']}\t{m['soname']}\n")
    with open(os.path.join(out, "listing.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(listing) + "\n")
    with open(os.path.join(out, "backup.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"created_at": time.time(), "allow_root": allow_root,
                   "entries": manifest}, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print(f"[replace] 已备份 {len(manifest)} 个文件 → {out}")
    for m in manifest:
        print(f"[replace]   {m['sha256'][:16]}…  {m['target']}")
    return EXIT_OK


def load_manifest(backup_dir: str) -> List[Dict[str, Any]]:
    path = os.path.join(backup_dir, "backup.json")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)["entries"]


# ── 替换 ─────────────────────────────────────────────────────────────────
def cmd_replace(args: argparse.Namespace) -> int:
    entries = load_manifest(args.backup)
    src_dir = os.path.realpath(args.source_dir)
    if not os.path.isdir(src_dir):
        print(f"[replace] 被测库目录不存在：{src_dir}", file=sys.stderr)
        return EXIT_FAIL
    log: List[Dict[str, Any]] = []
    replaced = 0
    for e in entries:
        candidate = os.path.join(src_dir, e["soname"])
        if not os.path.isfile(candidate):
            continue
        src_sha = sha256_file(candidate)
        copy_atomic(candidate, e["target"])
        dst_sha = sha256_file(e["target"])
        if dst_sha != src_sha:
            print(f"[replace] 替换后校验和不一致：{e['target']}", file=sys.stderr)
            return EXIT_FAIL
        replaced += 1
        log.append({"action": "replace", "at": time.time(), "target": e["target"],
                    "source": candidate, "sha256": dst_sha})
        print(f"[replace] 已替换 {e['target']}  sha256={dst_sha[:16]}…")
    if replaced == 0:
        print(f"[replace] {src_dir} 里没有任何可替换的库（按 soname 匹配）", file=sys.stderr)
        return EXIT_FAIL
    with open(os.path.join(args.backup, "replace.log"), "w", encoding="utf-8", newline="\n") as fh:
        for item in log:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[replace] 共替换 {replaced} 个库")
    return EXIT_OK


# ── 还原 ─────────────────────────────────────────────────────────────────
def cmd_restore(args: argparse.Namespace) -> int:
    entries = load_manifest(args.backup)
    log: List[Dict[str, Any]] = []
    for e in entries:
        if not os.path.isfile(e["backup"]):
            print(f"[replace] 备份缺失，无法还原：{e['backup']}", file=sys.stderr)
            return EXIT_FAIL
        copy_atomic(e["backup"], e["target"])
        log.append({"action": "restore", "at": time.time(), "target": e["target"],
                    "sha256": e["sha256"]})
        print(f"[replace] 已还原 {e['target']}")
    with open(os.path.join(args.backup, "restore.log"), "w", encoding="utf-8", newline="\n") as fh:
        for item in log:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return EXIT_OK


# ── 校验（文件存在 + 校验和匹配 + 可 dlopen）─────────────────────────────
def verify_entries(entries: List[Dict[str, Any]], check_dlopen: bool = True) -> Tuple[bool, List[str]]:
    problems: List[str] = []
    for e in entries:
        target = e["target"]
        if not os.path.isfile(target):
            problems.append(f"缺失：{target}")
            continue
        digest = sha256_file(target)
        if digest != e["sha256"]:
            problems.append(
                f"校验和不匹配：{target}\n    期望 {e['sha256']}\n    实际 {digest}"
            )
            continue
        if check_dlopen:
            ok, msg = dlopen_ok(target)
            if not ok:
                problems.append(f"无法 dlopen：{target}\n    {msg}")
    return (not problems), problems


def cmd_verify(args: argparse.Namespace) -> int:
    entries = load_manifest(args.backup)
    ok, problems = verify_entries(entries, check_dlopen=not args.no_dlopen)
    if ok:
        print(f"[replace] 校验通过：{len(entries)} 个文件 —— 存在 + sha256 匹配"
              f"{'' if args.no_dlopen else ' + 可 dlopen'}")
        return EXIT_OK
    print("", file=sys.stderr)
    print("╔══════════════════════════════════════════════════════════════╗", file=sys.stderr)
    print("║  P0 事故：还原校验失败 —— 立即停止后续测试并上报人类          ║", file=sys.stderr)
    print("╚══════════════════════════════════════════════════════════════╝", file=sys.stderr)
    for p in problems:
        print(f"[replace] {p}", file=sys.stderr)
    return EXIT_FAIL


# ── 演练：故意让还原失败，确认能检出 ─────────────────────────────────────
def cmd_drill(args: argparse.Namespace) -> int:
    sandbox = os.path.abspath(args.sandbox)
    shutil.rmtree(sandbox, ignore_errors=True)
    target_dir = os.path.join(sandbox, "target")
    backup_dir = os.path.join(sandbox, "backup")
    os.makedirs(target_dir, exist_ok=True)

    lib = os.path.realpath(args.lib)
    name = os.path.basename(lib)
    target = os.path.join(target_dir, name)
    shutil.copyfile(lib, target)
    os.chmod(target, 0o755)

    allow_root = os.path.realpath(sandbox)
    findings: List[Dict[str, Any]] = []
    notes: List[str] = []

    # ── 正常路径：备份 → 替换 → 还原 → 校验，应当全通过 ────────────────
    bk = argparse.Namespace(libdir=[], libfile=[target], out=backup_dir,
                             allow_root=allow_root, match=[])
    cmd_backup(bk)
    entries = load_manifest(backup_dir)
    ok, problems = verify_entries(entries)
    findings.append({"fault": "none (正常路径)", "detected": not ok, "problems": problems})
    if ok:
        notes.append("正常路径：备份 → 校验 通过（基线自检 OK）")

    # ── 注入故障 F1：还原「成功」但文件被静默篡改（sha256 不匹配）──────
    with open(target, "ab") as fh:
        fh.write(b"\x00" * 16)
    ok, problems = verify_entries(entries)
    findings.append({
        "fault": "F1 还原后文件被静默篡改（sha256 不匹配）",
        "detected": not ok,
        "problems": problems,
    })
    notes.append("F1 篡改：校验和比对 —— " + ("已检出 ✅" if not ok else "未检出 ❌"))

    # ── 注入故障 F2：文件丢失 ───────────────────────────────────────────
    shutil.copyfile(entries[0]["backup"], target)
    os.remove(target)
    ok, problems = verify_entries(entries)
    findings.append({
        "fault": "F2 还原后文件丢失",
        "detected": not ok,
        "problems": problems,
    })
    notes.append("F2 丢失：文件存在性检查 —— " + ("已检出 ✅" if not ok else "未检出 ❌"))

    # ── 注入故障 F3：sha256 对得上，但文件不是可加载的共享对象 ──────────
    #     用一个「可执行文件」当目标：sha256 与 manifest 一致，只有 dlopen 检查能抓到
    shutil.copyfile("/bin/true", target)
    entries_f3 = [dict(e) for e in entries]
    entries_f3[0]["sha256"] = sha256_file(target)
    ok, problems = verify_entries(entries_f3)
    findings.append({
        "fault": "F3 sha256 一致但不是共享对象（只有 dlopen 检查能抓到）",
        "detected": not ok,
        "problems": problems,
    })
    notes.append("F3 不可 dlopen：dlopen 检查 —— " + ("已检出 ✅" if not ok else "未检出 ❌"))

    # ── 收尾：把沙箱恢复干净，证明工具能正常还原 ───────────────────────
    cmd_restore(argparse.Namespace(backup=backup_dir))
    ok, problems = verify_entries(entries)
    findings.append({"fault": "none (收尾还原)", "detected": not ok, "problems": problems})
    notes.append("收尾还原：备份 → 还原 → 校验 —— " + ("通过 ✅" if ok else "未通过 ❌"))

    injected = [f for f in findings if f["fault"].startswith("F")]
    all_detected = all(f["detected"] for f in injected)
    final_clean = findings[-1]["detected"] is False

    verdict = {
        "schema": "opencuda/differential-drill/v1",
        "sandbox": sandbox,
        "injected_faults": len(injected),
        "detected": sum(1 for f in injected if f["detected"]),
        "all_detected": all_detected,
        "environment_clean_after_drill": final_clean,
        "notes": notes,
        "findings": findings,
    }
    with open(os.path.join(sandbox, "drill.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(verdict, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print("")
    print("=== 替换/还原工具 · 故意失败演练 ===")
    for n in notes:
        print(f"  · {n}")
    print("")
    if not all_detected:
        print("❌ 演练失败：注入的故障没有被检出 —— 工具本身不可信，必须先修工具")
        return EXIT_DRILL_MISSED
    if not final_clean:
        print("❌ 演练失败：收尾还原没有把环境恢复干净")
        return EXIT_DRILL_MISSED
    print(f"✅ 演练通过：{len(injected)} 个注入故障全部被检出，且环境已恢复干净")
    print("   （按设计，本演练以非 0 退出 —— 退出码 3 表示「检出成功」，不是「工具坏了」）")
    return EXIT_DRILL_DETECTED


# ── 入口 ─────────────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="OpenCuda 官方 CUDA 库替换/还原工具")
    ap.add_argument("--allow-root", default=DEFAULT_ALLOW_ROOT,
                    help="允许触碰的根目录（默认：差分专用 venv 的 site-packages）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("backup", help="备份官方库（目录清单 + sha256）")
    p.add_argument("--libdir", action="append", default=[])
    p.add_argument("--libfile", action="append", default=[],
                   help="要备份的具体文件（可重复）")
    p.add_argument("--match", action="append", default=[],
                   help="只备份文件名以这些前缀开头的库（可重复，仅对 --libdir 生效）")
    p.add_argument("--out", required=True, help="备份目录")
    p.set_defaults(func=cmd_backup)

    p = sub.add_parser("replace", help="用被测库替换官方库")
    p.add_argument("--backup", required=True)
    p.add_argument("--source-dir", required=True, help="被测库所在目录")
    p.set_defaults(func=cmd_replace)

    p = sub.add_parser("restore", help="从备份还原官方库")
    p.add_argument("--backup", required=True)
    p.set_defaults(func=cmd_restore)

    p = sub.add_parser("verify", help="校验还原（存在 + sha256 + dlopen）")
    p.add_argument("--backup", required=True)
    p.add_argument("--no-dlopen", action="store_true", help="跳过 dlopen 检查")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("drill", help="故意让还原失败，确认工具能检出并告警")
    p.add_argument("--sandbox", required=True, help="演练沙箱目录（会被清空重建）")
    p.add_argument("--lib", required=True, help="用来演练的官方库路径")
    p.set_defaults(func=cmd_drill)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except GuardError as exc:
        print(f"[replace] 红线拦截：{exc}", file=sys.stderr)
        return EXIT_FAIL
    except VerifyError as exc:
        print(f"[replace] 校验失败（P0）：{exc}", file=sys.stderr)
        return EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
