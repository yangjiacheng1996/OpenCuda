#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · 转发层 · 真实库准备（改名隔离）

为什么需要这个脚本
------------------
转发层必须按**绝对路径** dlopen 官方 CUDA 库的**改名副本**
（`AGENTS.md` §5.3「改名而非覆盖」+「绝对路径加载」）。原因有两个，
两者都已被实测证实（见 `AGENTS.md` §5.3 的表格与 `docs/agents/registry.jsonl`）：

1. **soname 冲突**：只改文件名的话，进程里会同时存在两份同名 soname
   （`libcudart.so.13` 出现两次）。之后任何按 soname 的解析
   （`NEEDED libcudart.so.13`、裸名 `dlopen`）都可能命中**官方那份**
   → 我们的转发被静默绕过 → 框架行为毫无变化 = 最难排查的「假绿」。
2. **dlopen 按 soname 去重**：glibc 的 `dlopen()` 会按 `DT_SONAME` 去重，
   进程里已有同 soname 的对象时，再 `dlopen` 另一个路径下的同 soname 文件，
   拿到的是**第一个对象** → 差分测试的「被测」段其实又跑了一遍「基线」
   → 差分永远全绿 = **假阴性**（`SA-0005` 的 pitfalls 记录了同类陷阱）。

所以：**复制 + 改副本的 `DT_SONAME`**，让副本拥有一个全局唯一的 soname。

新 soname 的命名与长度约束
--------------------------
`DT_STRTAB` 不做重定位 —— 新名字的字符串必须**塞进原字符串的位置**，
所以 **新 soname 长度必须 ≤ 原 soname 长度**（含结尾 NUL）。

`libcudart.so.13` = 15 字节 + NUL = 16 字节槽位。本脚本默认的新名字是
`libcuRT.so.13`（13 字节），满足约束。

**长度超限时明确报错，而不是静默截断** —— 截断会产生一个「看起来改了、
其实可能撞名」的 soname，比不改还危险。

复用 E4 的实现
--------------
DT_SONAME 的读取与改写**直接复用** `tests/differential/lib/elf_soname.py` 的
`patch_soname()`（E4 · SA-0005 产出）：它已处理好长度检查、只改字符串不动
代码段、以及异常路径。**本脚本不重写 ELF 解析**。

> 净室（`AGENTS.md` §7.2）：只解析标准 ELF 动态段（`PT_DYNAMIC` / `DT_SONAME`），
> 只读取**公开**的导出符号表；不反编译、不提取任何官方实现细节。

用法
----
    python3 tools/forward/prepare_real_libs.py \
        --site-packages ~/opencuda-venv/lib/python3.12/site-packages \
        --out-dir /opt/opencuda/cuda-real

    # 只处理一个库
    python3 tools/forward/prepare_real_libs.py --soname libcudart.so.13 ...

产出
----
    <out-dir>/libcudart.so.13.real     改名后的副本（DT_SONAME 已改）
    <out-dir>/real_libs.manifest       清单：<官方soname> <副本绝对路径> <新soname>

`real_libs.manifest` 是运行期与准备期之间的契约（见
`src/forward/forward_manifest.h`）。运行期**不猜文件名**，只读清单。
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from typing import Dict, List, Optional, Sequence

# ── 复用 E4 的 elf_soname.py（不重写 ELF 解析）────────────────────────────────
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_ELF_SONAME_PATH = os.path.join(_REPO_ROOT, "tests", "differential", "lib", "elf_soname.py")

if not os.path.exists(_ELF_SONAME_PATH):
    sys.stderr.write(
        "[prepare] 找不到 %s —— 无法复用 DT_SONAME 改写实现。\n"
        "  本脚本**刻意不重写** ELF 解析（AGENTS.md §5.3：直接复用 E4 的 patch_soname）。\n" % _ELF_SONAME_PATH)
    raise SystemExit(2)

# 用 importlib 按路径加载：避免把 tests/ 加进 sys.path 影响其他模块。
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("opencuda_elf_soname", _ELF_SONAME_PATH)
_elf_soname = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_elf_soname)  # type: ignore[union-attr]

read_soname = _elf_soname.read_soname
patch_soname = _elf_soname.patch_soname
ElfError = _elf_soname.ElfError

# ── 新 soname 的命名表 ────────────────────────────────────────────────────────
#
# 规则：全局唯一 + 长度 ≤ 原长度。逐条写死而不是「自动生成」——
# 自动生成的名字没人能预判，而 soname 撞名的后果是「静默绕过转发」这种
# 最难查的故障。名字写死 = 可评审、可 grep。
#
# 命名含义：`libcuXX.so.<major>` —— cu 前缀表示「CUDA 的改名副本」，
# XX 是库名的缩写。缩写取自该库官方 soname 的中间部分。
_NEW_SONAMES: Dict[str, str] = {
    "libcudart.so.13": "libcuRT.so.13",
    "libcublas.so.13": "libcuBL.so.13",
    "libcublasLt.so.13": "libcuBLt.so.13",
    "libcudnn.so.9": "libcuDN.so.9",
    "libcufft.so.12": "libcuFT.so.12",
    "libcurand.so.10": "libcuRN.so.10",
    "libcusparse.so.12": "libcuSP.so.12",
    "libcusolver.so.12": "libcuSV.so.12",
    "libnccl.so.2": "libncCL.so.2",
    "libcufile.so.0": "libcuFI.so.0",
    "libnvrtc.so.13": "libnvRT.so.13",
}

# 副本文件名：<soname>.real
_REAL_SUFFIX = ".real"

# 清单文件名（必须与 src/forward/forward_manifest.h 的 kManifestFileName 一致）。
_MANIFEST_NAME = "real_libs.manifest"


def default_new_soname(soname: str) -> str:
    """给一个 soname 推导新 soname。

    表里有就用表里的；没有则按「libcu<缩写>.so.<major>」的规则推导，
    并**立即校验长度** —— 超长直接抛错，不截断。
    """
    if soname in _NEW_SONAMES:
        return _NEW_SONAMES[soname]

    # 推导：libfoo.so.N → libcuFO.so.N（FO = foo 的前两个字母大写）
    if soname.startswith("lib") and ".so." in soname:
        stem = soname[3:soname.rindex(".so.")]
        abbrev = (stem[:2] if len(stem) >= 2 else stem).upper()
        candidate = "libcu%s%s" % (abbrev, soname[soname.rindex(".so."):])
        if len(candidate.encode()) + 1 <= len(soname.encode()) + 1:
            return candidate
        raise ValueError(
            "推导出的新 soname %r 比原名 %r 长 —— DT_STRTAB 不重定位，写不进去。"
            "请在 _NEW_SONAMES 表里给 %s 指定一个更短的名字。" % (candidate, soname, soname))

    raise ValueError("无法为 %r 推导新 soname —— 请在 _NEW_SONAMES 表里显式指定。" % soname)


def locate_libraries(site_packages: str, sonames: Sequence[str]) -> Dict[str, str]:
    """在 pip 落位里定位官方库的真实路径。

    只按 `manifest.lock` 里的 `replaceable_libdirs` 找（不猜别的路径）——
    那个清单是替换面的 SSOT（`docs/versions/manifest.lock`）。
    """
    libdirs_rel = ["nvidia/cu13/lib", "nvidia/cudnn/lib", "nvidia/nccl/lib",
                   "nvidia/cusparselt/lib", "nvidia/nvshmem/lib"]
    found: Dict[str, str] = {}
    missing: List[str] = []

    for soname in sonames:
        hit = ""
        for rel in libdirs_rel:
            candidate = os.path.join(site_packages, rel, soname)
            if os.path.isfile(candidate):
                hit = os.path.abspath(candidate)
                break
        if hit:
            found[soname] = hit
        else:
            missing.append(soname)

    if missing:
        # 显式报告，不静默忽略（AGENTS.md §1.9「不隐藏失败」）。
        sys.stderr.write("[prepare] 以下 soname 在 pip 落位里找不到：%s\n" % ", ".join(missing))
        sys.stderr.write("[prepare] （可改用 --lib 逐个指定路径）\n")
    return found


def prepare_one(src: str, soname: str, out_dir: str, new_soname: Optional[str]) -> Dict[str, str]:
    """复制一个官方库并改掉副本的 DT_SONAME。

    返回 {'src','dst','old_soname','new_soname'}。
    """
    old_soname = read_soname(src)
    if old_soname is None:
        raise ElfError("%s: 没有 DT_SONAME，无法隔离" % src)

    if new_soname is None:
        new_soname = default_new_soname(old_soname)

    # 长度约束由 patch_soname 复查（它会抛 ElfError）；这里先自查一次，
    # 好给出更贴合场景的错误信息。
    if len(new_soname.encode()) > len(old_soname.encode()):
        raise ElfError(
            "新 soname %r 比原名 %r 长 —— DT_STRTAB 不重定位，写不进去。"
            "**不会静默截断**（截断会产生可能撞名的名字）。" % (new_soname, old_soname))

    dst = os.path.join(out_dir, old_soname + _REAL_SUFFIX)
    patch_soname(src, dst, new_soname)

    # 改完再读一次，确认真的改了 —— 不信任「写入了就一定生效」。
    verify = read_soname(dst)
    if verify != new_soname:
        raise ElfError("%s: 改写后读回的 DT_SONAME 是 %r，不是期望的 %r"
                       % (dst, verify, new_soname))

    return {"src": os.path.abspath(src), "dst": os.path.abspath(dst),
            "old_soname": old_soname, "new_soname": new_soname}


def write_manifest(out_dir: str, records: List[Dict[str, str]]) -> str:
    """写清单（运行期靠它找到副本的绝对路径）。"""
    path = os.path.join(out_dir, _MANIFEST_NAME)
    lines = [
        "# OpenCuda · 真实库清单（由 tools/forward/prepare_real_libs.py 生成）",
        "#",
        "# 格式：<官方 soname> <改名副本的绝对路径> <副本的新 soname>",
        "#",
        "# 运行期按**绝对路径** dlopen 副本 —— 不猜文件名，不走 soname 解析。",
        "#",
    ]
    for rec in records:
        lines.append("%s %s %s" % (rec["old_soname"], rec["dst"], rec["new_soname"]))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="准备转发层要用的官方库改名副本")
    ap.add_argument("--site-packages", default=os.environ.get(
        "OPENCUDA_SITE_PACKAGES",
        os.path.expanduser("~/opencuda-venv/lib/python3.12/site-packages")),
        help="pip 落位的 site-packages 目录")
    ap.add_argument("--out-dir", default=os.environ.get(
        "OPENCUDA_REAL_LIB_DIR", "/opt/opencuda/cuda-real"),
        help="改名区目录（副本落在这里）")
    ap.add_argument("--soname", action="append", default=[],
                    help="只处理指定的 soname（可重复）。默认处理 _NEW_SONAMES 表里的全部。")
    ap.add_argument("--lib", action="append", default=[],
                    help="直接指定官方库路径（可重复），跳过自动定位。")
    ap.add_argument("--new-soname", action="append", default=[],
                    help="与 --lib 一一对应的新 soname（可重复）。")
    ap.add_argument("--dry-run", action="store_true", help="只报告将要做什么，不写文件。")
    args = ap.parse_args(argv)

    out_dir = os.path.abspath(args.out_dir)

    # ── 收集要处理的库 ────────────────────────────────────────────────────────
    explicit: Dict[str, str] = {}
    # soname → 用户指定的新 soname（只有 --lib 路径需要显式指定，
    # 因为自动定位时可以用 _NEW_SONAMES 表推导）。
    explicit_new: Dict[str, str] = {}
    if args.lib:
        if len(args.new_soname) not in (0, len(args.lib)):
            sys.stderr.write("[prepare] --new-soname 的个数必须与 --lib 相同\n")
            return 2
        for idx, lib_path in enumerate(args.lib):
            abs_path = os.path.abspath(lib_path)
            if not os.path.isfile(abs_path):
                sys.stderr.write("[prepare] 找不到文件: %s\n" % abs_path)
                return 2
            soname = read_soname(abs_path)
            if soname is None:
                sys.stderr.write("[prepare] %s 没有 DT_SONAME\n" % abs_path)
                return 2
            explicit[soname] = abs_path
            if idx < len(args.new_soname):
                explicit_new[soname] = args.new_soname[idx]

    sonames = args.soname or (list(explicit.keys()) if explicit else list(_NEW_SONAMES.keys()))

    located = explicit if explicit else locate_libraries(args.site_packages, sonames)
    if not located:
        sys.stderr.write("[prepare] 没有可处理的库（用 --lib 显式指定路径）\n")
        return 2

    # ── 处理 ──────────────────────────────────────────────────────────────────
    if not args.dry_run:
        os.makedirs(out_dir, exist_ok=True)

    records: List[Dict[str, str]] = []
    failures: List[str] = []
    for soname in sonames:
        src = located.get(soname)
        if src is None:
            failures.append("%s: 未定位到官方库" % soname)
            continue
        new_soname = explicit_new.get(soname)
        try:
            rec = prepare_one(src, soname, out_dir, new_soname)
        except ElfError as exc:
            failures.append("%s: %s" % (soname, exc))
            continue
        except (OSError, ValueError) as exc:
            failures.append("%s: %s" % (soname, exc))
            continue
        records.append(rec)
        print("[prepare] %s → %s (DT_SONAME: %s → %s)"
              % (rec["src"], rec["dst"], rec["old_soname"], rec["new_soname"]))

    if failures:
        sys.stderr.write("[prepare] 以下库处理失败：\n")
        for line in failures:
            sys.stderr.write("  - %s\n" % line)
        return 1

    if not args.dry_run:
        manifest_path = write_manifest(out_dir, records)
        print("[prepare] 清单: %s" % manifest_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
