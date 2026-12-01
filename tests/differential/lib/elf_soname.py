#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DT_SONAME / DT_NEEDED 读取与就地改写（纯 Python，无外部依赖）。

为什么需要它
------------
`AGENTS.md` §9.2 要求差分测试「基线与被测跑在**同一个进程生命周期内的两段**」。

但 glibc 的 ``dlopen()`` 会**按 DT_SONAME 去重**：如果进程里已经加载了一个
``DT_SONAME=libcudart.so.13`` 的对象，再 ``dlopen()`` 另一个路径下、soname
同样是 ``libcudart.so.13`` 的文件，glibc 会**直接返回第一个对象**。

后果是致命的：**「被测」那一段其实又跑了一遍「基线」** —— 差分测试会永远
「通过」，即假阴性（false negative）。这是差分框架最危险的失效模式。

解决办法：把两份库各复制一份到临时目录，把**副本**的 DT_SONAME 改成各自
唯一的名字（``oc_cudart_base`` / ``oc_cudart_subj``），于是 glibc 会把它们
当成两个不同的对象同时加载。

为什么还需要改 DT_NEEDED
------------------------
只改 DT_SONAME **不够**。官方库之间存在依赖：

    libcublas.so.13   NEEDED → libcublasLt.so.13
    libcusolver.so.12 NEEDED → {libcusparse.so.12, libcublas.so.13, libcublasLt.so.13}

改名副本的 ``DT_NEEDED`` 若仍写着**原名**，动态链接器就会在搜索路径里
找到**原版**并把它拉进进程 —— 于是进程里同时存在「原版 cuBLASLt」与
「我们的改名副本 cuBLASLt」：两者**导出符号名完全相同、代码不同**。
框架一旦解析到原版那份，差分测试就变成「官方 vs 官方」→ **永远全绿**
（假绿，正是 `AGENTS.md` §5.3 / ADR-001 §3.1 警告的场景），而且 cuBLASLt
是 541 MB，内存直接翻倍。

所以改名副本必须是一个**自洽集合**：每个副本的 ``DT_NEEDED`` 里指向
**其他可替换库**的条目，都要改成**对应副本的新 soname**。

约束与边界
----------
* 只改 ``DT_STRTAB`` 里的**字符串内容**，不动任何代码段 / 其他 section；
* 新名字必须**不比原名长** —— DT_STRTAB 不重定位就写不进更长的字符串；
* **缩短字符串必须用 NUL 补齐到原槽位长度** —— 直接缩短会让 strtab 里
  后面的字节整体前移 → 文件结构损坏 → ``readelf`` 报
  ``Reading N bytes extends past end of file`` → ``dlopen`` 时**段错误**；
* 超长时**明确报错**，绝不静默截断（截断会产生「看起来改了、其实可能撞名」
  的名字，比不改还危险）；
* 改写只发生在**临时目录里的副本**上：不回写 venv、不入库
  （`AGENTS.md` §7.2「官方 .so 只能作为测试基线在运行时使用，不入库」）；
* 本模块**不读取、不解释**任何 NVIDIA 私有实现细节，只解析标准 ELF 动态段
  —— 符合净室（clean-room）要求。

公开依据：ELF64 / ELF32 的 ``PT_DYNAMIC`` 与 ``DT_SONAME`` / ``DT_NEEDED``
定义（见 ``/usr/include/elf.h``），以及 glibc 的 ``dlopen`` 去重语义
（见 ``/usr/include/dlfcn.h`` 与 glibc 手册 ``dlopen(3)``）。
"""

from __future__ import annotations

import os
import shutil
import struct
from typing import Dict, List, Optional, Tuple

__all__ = [
    "read_soname",
    "read_needed",
    "read_runpath",
    "patch_soname",
    "patch_needed",
    "patch_copy",
    "ElfError",
]

# ELF 常量
_ELF_MAGIC = b"\x7fELF"
_PT_LOAD = 1
_PT_DYNAMIC = 2
_DT_NULL = 0
_DT_NEEDED = 1
_DT_STRTAB = 5
_DT_STRSZ = 10
_DT_SONAME = 14
_DT_RPATH = 15
_DT_RUNPATH = 29

_ELFCLASS32, _ELFCLASS64 = 1, 2
_ELFDATA2LSB, _ELFDATA2MSB = 1, 2


class ElfError(RuntimeError):
    """ELF 解析 / 改写失败。"""


class _Elf:
    """最小 ELF 解析器：只取 program header 与 dynamic section。"""

    def __init__(self, path: str) -> None:
        self.path = path
        with open(path, "rb") as fh:
            self.data = bytearray(fh.read())
        if len(self.data) < 64 or bytes(self.data[:4]) != _ELF_MAGIC:
            raise ElfError(f"{path}: 不是 ELF 文件")
        self.eclass = self.data[4]
        self.edata = self.data[5]
        if self.eclass not in (_ELFCLASS32, _ELFCLASS64):
            raise ElfError(f"{path}: 不支持的 ELF class {self.eclass}")
        if self.edata not in (_ELFDATA2LSB, _ELFDATA2MSB):
            raise ElfError(f"{path}: 不支持的 ELF data encoding {self.edata}")
        self.is64 = self.eclass == _ELFCLASS64
        self.endian = "<" if self.edata == _ELFDATA2LSB else ">"

        if self.is64:
            (self.e_phoff,) = struct.unpack_from(self.endian + "Q", self.data, 32)
            (self.e_phentsize, self.e_phnum) = struct.unpack_from(self.endian + "HH", self.data, 54)
        else:
            (self.e_phoff,) = struct.unpack_from(self.endian + "I", self.data, 28)
            (self.e_phentsize, self.e_phnum) = struct.unpack_from(self.endian + "HH", self.data, 42)

        self.loads: List[Tuple[int, int, int, int]] = []  # (vaddr, filesz, memsz, offset)
        self.dynamic: Optional[Tuple[int, int]] = None  # (offset, size)
        self._parse_phdrs()

    def _parse_phdrs(self) -> None:
        for i in range(self.e_phnum):
            off = self.e_phoff + i * self.e_phentsize
            if off + self.e_phentsize > len(self.data):
                raise ElfError(f"{self.path}: program header 表越界")
            if self.is64:
                p_type, _p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, _align = \
                    struct.unpack_from(self.endian + "IIQQQQQQ", self.data, off)
            else:
                p_type, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, p_flags, _align = \
                    struct.unpack_from(self.endian + "IIIIIIII", self.data, off)
            if p_type == _PT_LOAD:
                self.loads.append((p_vaddr, p_filesz, p_memsz, p_offset))
            elif p_type == _PT_DYNAMIC:
                self.dynamic = (p_offset, p_filesz)

    def vaddr_to_offset(self, vaddr: int) -> int:
        for base, filesz, memsz, offset in self.loads:
            if base <= vaddr < base + memsz:
                delta = vaddr - base
                if delta >= filesz:
                    raise ElfError(f"{self.path}: vaddr {vaddr:#x} 落在 PT_LOAD 的 .bss 段")
                return offset + delta
        raise ElfError(f"{self.path}: vaddr {vaddr:#x} 不在任何 PT_LOAD 段内")

    def dynamic_entries(self) -> List[Tuple[int, int]]:
        if self.dynamic is None:
            raise ElfError(f"{self.path}: 没有 PT_DYNAMIC 段")
        dyn_off, dyn_size = self.dynamic
        step = 16 if self.is64 else 8
        fmt = self.endian + ("qQ" if self.is64 else "iI")
        out: List[Tuple[int, int]] = []
        pos = dyn_off
        while pos + step <= dyn_off + dyn_size and pos + step <= len(self.data):
            tag, val = struct.unpack_from(fmt, self.data, pos)
            if tag == _DT_NULL:
                break
            out.append((tag, val))
            pos += step
        return out

    def strtab(self) -> bytes:
        """返回动态字符串表（DT_STRTAB）的原始字节。

        没有 DT_STRSZ 时（少见），退化为「到所在 PT_LOAD 段末尾」——
        比只取到第一个 NUL 正确：否则 strtab 里第二个及以后的字符串读不到。
        """
        entries = self.dynamic_entries()
        strtab_addr = None
        strsz = None
        for tag, val in entries:
            if tag == _DT_STRTAB:
                strtab_addr = val
            elif tag == _DT_STRSZ:
                strsz = val
        if strtab_addr is None:
            raise ElfError(f"{self.path}: dynamic 段里没有 DT_STRTAB")
        off = self.vaddr_to_offset(strtab_addr)
        if strsz:
            return bytes(self.data[off:off + strsz])
        # 无 DT_STRSZ：取到所在 PT_LOAD 段的末尾（安全的上界）
        end = len(self.data)
        for base, filesz, memsz, offset in self.loads:
            if base <= strtab_addr < base + memsz:
                end = offset + filesz
                break
        return bytes(self.data[off:end])

    def strtab_base(self) -> int:
        """DT_STRTAB 在文件里的偏移。"""
        for tag, val in self.dynamic_entries():
            if tag == _DT_STRTAB:
                return self.vaddr_to_offset(val)
        raise ElfError(f"{self.path}: dynamic 段里没有 DT_STRTAB")

    def needed_offsets(self) -> List[int]:
        """按 DT_NEEDED 出现顺序返回它们在 strtab 里的偏移（可能重复）。"""
        return [val for tag, val in self.dynamic_entries() if tag == _DT_NEEDED]

    def soname_offset(self) -> Optional[int]:
        for tag, val in self.dynamic_entries():
            if tag == _DT_SONAME:
                return val
        return None

    def runpath_offset(self) -> Optional[int]:
        for tag, val in self.dynamic_entries():
            if tag in (_DT_RUNPATH, _DT_RPATH):
                return val
        return None


def _decode_strtab(strtab: bytes, offset: int, path: str) -> str:
    if offset < 0 or offset >= len(strtab):
        raise ElfError(f"{path}: DT_STRTAB 偏移 {offset} 越界")
    end = strtab.find(b"\x00", offset)
    if end == -1:
        raise ElfError(f"{path}: DT_STRTAB 偏移 {offset} 处的字符串没有 NUL 结尾")
    return strtab[offset:end].decode("utf-8", "replace")


def read_soname(path: str) -> Optional[str]:
    """返回该 ELF 的 DT_SONAME；没有则返回 ``None``。"""
    elf = _Elf(path)
    soname_off = elf.soname_offset()
    if soname_off is None:
        return None
    return _decode_strtab(elf.strtab(), soname_off, path)


def read_needed(path: str) -> List[str]:
    """返回该 ELF 的 DT_NEEDED 列表（按动态段里的出现顺序，可有重复）。"""
    elf = _Elf(path)
    strtab = elf.strtab()
    return [_decode_strtab(strtab, off, path) for off in elf.needed_offsets()]


def read_runpath(path: str) -> Optional[str]:
    """返回 DT_RUNPATH（没有则退回 DT_RPATH）；都没有返回 ``None``。"""
    elf = _Elf(path)
    off = elf.runpath_offset()
    if off is None:
        return None
    return _decode_strtab(elf.strtab(), off, path)


def _write_strtab_string(elf: _Elf, base: int, offset: int,
                          old_name: str, new_name: str, what: str) -> None:
    """在 DT_STRTAB 的 ``offset`` 处把字符串 ``old_name`` 换成 ``new_name``。

    * **等长写入**：新串 + NUL 补齐到原槽位（``len(old)+1``）字节 ——
      绝不让 strtab 里的后续字节前移（那会损坏文件结构，导致 dlopen 段错误）。
    * 新串（含结尾 NUL）必须塞得进原槽位，否则**明确报错**（不静默截断）。
    """
    old_bytes = old_name.encode("utf-8") + b"\x00"
    new_bytes = new_name.encode("utf-8")

    if len(new_bytes) + 1 > len(old_bytes):
        raise ElfError(
            f"{elf.path}: {what} 新名字 {new_name!r} 比原名 {old_name!r} 长 —— "
            "DT_STRTAB 不重定位，写不进更长的名字（**不会静默截断**）"
        )

    slot = base + offset
    # 防御：字符串必须是 strtab 里独立条目的起点，否则改它会破坏相邻字符串。
    if offset > 0 and elf.data[slot - 1] != 0:
        raise ElfError(
            f"{elf.path}: {what} 的 strtab 偏移 {offset} 不是独立字符串的起点"
            "（前一个字节不是 NUL）—— 拒绝改写，避免破坏相邻字符串"
        )

    payload = new_bytes + b"\x00" * (len(old_bytes) - len(new_bytes))
    # payload 长度恒等于 len(old_bytes) → bytearray 长度不变，后续字节不位移。
    elf.data[slot:slot + len(payload)] = payload


def patch_copy(src: str, dst: str, new_soname: Optional[str] = None,
               needed_map: Optional[Dict[str, str]] = None) -> Dict[str, object]:
    """复制 ``src`` 到 ``dst``，并按需改写副本的 DT_SONAME 与 DT_NEEDED。

    * ``new_soname``：给了就改 DT_SONAME（长度必须 ≤ 原名）。
    * ``needed_map``：``{原 NEEDED 名字: 新名字}``；只改**确实存在**的条目。
    * 只复制**一次**（cuBLASLt 有 541 MB，复制两次的代价不可接受）。
    * 返回 dict，含 ``src`` / ``dst`` / ``old_soname`` / ``new_soname`` /
      ``patched_needed``（实际改掉的 NEEDED）/ ``needed_before`` / ``needed_after``。
    """
    old_soname = read_soname(src)

    if new_soname is not None:
        if old_soname is None:
            raise ElfError(
                f"{src}: 没有 DT_SONAME，无法隔离"
                "（glibc 会按 soname 去重 → 差分测试可能假阴性）")
        if len(new_soname.encode("utf-8")) > len(old_soname.encode("utf-8")):
            raise ElfError(
                f"{src}: 新 soname {new_soname!r} 比原名 {old_soname!r} 长 —— "
                "DT_STRTAB 不重定位，写不进更长的名字（**不会静默截断**）"
            )

    needed_before = read_needed(src)

    shutil.copyfile(src, dst)
    elf = _Elf(dst)
    base = elf.strtab_base()
    strtab = elf.strtab()

    # ── 1) DT_NEEDED ──────────────────────────────────────────────────────────
    patched_needed: Dict[str, str] = {}
    if needed_map:
        # 按 strtab 偏移逐个改；同名的多个条目共享同一偏移，改一次即可。
        done_offsets = set()
        for off in elf.needed_offsets():
            if off in done_offsets:
                continue
            done_offsets.add(off)
            cur = _decode_strtab(strtab, off, dst)
            new = needed_map.get(cur)
            if new is None or new == cur:
                continue
            _write_strtab_string(elf, base, off, cur, new,
                                 f"DT_NEEDED 条目 {cur!r}")
            patched_needed[cur] = new

    # ── 2) DT_SONAME ─────────────────────────────────────────────────────────
    if new_soname is not None:
        soname_off = elf.soname_offset()
        if soname_off is None:
            raise ElfError(f"{dst}: dynamic 段缺少 DT_SONAME")
        _write_strtab_string(elf, base, soname_off, old_soname or "", new_soname,
                             "DT_SONAME")

    with open(dst, "wb") as fh:
        fh.write(elf.data)
    os.chmod(dst, 0o755)

    needed_after = read_needed(dst)
    return {
        "src": os.path.abspath(src),
        "dst": os.path.abspath(dst),
        "old_soname": old_soname,
        "new_soname": new_soname,
        "patched_needed": patched_needed,
        "needed_before": needed_before,
        "needed_after": needed_after,
    }


def patch_soname(src: str, dst: str, new_soname: str) -> str:
    """把 ``src`` 复制到 ``dst``，并把副本的 DT_SONAME 改成 ``new_soname``。

    * 只改字符串内容，长度必须 ``<=`` 原名；
    * 返回新 soname；
    * 失败抛 :class:`ElfError`。
    """
    return str(patch_copy(src, dst, new_soname, None)["new_soname"])


def patch_needed(src: str, dst: str, needed_map: Dict[str, str]) -> Dict[str, str]:
    """把 ``src`` 复制到 ``dst``，并把 ``DT_NEEDED`` 里命中 ``needed_map`` 的条目改名。

    返回**实际改掉**的 ``{原名: 新名}``。
    """
    return dict(patch_copy(src, dst, None, needed_map)["patched_needed"])  # type: ignore[arg-type]


if __name__ == "__main__":  # pragma: no cover - 手工排查用
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="读取 / 改写 DT_SONAME 与 DT_NEEDED")
    ap.add_argument("src")
    ap.add_argument("--new-soname", default=None, help="给定则把副本写到 --out")
    ap.add_argument("--out", default=None)
    ap.add_argument("--needed", action="append", default=[],
                    help="改写 DT_NEEDED：<原名>=<新名>（可重复）")
    args = ap.parse_args()

    needed_map: Dict[str, str] = {}
    for item in args.needed:
        if "=" not in item:
            sys.exit("--needed 需要 <原名>=<新名> 形式")
        old, new = item.split("=", 1)
        needed_map[old] = new

    if args.new_soname or needed_map:
        if not args.out:
            sys.exit("--new-soname / --needed 需要 --out")
        rec = patch_copy(args.src, args.out, args.new_soname, needed_map or None)
        print("dst           : %s" % rec["dst"])
        print("old soname    : %s" % rec["old_soname"])
        print("new soname    : %s" % rec["new_soname"])
        print("patched needed: %s" % rec["patched_needed"])
        print("needed after  : %s" % rec["needed_after"])
    else:
        print("soname : %s" % read_soname(args.src))
        print("needed : %s" % read_needed(args.src))
        print("runpath: %s" % read_runpath(args.src))
