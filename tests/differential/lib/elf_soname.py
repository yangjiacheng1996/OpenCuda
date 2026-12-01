#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DT_SONAME 读取 / 就地改写（纯 Python，无外部依赖）。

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

约束与边界
----------
* 只改 DT_SONAME 指向的那个**字符串**，不动任何代码段 / 其他 section；
* 新名字必须**不比原名长** —— DT_STRTAB 不重定位就写不进更长的字符串；
* 改写只发生在**临时目录里的副本**上：不回写 venv、不入库
  （`AGENTS.md` §7.2「官方 .so 只能作为测试基线在运行时使用，不入库」）；
* 本模块**不读取、不解释**任何 NVIDIA 私有实现细节，只解析标准 ELF 动态段
  —— 符合净室（clean-room）要求。

公开依据：ELF64 / ELF32 的 ``PT_DYNAMIC`` 与 ``DT_SONAME`` 定义（见
``/usr/include/elf.h``），以及 glibc 的 ``dlopen`` 去重语义（见
``/usr/include/dlfcn.h`` 与 glibc 手册 ``dlopen(3)``）。
"""

from __future__ import annotations

import os
import shutil
import struct
from typing import List, Optional, Tuple

__all__ = ["read_soname", "patch_soname", "ElfError"]

# ELF 常量
_ELF_MAGIC = b"\x7fELF"
_PT_LOAD = 1
_PT_DYNAMIC = 2
_DT_NULL = 0
_DT_STRTAB = 5
_DT_STRSZ = 10
_DT_SONAME = 14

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
                p_type, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, _p_flags, _align = \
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
        end = self.data.find(b"\x00", off)
        return bytes(self.data[off:end if end != -1 else len(self.data)])


def read_soname(path: str) -> Optional[str]:
    """返回该 ELF 的 DT_SONAME；没有则返回 ``None``。"""
    elf = _Elf(path)
    entries = elf.dynamic_entries()
    soname_off = None
    for tag, val in entries:
        if tag == _DT_SONAME:
            soname_off = val
            break
    if soname_off is None:
        return None
    strtab = elf.strtab()
    end = strtab.find(b"\x00", soname_off)
    return strtab[soname_off:end if end != -1 else len(strtab)].decode("utf-8", "replace")


def patch_soname(src: str, dst: str, new_soname: str) -> str:
    """把 ``src`` 复制到 ``dst``，并把副本的 DT_SONAME 改成 ``new_soname``。

    * 只改字符串内容，长度必须 ``<=`` 原名；
    * 返回新 soname；
    * 失败抛 :class:`ElfError`。
    """
    old = read_soname(src)
    if old is None:
        raise ElfError(f"{src}: 没有 DT_SONAME，无法隔离（glibc 会按路径去重 → 可能假阴性）")
    if len(new_soname.encode()) > len(old.encode()):
        raise ElfError(
            f"{src}: 新 soname {new_soname!r} 比原名 {old!r} 长 —— "
            "DT_STRTAB 不重定位写不进更长的名字"
        )

    shutil.copyfile(src, dst)
    elf = _Elf(dst)
    strtab_addr = None
    soname_off = None
    for tag, val in elf.dynamic_entries():
        if tag == _DT_STRTAB:
            strtab_addr = val
        elif tag == _DT_SONAME:
            soname_off = val
    if strtab_addr is None or soname_off is None:
        raise ElfError(f"{dst}: dynamic 段缺少 DT_STRTAB / DT_SONAME")

    base = elf.vaddr_to_offset(strtab_addr)
    slot = base + soname_off
    raw = bytes(elf.data[slot:slot + len(old.encode()) + 1])
    if not raw.endswith(b"\x00"):
        raise ElfError(f"{dst}: DT_STRTAB 中 soname 未以 NUL 结尾，布局异常")

    payload = new_soname.encode() + b"\x00"
    elf.data[slot:slot + len(payload)] = payload
    # 余下的旧名字字节保持原样（NUL 之后的内容不影响解析）
    with open(dst, "wb") as fh:
        fh.write(elf.data)
    os.chmod(dst, 0o755)
    return new_soname


if __name__ == "__main__":  # pragma: no cover - 手工排查用
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="读取 / 改写 DT_SONAME")
    ap.add_argument("src")
    ap.add_argument("--new-soname", default=None, help="给定则把副本写到 --out")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.new_soname:
        if not args.out:
            sys.exit("--new-soname 需要 --out")
        print(patch_soname(args.src, args.out, args.new_soname))
    else:
        print(read_soname(args.src))
