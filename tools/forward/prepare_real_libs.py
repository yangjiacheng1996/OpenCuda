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

第三重约束：改名副本必须是一个**自洽集合**
------------------------------------------------
只改 `DT_SONAME` **不够**。官方库之间存在依赖（实测，CUDA 13.0）：

    libcublas.so.13    NEEDED → libcublasLt.so.13
    libcusolver.so.12  NEEDED → {libcusparse.so.12, libcublas.so.13,
                                 libcublasLt.so.13}

改名副本的 `DT_NEEDED` 若仍写着**原名**，动态链接器就会在搜索路径里找到
**原版**并把它拉进进程 —— 于是进程里同时存在「原版 cuBLASLt」与「我们的
改名副本 cuBLASLt」：两者**导出符号名完全相同、代码不同**。框架一旦解析到
原版那份，差分测试就变成「官方 vs 官方」→ **永远全绿**（假绿，正是
`AGENTS.md` §5.3 / ADR-001 §3.1 警告的场景）；而且 cuBLASLt 有 541 MB，
内存直接翻倍。

所以本脚本对每个副本做**两件事**：

1. 改 `DT_SONAME` → 唯一的新名字（`libcublas.so.13` → `libcuBL.so.13`）；
2. 把 `DT_NEEDED` 里指向**同一批可替换库**的条目改成**对应副本的新 soname**
   （`libcublasLt.so.13` → `libcuBLt.so.13`）。

映射**不是硬编码的一张 cuBLAS 表** —— 它由「本轮实际处理的库」自动推导
（见 `plan_library_set()`），所以加一个库、改一个库都不需要改这里。

为了让链接器找得到改名后的依赖，每个副本旁边还会放一个**符号链接**：

    <out-dir>/libcuBLt.so.13  ->  libcublasLt.so.13.real

链接器按**文件名**在搜索路径里找依赖（`DT_RUNPATH=$ORIGIN` → 副本所在目录），
所以这个链接是「依赖能落到我们副本上」的保证。新 soname 是**全局唯一**的
（系统上不存在同名文件），因此**不可能**误命中原版。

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
DT_SONAME / DT_NEEDED 的读取与改写**直接复用**
`tests/differential/lib/elf_soname.py`（E4 · SA-0005 产出）：它已处理好长度
检查、**等长写入（缩短时用 NUL 补齐，绝不让后续字节前移）**、只改字符串不动
代码段、以及异常路径。**本脚本不重写 ELF 解析**。

> 净室（`AGENTS.md` §7.2）：只解析标准 ELF 动态段（`PT_DYNAMIC` /
> `DT_SONAME` / `DT_NEEDED`），只读取**公开**的导出符号表；不反编译、
> 不提取任何官方实现细节。

用法
----
    python3 tools/forward/prepare_real_libs.py \
        --site-packages ~/opencuda-venv/lib/python3.12/site-packages \
        --out-dir /opt/opencuda/cuda-real

    # 只处理一个库
    python3 tools/forward/prepare_real_libs.py --soname libcudart.so.13 ...

    # 只验证已有的改名区（不重新生成）
    python3 tools/forward/prepare_real_libs.py --verify-only --out-dir <dir>

产出
----
    <out-dir>/<官方 soname>.real    改名后的副本（DT_SONAME + DT_NEEDED 已改）
    <out-dir>/<副本新 soname>       指向副本的符号链接（链接器按文件名找依赖）
    <out-dir>/real_libs.manifest    清单：<官方soname> <副本绝对路径> <新soname>

`real_libs.manifest` 是运行期与准备期之间的契约（见
`src/forward/forward_manifest.h`）。运行期**不猜文件名**，只读清单。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# ── 复用 E4 的 elf_soname.py（不重写 ELF 解析）────────────────────────────────
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_ELF_SONAME_PATH = os.path.join(_REPO_ROOT, "tests", "differential", "lib", "elf_soname.py")

if not os.path.exists(_ELF_SONAME_PATH):
    sys.stderr.write(
        "[prepare] 找不到 %s —— 无法复用 DT_SONAME/DT_NEEDED 改写实现。\n"
        "  本脚本**刻意不重写** ELF 解析（AGENTS.md §5.3：直接复用 E4 的实现）。\n" % _ELF_SONAME_PATH)
    raise SystemExit(2)

# 用 importlib 按路径加载：避免把 tests/ 加进 sys.path 影响其他模块。
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("opencuda_elf_soname", _ELF_SONAME_PATH)
_elf_soname = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_elf_soname)  # type: ignore[union-attr]

read_soname = _elf_soname.read_soname
read_needed = _elf_soname.read_needed
read_runpath = _elf_soname.read_runpath
patch_copy = _elf_soname.patch_copy
ElfError = _elf_soname.ElfError

# ── 新 soname 的命名表 ────────────────────────────────────────────────────────
#
# 规则：全局唯一 + 长度 ≤ 原长度。逐条写死而不是「自动生成」——
# 自动生成的名字没人能预判，而 soname 撞名的后果是「静默绕过转发」这种
# 最难查的故障。名字写死 = 可评审、可 grep。
#
# 命名含义：`libcuXX.so.<major>` —— cu 前缀表示「CUDA 的改名副本」，
# XX 是库名的缩写。缩写取自该库官方 soname 的中间部分。
#
# ⚠️ **表在承载清单里**（docs/versions/carriers.toml 的 `[rename_sonames]`，
#    共享规范，ADR-007）—— 单一来源；本文件只读它。
#    它覆盖**所有可被替换**的库（含我们还没做成承载的 cuFFT / cuSPARSE /
#    cuSOLVER / cuRAND / NCCL …）→ 将来做承载时改名副本已经备好。
def _load_new_sonames() -> Dict[str, str]:
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import carriers  # tools/forward/carriers.py（共享规范）
    except ImportError as exc:  # pragma: no cover - 缺生成器是环境问题
        raise SystemExit(
            "[prepare_real_libs] 找不到 tools/forward/carriers.py —— 改名表必须从承载清单读"
        ) from exc
    return carriers.load_rename_sonames()


_NEW_SONAMES: Dict[str, str] = _load_new_sonames()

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


# ── 计划：先决定「本轮处理哪些库、各自的新 soname 是什么」────────────────────
class _PlanEntry:
    """一个待处理库的完整计划。"""

    __slots__ = ("old_soname", "src", "new_soname", "needed_map")

    def __init__(self, old_soname: str, src: str, new_soname: str) -> None:
        self.old_soname = old_soname
        self.src = src
        self.new_soname = new_soname
        # DT_NEEDED 的改写表：{原 NEEDED 名字: 新名字}
        self.needed_map: Dict[str, str] = {}


def plan_library_set(entries: Sequence[Tuple[str, str, str]]) -> List[_PlanEntry]:
    """把 (old_soname, src, new_soname) 三元组变成带 NEEDED 改写表的计划。

    **NEEDED 改写表是自动推导的**：某个副本的 ``DT_NEEDED`` 里凡是指向
    **本轮同一批可替换库**的条目，一律改成对应副本的新 soname。
    不硬编码任何一对一的映射表 —— 加库 / 改库都不需要动这里。
    """
    soname_map = {old: new for old, _src, new in entries}
    # 新 soname 必须全局唯一：撞名 = 静默绕过转发（最危险的故障）。
    seen: Dict[str, str] = {}
    for old, _src, new in entries:
        if new in seen and seen[new] != old:
            raise ElfError(
                "新 soname %r 同时被 %r 与 %r 使用 —— 必须全局唯一，"
                "否则会出现「静默绕过转发」（AGENTS.md §5.3）" % (new, seen[new], old))
        seen[new] = old

    plan: List[_PlanEntry] = []
    for old, src, new in entries:
        entry = _PlanEntry(old, src, new)
        for needed in read_needed(src):
            target = soname_map.get(needed)
            if target is not None and target != needed:
                entry.needed_map[needed] = target
        plan.append(entry)
    return plan


def _link_for(out_dir: str, new_soname: str, dst: str) -> str:
    """在副本旁边建一个指向副本的符号链接（链接器按**文件名**找依赖）。

    返回链接路径。链接目标用**相对名**，目录可整体搬移。
    """
    link_path = os.path.join(out_dir, new_soname)
    if os.path.lexists(link_path):
        os.remove(link_path)
    os.symlink(os.path.basename(dst), link_path)
    return link_path


def sibling_link_targets(src: str, replaced: Iterable[str]) -> List[str]:
    """原件同目录里存在、且**不在**替换集里的依赖名。

    为什么需要它们：原件的 ``DT_RUNPATH`` 是 ``$ORIGIN``（= 它所在的 pip
    落位目录），所以原件加载自己的同级依赖时拿到的**是 pip 那份**。
    而改名副本在改名区里，``$ORIGIN`` 指向改名区 → 找不到就退到
    ``ld.so.cache`` → 拿到 **apt 那份**。

    实测（CUDA 13.0）：pip 的 ``libnvJitLink.so.13``（103,602,848 B，
    build-id ``1c916549…``）与 apt 的同名件（98,806,736 B，build-id
    ``157d67e6…``）**是两个不同的构建**（版本号都是 13.0.88）。差分测试的
    「基线」与「被测」必须加载**同一批**依赖文件，否则两边的差异里会掺进
    「换了一份 nvJitLink 构建」这种与被测对象无关的噪声。

    所以：把原件同目录里的这些依赖**符号链接**进改名区，让副本的
    ``$ORIGIN`` 解析到与原件**完全相同**的那个文件。
    """
    replaced_set = set(replaced)
    src_dir = os.path.dirname(src)
    out: List[str] = []
    for needed in read_needed(src):
        if needed in replaced_set:
            continue
        if needed in out:
            continue
        if os.path.isfile(os.path.join(src_dir, needed)):
            out.append(needed)
    return out


def _link_sibling(out_dir: str, name: str, target: str) -> str:
    """把原件同目录的依赖符号链接进改名区（目标用**绝对路径**）。"""
    link_path = os.path.join(out_dir, name)
    if os.path.lexists(link_path):
        os.remove(link_path)
    os.symlink(target, link_path)
    return link_path


def prepare_one(entry: _PlanEntry, out_dir: str) -> Dict[str, object]:
    """复制一个官方库、改掉副本的 DT_SONAME 与 DT_NEEDED，并建好符号链接。"""
    old_soname = entry.old_soname
    new_soname = entry.new_soname

    # 长度约束由 patch_copy 复查（它会抛 ElfError）；这里先自查一次，
    # 好给出更贴合场景的错误信息。
    if len(new_soname.encode()) > len(old_soname.encode()):
        raise ElfError(
            "新 soname %r 比原名 %r 长 —— DT_STRTAB 不重定位，写不进去。"
            "**不会静默截断**（截断会产生可能撞名的名字）。" % (new_soname, old_soname))

    dst = os.path.join(out_dir, old_soname + _REAL_SUFFIX)
    rec = patch_copy(entry.src, dst, new_soname, entry.needed_map or None)

    # 改完再读一次，确认真的改了 —— 不信任「写入了就一定生效」。
    verify = read_soname(dst)
    if verify != new_soname:
        raise ElfError("%s: 改写后读回的 DT_SONAME 是 %r，不是期望的 %r"
                       % (dst, verify, new_soname))
    verify_needed = read_needed(dst)
    for old_needed, new_needed in entry.needed_map.items():
        if old_needed in verify_needed:
            raise ElfError("%s: DT_NEEDED 里仍然残留原名 %r（期望已改成 %r）"
                           % (dst, old_needed, new_needed))
        if new_needed not in verify_needed:
            raise ElfError("%s: DT_NEEDED 里找不到期望的新名 %r" % (dst, new_needed))

    rec["link"] = _link_for(out_dir, new_soname, dst)
    return rec


def write_manifest(out_dir: str, records: List[Dict[str, object]]) -> str:
    """写清单（运行期靠它找到副本的绝对路径）。

    **格式不变**（`src/forward/forward_manifest.h` 依赖它）：
    ``<官方 soname> <改名副本的绝对路径> <副本的新 soname>``。
    """
    path = os.path.join(out_dir, _MANIFEST_NAME)
    lines = [
        "# OpenCuda · 真实库清单（由 tools/forward/prepare_real_libs.py 生成）",
        "#",
        "# 格式：<官方 soname> <改名副本的绝对路径> <副本的新 soname>",
        "#",
        "# 运行期按**绝对路径** dlopen 副本 —— 不猜文件名，不走 soname 解析。",
        "#",
        "# 副本的 DT_NEEDED 已改写：指向同一批可替换库的条目 → 对应副本的新 soname。",
        "# 每个副本旁还有一个同名符号链接 <新 soname> → <官方 soname>.real，",
        "# 供动态链接器按文件名解析到我们的副本。",
        "#",
    ]
    for rec in records:
        lines.append("%s %s %s" % (rec["old_soname"], rec["dst"], rec["new_soname"]))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


# ── 验证：副本集合是否真的自洽 ───────────────────────────────────────────────
def _load_dynamic_lib():
    """拿到带 dlinfo/dladdr 的 libc（或 None）。"""
    import ctypes

    for candidate in (None, "libdl.so.2", "libc.so.6"):
        try:
            lib = ctypes.CDLL(candidate) if candidate is not None else ctypes.CDLL(None)
            lib.dlinfo
            lib.dladdr
            # 显式声明签名：ctypes 默认把 int 当 C int 传，句柄是 64 位指针，
            # 不声明会在 64 位平台上截断。
            lib.dlinfo.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
            lib.dlinfo.restype = ctypes.c_int
            lib.dladdr.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.dladdr.restype = ctypes.c_int
            return lib
        except (OSError, AttributeError):
            continue
    return None


def _link_map_type():
    """glibc 的 `struct link_map` 前缀（公开头文件里没有，布局是 ABI 稳定的）。"""
    import ctypes

    class LinkMap(ctypes.Structure):
        pass

    LinkMap._fields_ = [
        ("l_addr", ctypes.c_void_p),
        ("l_name", ctypes.c_char_p),
        ("l_ld", ctypes.c_void_p),
        ("l_next", ctypes.POINTER(LinkMap)),
        ("l_prev", ctypes.POINTER(LinkMap)),
        ("l_real", ctypes.POINTER(LinkMap)),
        ("l_ns", ctypes.c_void_p),
        ("l_libname", ctypes.c_void_p),
    ]
    return LinkMap


def _loaded_objects(lib, handle) -> List[str]:
    """用 dlinfo(RTLD_DI_LINKMAP) 遍历进程里已加载的共享对象。"""
    import ctypes

    link_map = _link_map_type()
    head = ctypes.POINTER(link_map)()
    raw_handle = ctypes.c_void_p(handle._handle)
    rc = lib.dlinfo(raw_handle, 2, ctypes.byref(head))  # 2 == RTLD_DI_LINKMAP
    if rc != 0 or not head:
        return []
    out: List[str] = []
    cur = head
    for _ in range(4096):
        if not cur:
            break
        node = cur.contents
        name = node.l_name.decode("utf-8", "replace") if node.l_name else ""
        out.append(name)
        cur = node.l_next
    return out


def _dladdr(lib, addr) -> Optional[str]:
    import ctypes

    class DlInfo(ctypes.Structure):
        _fields_ = [
            ("dli_fname", ctypes.c_char_p),
            ("dli_fbase", ctypes.c_void_p),
            ("dli_sname", ctypes.c_char_p),
            ("dli_saddr", ctypes.c_void_p),
        ]

    info = DlInfo()
    if lib.dladdr(ctypes.c_void_p(addr), ctypes.byref(info)) == 0:
        return None
    return info.dli_fname.decode("utf-8", "replace") if info.dli_fname else None


def _rtld_flags():
    """RTLD_NOW / RTLD_LOCAL（不同 Python 版本的 ctypes 暴露得不一样）。"""
    import ctypes

    return (getattr(ctypes, "RTLD_NOW", 2), getattr(ctypes, "RTLD_LOCAL", 0))


def verify_library_set(records: List[Dict[str, object]],
                       probe_symbols: Optional[Dict[str, Sequence[str]]] = None) -> List[str]:
    """验证改名副本集合**自洽**：进程里不得出现任何被替换库的原版。

    返回问题列表（空列表 = 全部通过）。
    """
    import ctypes

    rtld_now, rtld_local = _rtld_flags()
    problems: List[str] = []
    lib = _load_dynamic_lib()
    if lib is None:
        return ["拿不到 dlinfo/dladdr（无法验证依赖解析）"]

    out_dir = os.path.dirname(str(records[0]["dst"])) if records else ""
    # 被替换库的原版文件名（副本叫 <soname>.real，符号链接叫 <新 soname>，
    # 所以「basename 恰好等于原 soname」= 原版进了进程）。
    replaced_basenames = {str(rec["old_soname"]) for rec in records}
    original_paths = {os.path.realpath(str(rec["src"])) for rec in records if rec.get("src")}

    for rec in records:
        dst = str(rec["dst"])
        old_soname = str(rec["old_soname"])
        new_soname = str(rec["new_soname"])

        # ① ELF 结构完好：readelf -d 无错
        try:
            proc = subprocess.run(["readelf", "-d", dst], capture_output=True, text=True)
        except (OSError, subprocess.SubprocessError) as exc:
            problems.append("%s: readelf 执行失败: %s" % (dst, exc))
            continue
        if proc.returncode != 0 or proc.stderr.strip():
            problems.append("%s: readelf -d 报错（rc=%s）: %s"
                            % (dst, proc.returncode, proc.stderr.strip()))

        # ② 能被 dlopen
        try:
            handle = ctypes.CDLL(dst, mode=rtld_now | rtld_local)
        except OSError as exc:
            problems.append("%s: dlopen 失败: %s" % (dst, exc))
            continue

        # ③ 进程里不得有被替换库的原版
        #    判据是**文件名**：副本叫 <soname>.real、符号链接叫 <新 soname>，
        #    所以 basename 恰好是原 soname 的那个，就是原版 —— 无论它来自
        #    pip 落位还是 apt 落位（PM 实测：原版来自 /usr/local/cuda/...）。
        loaded = _loaded_objects(lib, handle)
        for path in loaded:
            base = os.path.basename(path)
            if base in replaced_basenames:
                problems.append(
                    "%s: dlopen 之后进程里出现了**原版** %s（路径 %s）—— "
                    "改名副本集合不自洽（差分测试会变成「官方 vs 官方」→ 永远全绿）"
                    % (dst, base, path))
            elif original_paths and os.path.realpath(path) in original_paths:
                problems.append("%s: dlopen 之后进程里出现了原版 %s（路径 %s）"
                                % (dst, base, path))

        # ④ 依赖是否真的落在副本上：DT_NEEDED 里不得再有被替换库的原名
        for needed in read_needed(dst):
            if needed == new_soname:
                continue
            if needed in replaced_basenames:
                problems.append("%s: DT_NEEDED 仍指向原名 %s" % (dst, needed))

        # ⑤ 抽查导出符号的归属（dladdr 反查）
        for sym in (probe_symbols or {}).get(old_soname, ()):
            try:
                addr = ctypes.cast(getattr(handle, sym), ctypes.c_void_p).value
            except AttributeError:
                problems.append("%s: 副本里取不到符号 %s" % (dst, sym))
                continue
            owner = _dladdr(lib, addr)
            if owner is None:
                problems.append("%s: dladdr(%s) 失败" % (dst, sym))
                continue
            if out_dir and os.path.realpath(owner) != os.path.realpath(dst) \
                    and not os.path.realpath(owner).startswith(os.path.realpath(out_dir) + os.sep):
                problems.append("%s: 符号 %s 的归属是 %s（不是副本）" % (dst, sym, owner))
    return problems


def _default_probe_symbols() -> Dict[str, Sequence[str]]:
    """抽查用的公开符号（只取公开头文件里声明的 API 名）。"""
    return {
        "libcublas.so.13": ("cublasCreate_v2", "cublasSgemm", "cublasDestroy_v2"),
        "libcublasLt.so.13": ("cublasLtMatmul", "cublasLtCreate"),
        "libcudart.so.13": ("cudaMalloc", "cudaFree"),
    }


def _read_manifest(out_dir: str) -> List[Dict[str, object]]:
    """读回清单（供 --verify-only 使用）。"""
    path = os.path.join(out_dir, _MANIFEST_NAME)
    records: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) != 3:
                raise ElfError("%s 第 %d 行字段数不对（应为 3）：%r" % (path, line_no, line))
            records.append({
                "old_soname": fields[0],
                "dst": fields[1],
                "new_soname": fields[2],
                "src": "",  # 清单里没有原版路径；验证「原版是否入进程」时按 basename 比对
            })
    return records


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
    ap.add_argument("--no-patch-needed", action="store_true",
                    help="不改 DT_NEEDED（只改 DT_SONAME）。"
                         "默认**会**改：改名副本必须自洽，否则原版会被拉进进程。")
    ap.add_argument("--no-sibling-links", action="store_true",
                    help="不把原件同目录的非替换依赖符号链接进改名区。"
                         "默认**会**链接：否则副本会从 apt 路径拿到与原件**不同构建**"
                         "的同名依赖（实测 libnvJitLink.so.13）。")
    ap.add_argument("--verify", action="store_true",
                    help="生成后做一次自洽性验证（dlopen + 遍历 link map）。")
    ap.add_argument("--verify-only", action="store_true",
                    help="不生成，只按已有的清单做自洽性验证。")
    args = ap.parse_args(argv)

    out_dir = os.path.abspath(args.out_dir)

    # ── --verify-only：只验证 ────────────────────────────────────────────────
    if args.verify_only:
        try:
            records = _read_manifest(out_dir)
        except (OSError, ElfError) as exc:
            sys.stderr.write("[prepare] 读清单失败: %s\n" % exc)
            return 2
        if not records:
            sys.stderr.write("[prepare] 清单为空: %s\n" % os.path.join(out_dir, _MANIFEST_NAME))
            return 2
        problems = verify_library_set(records, _default_probe_symbols())
        if problems:
            sys.stderr.write("[prepare] 自洽性验证**失败**：\n")
            for p in problems:
                sys.stderr.write("  - %s\n" % p)
            return 1
        print("[prepare] 自洽性验证通过：%d 个副本，原版均未进入进程" % len(records))
        return 0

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

    # ── 阶段 1：计划（本轮处理哪些库、新 soname 是什么、NEEDED 怎么改）────────
    raw_entries: List[Tuple[str, str, str]] = []
    failures: List[str] = []
    for soname in sonames:
        src = located.get(soname)
        if src is None:
            failures.append("%s: 未定位到官方库" % soname)
            continue
        old_soname = read_soname(src)
        if old_soname is None:
            failures.append("%s: 没有 DT_SONAME，无法隔离" % src)
            continue
        try:
            new_soname = explicit_new.get(soname) or default_new_soname(old_soname)
        except ValueError as exc:
            failures.append("%s: %s" % (soname, exc))
            continue
        if len(new_soname.encode()) > len(old_soname.encode()):
            failures.append("%s: 新 soname %r 比原名 %r 长 —— 写不进去（不会静默截断）"
                            % (soname, new_soname, old_soname))
            continue
        raw_entries.append((old_soname, src, new_soname))

    if failures:
        sys.stderr.write("[prepare] 以下库处理失败：\n")
        for line in failures:
            sys.stderr.write("  - %s\n" % line)
        return 1

    try:
        plan = plan_library_set(raw_entries)
    except ElfError as exc:
        sys.stderr.write("[prepare] %s\n" % exc)
        return 1

    if not args.no_patch_needed:
        for entry in plan:
            entry.needed_map = dict(entry.needed_map)
    else:
        for entry in plan:
            entry.needed_map = {}

    # ── 阶段 2：复制 + 改写 ──────────────────────────────────────────────────
    if not args.dry_run:
        os.makedirs(out_dir, exist_ok=True)

    records: List[Dict[str, object]] = []
    failures = []
    replaced_set = {entry.old_soname for entry in plan}
    new_name_set = {entry.new_soname for entry in plan}
    # 同一个依赖名可能被多个库需要；记录它指向哪个文件，避免后一个悄悄覆盖前一个。
    sibling_targets: Dict[str, str] = {}
    for entry in plan:
        if args.dry_run:
            # 只报告计划，**不写任何文件**（旧实现会真的去复制 → 目录不存在就报错）。
            print("[prepare] [dry-run] %s → %s (DT_SONAME: %s → %s)"
                  % (entry.src, os.path.join(out_dir, entry.old_soname + _REAL_SUFFIX),
                     entry.old_soname, entry.new_soname))
            for old_needed, new_needed in entry.needed_map.items():
                print("[prepare] [dry-run]     DT_NEEDED: %s → %s"
                      % (old_needed, new_needed))
            print("[prepare] [dry-run]     符号链接: %s → %s"
                  % (os.path.join(out_dir, entry.new_soname),
                     entry.old_soname + _REAL_SUFFIX))
            for name in sibling_link_targets(entry.src, replaced_set):
                print("[prepare] [dry-run]     同级依赖: %s → %s"
                      % (os.path.join(out_dir, name),
                         os.path.join(os.path.dirname(entry.src), name)))
            continue
        try:
            rec = prepare_one(entry, out_dir)
        except ElfError as exc:
            failures.append("%s: %s" % (entry.old_soname, exc))
            continue
        except (OSError, ValueError) as exc:
            failures.append("%s: %s" % (entry.old_soname, exc))
            continue
        records.append(rec)

        patched = rec.get("patched_needed") or {}
        print("[prepare] %s → %s (DT_SONAME: %s → %s)"
              % (rec["src"], rec["dst"], rec["old_soname"], rec["new_soname"]))
        if patched:
            for old_needed, new_needed in patched.items():
                print("[prepare]     DT_NEEDED: %s → %s" % (old_needed, new_needed))
        else:
            print("[prepare]     DT_NEEDED: 无需改动")
        print("[prepare]     符号链接: %s → %s"
              % (rec["link"], os.path.basename(str(rec["dst"]))))

        # ── 同级依赖链接：让副本的 $ORIGIN 解析到与原件**同一个文件** ──────
        if args.no_sibling_links:
            continue
        src_dir = os.path.dirname(entry.src)
        for name in sibling_link_targets(entry.src, replaced_set):
            if name in new_name_set:
                # 极不可能发生：新 soname 与某个依赖同名 → 跳过，绝不覆盖副本链接。
                sys.stderr.write("[prepare] 跳过 %s：与某个副本的新 soname 同名\n" % name)
                continue
            target = os.path.join(src_dir, name)
            previous = sibling_targets.get(name)
            if previous is not None and os.path.realpath(previous) != os.path.realpath(target):
                sys.stderr.write(
                    "[prepare] 跳过 %s：已指向 %s，与本次的 %s 不是同一个文件\n"
                    % (name, previous, target))
                continue
            sibling_targets[name] = target
            link = _link_sibling(out_dir, name, target)
            rec.setdefault("sibling_links", []).append({"name": name, "link": link,
                                                        "target": target})
            print("[prepare]     同级依赖: %s → %s（与原件同一文件）"
                  % (link, target))

    if failures:
        sys.stderr.write("[prepare] 以下库处理失败：\n")
        for line in failures:
            sys.stderr.write("  - %s\n" % line)
        return 1

    # ── 报告：仍然指向「未改名库」的外部依赖（显式说明，不静默）─────────────
    replaced = {str(rec["old_soname"]) for rec in records}
    new_names = {str(rec["new_soname"]) for rec in records}
    sibling_linked = {s["name"] for rec in records
                      for s in (rec.get("sibling_links") or [])}
    external: Dict[str, List[str]] = {}
    for rec in records:
        for needed in read_needed(str(rec["dst"])):
            if needed in replaced or needed in new_names or needed in sibling_linked:
                continue
            if needed.startswith(("libc.so", "libm.so", "libpthread", "librt",
                                  "libdl.so", "libgcc", "libstdc", "ld-linux",
                                  "libz.so", "libnuma", "libresolv")):
                continue  # 系统库，不归我们管
            external.setdefault(needed, []).append(str(rec["old_soname"]))
    if external:
        print("[prepare] 注意：以下依赖**不在**本批可替换库里，也**没有**原件同级的对应文件 —— "
              "会从系统路径（ld.so.cache）加载，可能与原件那份**不是同一构建**：")
        for name, users in sorted(external.items()):
            print("[prepare]     %s  ← %s" % (name, ", ".join(sorted(users))))
    if sibling_linked:
        print("[prepare] 同级依赖已链接到原件的同一文件（避免混用 apt / pip 两份构建）：%s"
              % ", ".join(sorted(sibling_linked)))

    if not args.dry_run:
        manifest_path = write_manifest(out_dir, records)
        print("[prepare] 清单: %s" % manifest_path)

    # ── 阶段 3：自洽性验证 ──────────────────────────────────────────────────
    if args.verify and records:
        problems = verify_library_set(records, _default_probe_symbols())
        if problems:
            sys.stderr.write("[prepare] 自洽性验证**失败**：\n")
            for p in problems:
                sys.stderr.write("  - %s\n" % p)
            return 1
        print("[prepare] 自洽性验证通过：%d 个副本，原版均未进入进程" % len(records))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
