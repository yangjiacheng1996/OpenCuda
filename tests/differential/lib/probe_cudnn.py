#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cuDNN 差分探针（E8 · SA-0025 · M3）。

作用
----
在**同一个进程**里加载「官方基线侧」与「被测侧」两份 cuDNN，对同一组
公开 API 调用记录可逐项比对的检查项：

1. **符号归属反查**（防假绿的核心）：``dladdr(dlsym(handle, sym))`` 报告每个
   被调用符号**实际**归属哪个文件 —— 一旦归属错位，比较器立刻判 FAIL。
2. **生命周期**：``cudnnCreate`` / ``cudnnDestroy`` / ``cudnnSetStream``。
3. **描述符家族**：``cudnnBackendCreateDescriptor`` → ``SetAttribute`` →
   ``GetAttribute`` → ``Finalize`` → ``DestroyDescriptor``（M3 要实现的那一族）。
4. **错误路径**：属性 id 非法 / 类型不对 / size 不匹配 / 空指针 …
   **一律以官方实测返回码为准**（不按直觉写）。
5. **数值**：一个最小卷积（NCHW / fp32）→ 与**主机 CPU 参考实现**逐元素比对。
6. **版本查询**：``cudnnGetVersion`` / ``cudnnGetProperty`` /
   ``cudnnGraphVersionCheck`` / ``cudnnOpsVersionCheck``。

cuDNN 的三个「非普通库」特性（本探针的全部难点）
--------------------------------------------------
1. **壳 + 9 个子库**：官方 ``libcudnn.so.9`` 只有 129 KB，是个**调度壳**；
   232 个 API 全在壳里导出，真正的实现在 ``libcudnn_graph.so.9`` 等
   **9 个子库**里，**运行时 dlopen**（走 ``$ORIGIN``）。
   → 改名副本必须把子库**符号链接**进隔离目录，否则壳直接 ``abort()``。
   → **隔离判据必须区分「壳」与「子库」**：子库**就是**官方原件，它们**应该**
     在进程里；壳**不应该**。
2. **弱符号**：**本项目的产物** ``libcudnn.so.9`` 导出 228 个 **W（弱）** 桩
   （实测：``nm -D --defined-only`` → 228 W + 1 个 opencuda_*），
   而**官方**壳导出的是 232 个 **T（强）** 符号（实测）。
   → 进程里同时存在「我们的弱桩」与「官方的强符号」，
     归属反查必须用**句柄作用域**的 ``dlsym``（不能用 ``RTLD_DEFAULT``），
     再用 ``dladdr`` 看**定义所在的对象**。
3. **必须先有 CUDA Runtime**：实测 —— 进程里没有 ``libcudart.so.13`` 时，
   cuDNN 的 engine 全部 ``isSupported()==false``，heuristics 返回 **0 个**
   可用 engine config（详见 ``tests/differential/README.md`` §18）。

用法
----
    # 同一进程内跑「官方基线」与「被测」两段
    python3 probe_cudnn.py two-segment \
        --baseline-lib ... --subject-lib ... \
        --cases ... --out-dir ... --work-dir ...

    # 单段（产出比较器可消费的结果 JSON）
    python3 probe_cudnn.py probe --lib ... --cases ... --out result.json
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import elf_soname  # noqa: E402  （只读复用：改 DT_SONAME 的现成工具，SA-0014）

# ── cuDNN 9.24.0 公开 ABI 常量 ─────────────────────────────────────────────
# 来源：pip 包 nvidia-cudnn-cu13 9.24.0.43 的公开头文件
#   <site-packages>/nvidia/cudnn/include/{cudnn_graph.h,cudnn_ops.h,cudnn_cnn.h}
# 常量值由「gcc + 官方头文件」实测导出（见交付说明）；
# **只抄声明与枚举值，不抄实现**（AGENTS.md §7.2 净室）。

# cudnnStatus_t（cuDNN 9 的错误码不是 0..13 的老一套 —— 实测）
CUDNN_STATUS_SUCCESS = 0
CUDNN_STATUS_NOT_INITIALIZED = 1001
CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH = 1002
CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED = 1008
CUDNN_STATUS_BAD_PARAM = 2000
CUDNN_STATUS_BAD_PARAM_NULL_POINTER = 2002
CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER = 2003
CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED = 2004
CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND = 2005
CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT = 2006
CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE = 2010
CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE = 2012
CUDNN_STATUS_NOT_SUPPORTED = 3000
CUDNN_STATUS_NOT_SUPPORTED_SHAPE = 3002
CUDNN_STATUS_INTERNAL_ERROR = 4000
CUDNN_STATUS_ALLOC_FAILED = 4003
CUDNN_STATUS_EXECUTION_FAILED = 5000

# libraryPropertyType（来自 CUDA 的 library_types.h —— cuDNN 复用了它）
LIBPROP_MAJOR_VERSION = 0
LIBPROP_MINOR_VERSION = 1
LIBPROP_PATCH_LEVEL = 2

# cudnnDataType_t
CUDNN_DATA_FLOAT = 0
CUDNN_DATA_DOUBLE = 1
CUDNN_DATA_HALF = 2
CUDNN_DATA_BFLOAT16 = 9

# cudnnConvolutionMode_t
CUDNN_CONVOLUTION = 0
CUDNN_CROSS_CORRELATION = 1

# cudnnBackendDescriptorType_t
CUDNN_BACKEND_POINTWISE_DESCRIPTOR = 0
CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR = 1
CUDNN_BACKEND_ENGINE_DESCRIPTOR = 2
CUDNN_BACKEND_ENGINECFG_DESCRIPTOR = 3
CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR = 4
CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR = 5
CUDNN_BACKEND_INTERMEDIATE_INFO_DESCRIPTOR = 6
CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR = 10
CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR = 15
CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR = 16
CUDNN_BACKEND_TENSOR_DESCRIPTOR = 17

# cudnnBackendAttributeName_t
CUDNN_ATTR_CONVOLUTION_COMP_TYPE = 100
CUDNN_ATTR_CONVOLUTION_CONV_MODE = 101
CUDNN_ATTR_CONVOLUTION_DILATIONS = 102
CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES = 103
CUDNN_ATTR_CONVOLUTION_POST_PADDINGS = 104
CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS = 105
CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS = 106
CUDNN_ATTR_ENGINEHEUR_MODE = 200
CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH = 201
CUDNN_ATTR_ENGINEHEUR_RESULTS = 202
CUDNN_ATTR_ENGINECFG_ENGINE = 300
CUDNN_ATTR_EXECUTION_PLAN_HANDLE = 400
CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG = 401
CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE = 402
CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA = 700
CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA = 701
CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC = 702
CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W = 703
CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X = 704
CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y = 705
CUDNN_ATTR_OPERATIONGRAPH_HANDLE = 800
CUDNN_ATTR_OPERATIONGRAPH_OPS = 801
CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT = 900
CUDNN_ATTR_TENSOR_DATA_TYPE = 901
CUDNN_ATTR_TENSOR_DIMENSIONS = 902
CUDNN_ATTR_TENSOR_STRIDES = 903
CUDNN_ATTR_TENSOR_UNIQUE_ID = 906
CUDNN_ATTR_TENSOR_IS_VIRTUAL = 907
CUDNN_ATTR_TENSOR_IS_BY_VALUE = 908
CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS = 1000
CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS = 1001
CUDNN_ATTR_VARIANT_PACK_WORKSPACE = 1003

# cudnnBackendAttributeType_t
CUDNN_TYPE_HANDLE = 0
CUDNN_TYPE_DATA_TYPE = 1
CUDNN_TYPE_BOOLEAN = 2
CUDNN_TYPE_INT64 = 3
CUDNN_TYPE_FLOAT = 4
CUDNN_TYPE_DOUBLE = 5
CUDNN_TYPE_VOID_PTR = 6
CUDNN_TYPE_CONVOLUTION_MODE = 7
CUDNN_TYPE_HEUR_MODE = 8
CUDNN_TYPE_NUMERICAL_NOTE = 11
CUDNN_TYPE_INT32 = 23
CUDNN_TYPE_BACKEND_DESCRIPTOR = 15

# cudnnBackendHeurMode_t
CUDNN_HEUR_MODE_INSTANT = 0
CUDNN_HEUR_MODE_B = 1
CUDNN_HEUR_MODE_FALLBACK = 2
CUDNN_HEUR_MODE_A = 3

# cudnnTensorFormat_t
CUDNN_TENSOR_NCHW = 0

# cudnnConvolutionFwdAlgo_t
CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM = 0
CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM = 1
CUDNN_CONVOLUTION_FWD_ALGO_GEMM = 2
CUDNN_CONVOLUTION_FWD_ALGO_DIRECT = 3
CUDNN_CONVOLUTION_FWD_ALGO_FFT = 4
CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING = 5

# ── 官方 cuDNN 的「壳」与 9 个子库 ─────────────────────────────────────────
# 实测（CUDA 13.0 / pip nvidia-cudnn-cu13 9.24.0.43）：
#   壳 libcudnn.so.9        129240 B   DT_SONAME=libcudnn.so.9  DT_RPATH=$ORIGIN
#   子库（运行时 dlopen，查找顺序 .so.9.24.0 → .so.9.24 → .so.9）
CUDNN_SHELL_SONAME = "libcudnn.so.9"
CUDNN_SUBLIBRARY_SONAMES = (
    "libcudnn_adv.so.9",
    "libcudnn_cnn.so.9",
    "libcudnn_engines_precompiled.so.9",
    "libcudnn_engines_runtime_compiled.so.9",
    "libcudnn_engines_tensor_ir.so.9",
    "libcudnn_ext.so.9",
    "libcudnn_graph.so.9",
    "libcudnn_heuristic.so.9",
    "libcudnn_ops.so.9",
)


class MissingSymbol(RuntimeError):
    """被测库没有导出该符号。"""


class ProbeError(RuntimeError):
    """探针自身的问题（加载失败 / 用例执行异常 / 隔离失效）。"""


class IsolationError(ProbeError):
    """隔离失效 —— 差分结果会变成假绿，必须硬失败。"""


# ── 检查项构造 ─────────────────────────────────────────────────────────────
def err(name: str, rc: int) -> Tuple[str, str, Any]:
    return (name, "error_code", int(rc))


def num(name: str, value: Any) -> Tuple[str, str, Any]:
    return (name, "numeric", float(value))


def byt(name: str, payload: bytes) -> Tuple[str, str, Any]:
    return (name, "bytes", {"sha256": hashlib.sha256(payload).hexdigest(), "len": len(payload)})


def strv(name: str, value: str) -> Tuple[str, str, Any]:
    return (name, "string", value)


def inf(name: str, value: Any) -> Tuple[str, str, Any]:
    return (name, "informational", value)


# ── dladdr：确认「真正被加载」的是哪个文件 ───────────────────────────────
class _DlInfo(ctypes.Structure):
    _fields_ = [
        ("dli_fname", ctypes.c_char_p),
        ("dli_fbase", ctypes.c_void_p),
        ("dli_sname", ctypes.c_char_p),
        ("dli_saddr", ctypes.c_void_p),
    ]


def _dladdr_fname(address: int) -> Optional[str]:
    """返回该函数地址所属的共享对象文件路径。"""
    try:
        libc = ctypes.CDLL(None)
        dladdr = libc.dladdr
    except (OSError, AttributeError):
        try:
            dladdr = ctypes.CDLL("libdl.so.2").dladdr
        except (OSError, AttributeError):
            return None
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]
    dladdr.restype = ctypes.c_int
    info = _DlInfo()
    if dladdr(ctypes.c_void_p(address), ctypes.byref(info)) == 0:
        return None
    if not info.dli_fname:
        return None
    return info.dli_fname.decode("utf-8", "replace")


def _symbol_addr(lib: ctypes.CDLL, name: str) -> Optional[int]:
    """取符号地址（**句柄作用域**的 dlsym）。

    ⚠️ 必须用**本侧的句柄**查，不能用 ``RTLD_DEFAULT``：
    cuDNN 的进程里同时存在「本侧的弱桩」与「官方的强符号」，
    全局查找会命中**先加载**的那一份 → 归属反查会说谎（AGENTS.md §16）。
    """
    try:
        func = getattr(lib, name)
    except AttributeError:
        return None
    return ctypes.cast(func, ctypes.c_void_p).value or None


def _same_file(a: Optional[str], b: Optional[str]) -> bool:
    if not a or not b:
        return False
    try:
        return os.path.realpath(a) == os.path.realpath(b)
    except OSError:
        return False


def _file_identity(path: Optional[str]) -> Optional[Tuple[int, int]]:
    """返回 ``(st_dev, st_ino)`` —— 判「是不是同一个文件」的权威依据。

    为什么不能只用 realpath：realpath 认不出**硬链接**（同 inode、两路径名）。
    「差分两侧落到同一个文件」恰恰是假绿最隐蔽的一种形态 → 跨侧比较一律用 inode。
    """
    if not path:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _same_inode(a: Optional[str], b: Optional[str]) -> bool:
    ia = _file_identity(a)
    ib = _file_identity(b)
    if ia is None or ib is None:
        return False
    return ia == ib


class _DlPhdrInfo(ctypes.Structure):
    """``struct dl_phdr_info`` 的最小镜像（只用到 ``dlpi_name``）。"""

    _fields_ = [
        ("dlpi_addr", ctypes.c_void_p),
        ("dlpi_name", ctypes.c_char_p),
        ("dlpi_phdr", ctypes.c_void_p),
        ("dlpi_phnum", ctypes.c_uint16),
        ("dlpi_adds", ctypes.c_uint64),
        ("dlpi_subs", ctypes.c_uint64),
        ("dlpi_tls_modid", ctypes.c_size_t),
    ]


_DL_ITERATE_CB = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(_DlPhdrInfo), ctypes.c_size_t, ctypes.c_void_p)


def _loaded_shared_objects() -> List[str]:
    """枚举本进程**已加载**的共享对象（路径列表）。

    用 ``dl_iterate_phdr`` 而不是 ``/proc/self/maps``：
      · 前者只列真正被加载的 ELF 共享对象；
      · 后者的路径可能被截断（> 4096 字符时写成 "… (deleted)"）。
    """
    try:
        libc = ctypes.CDLL(None)
        fn = libc.dl_iterate_phdr
    except (OSError, AttributeError):
        return []
    try:
        fn.argtypes = [_DL_ITERATE_CB, ctypes.c_void_p]
        fn.restype = ctypes.c_int
    except (AttributeError, TypeError):
        return []

    out: List[str] = []

    def _collect(info, _size, _data):  # noqa: ANN001 - ctypes 回调
        name = info.contents.dlpi_name
        if name:
            out.append(name.decode("utf-8", "replace"))
        return 0

    cb = _DL_ITERATE_CB(_collect)
    try:
        fn(cb, None)
    except Exception:  # noqa: BLE001 - 诊断用，取不到就当没有
        return out
    return out


def _sha256_file(path: str) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _files_identical(a: str, b: str) -> bool:
    """两个文件是否**逐字节**相同（先比大小与 inode，最后才哈希）。"""
    if not a or not b:
        return False
    try:
        if os.path.getsize(a) != os.path.getsize(b):
            return False
    except OSError:
        return False
    if _same_inode(a, b):
        return True
    ha, hb = _sha256_file(a), _sha256_file(b)
    return ha is not None and ha == hb


# ── ELF 动态符号表：读出符号的**绑定**（强 T / 弱 W）────────────────────
# 为什么需要：cuDNN 两侧的符号绑定**不一样**（实测）：
#   · 官方壳   → 232 个 **T（强）** 符号
#   · 我们的产物 → 228 个 **W（弱）** 桩（转发桩）
# 进程里同时存在两者 → 必须能说出「这个符号在本侧的文件里是强还是弱」。
# 实现只解析标准 ELF 动态段（DT_SYMTAB / DT_SYMENT / DT_HASH / DT_STRTAB），
# 不碰任何 NVIDIA 私有结构（净室，AGENTS.md §7.2）。
_DT_SYMTAB = 6
_DT_SYMENT = 11
_DT_HASH = 4
_DT_GNU_HASH = 0x6FFFFEF5


def _dynsym_count(elf: Any) -> int:
    """动态符号表的**符号个数**。

    优先用 ``DT_HASH`` 的 ``nchain``；现代二进制常常只有 ``DT_GNU_HASH``
    （CUDA 13.0 的官方 cuDNN 就是），那就按 GNU hash 的桶 + 链结构推出来。
    """
    entries = elf.dynamic_entries()
    hash_addr = None
    gnu_hash_addr = None
    for tag, val in entries:
        if tag == _DT_HASH:
            hash_addr = val
        elif tag == _DT_GNU_HASH:
            gnu_hash_addr = val

    if hash_addr is not None:
        off = elf.vaddr_to_offset(hash_addr)
        return int(struct.unpack_from(elf.endian + "I", elf.data, off + 4)[0])

    if gnu_hash_addr is None:
        return 0
    off = elf.vaddr_to_offset(gnu_hash_addr)
    nbuckets, symoffset, bloom_size, _shift = struct.unpack_from(
        elf.endian + "IIII", elf.data, off)
    buckets_off = off + 16 + bloom_size * 8
    max_sym = 0
    for i in range(nbuckets):
        b = struct.unpack_from(elf.endian + "I", elf.data, buckets_off + i * 4)[0]
        if b > max_sym:
            max_sym = b
    if max_sym < symoffset:
        return int(symoffset)
    chain_off = buckets_off + nbuckets * 4
    idx = max_sym - symoffset
    while True:
        val = struct.unpack_from(elf.endian + "I", elf.data, chain_off + idx * 4)[0]
        if (val & 1) == 0:  # 链的最后一个符号
            break
        idx += 1
    return int(symoffset + idx + 1)


def _symbol_bindings(path: str) -> Dict[str, str]:
    """返回该 ELF 的**已定义**动态符号 → 绑定（``"T"`` 强 / ``"W"`` 弱 / ``"?"`` 其它）。

    符号个数取自 ``DT_HASH`` / ``DT_GNU_HASH``（标准 ELF 定义），
    名字取自 ``DT_STRTAB``。
    """
    out: Dict[str, str] = {}
    try:
        elf = elf_soname._Elf(path)  # noqa: SLF001 - 复用框架内的 ELF 解析器
        entries = elf.dynamic_entries()
    except (elf_soname.ElfError, OSError):
        return out

    symtab_addr = None
    syment = None
    for tag, val in entries:
        if tag == _DT_SYMTAB:
            symtab_addr = val
        elif tag == _DT_SYMENT:
            syment = val
    if symtab_addr is None:
        return out
    syment = syment or 24

    try:
        strtab = elf.strtab()
        sym_off = elf.vaddr_to_offset(symtab_addr)
        nchain = _dynsym_count(elf)
    except (elf_soname.ElfError, struct.error, IndexError):
        return out

    for i in range(nchain):
        off = sym_off + i * syment
        if off + 24 > len(elf.data):
            break
        st_name, st_info, _st_other, st_shndx = struct.unpack_from(
            elf.endian + "IBBH", elf.data, off)
        if st_shndx == 0:  # UND
            continue
        end = strtab.find(b"\x00", st_name)
        if end < 0:
            continue
        name = strtab[st_name:end].decode("utf-8", "replace")
        bind = st_info >> 4
        if bind == 1:
            out[name] = "T"
        elif bind == 2:
            out[name] = "W"
        else:
            out[name] = "?"
    return out


def _binding_of(path: Optional[str], symbol: str) -> str:
    """某符号在**该文件**里的绑定；取不到返回 ``"?"``。"""
    if not path:
        return "?"
    binds = _symbol_bindings(path)
    return binds.get(symbol, "?")


# ── 符号绑定 ─────────────────────────────────────────────────────────────
class _Binder:
    """按需绑定符号，缺失时给出明确错误。"""

    def __init__(self, lib: ctypes.CDLL, label: str) -> None:
        self.lib = lib
        self.label = label
        self._cache: Dict[str, Any] = {}
        self._addr: Dict[str, int] = {}

    def fn(self, name: str, argtypes: Sequence[Any], restype: Any = ctypes.c_int) -> Any:
        if name in self._cache:
            return self._cache[name]
        try:
            func = getattr(self.lib, name)
        except AttributeError as exc:
            raise MissingSymbol(
                f"{self.label} 未导出符号 {name} —— 差分测试无法进行（这是替换面/ABI 的硬问题）"
            ) from exc
        func.argtypes = list(argtypes)
        func.restype = restype
        self._cache[name] = func
        self._addr[name] = ctypes.cast(func, ctypes.c_void_p).value or 0
        return func

    def addr(self, name: str) -> int:
        return self._addr.get(name, 0)

    def owner(self, name: str) -> Optional[str]:
        """该符号**实际**归属哪个文件（dladdr 反查）。"""
        a = self.addr(name)
        return _dladdr_fname(a) if a else None


class _ConvAlgoPerf(ctypes.Structure):
    """``cudnnConvolutionFwdAlgoPerf_t``（cuDNN 9.24 · cudnn_cnn.h 实测布局）。

    algo(int) + status(int) + time(float) + [pad 4] + memory(size_t)
    + determinism(int) + mathType(int) + reserved[3] → sizeof = 48
    """

    _fields_ = [
        ("algo", ctypes.c_int),
        ("status", ctypes.c_int),
        ("time", ctypes.c_float),
        ("memory", ctypes.c_size_t),
        ("determinism", ctypes.c_int),
        ("mathType", ctypes.c_int),
        ("reserved", ctypes.c_int * 3),
    ]


class CudnnApi(_Binder):
    """本探针用到的 cuDNN 公开 API 集合。"""

    def __init__(self, lib: ctypes.CDLL) -> None:
        super().__init__(lib, "libcudnn.so.9")

    # ── 生命周期 ───────────────────────────────────────────────────────────
    def cudnnCreate(self):  # noqa: N802
        return self.fn("cudnnCreate", [ctypes.POINTER(ctypes.c_void_p)])

    def cudnnDestroy(self):  # noqa: N802
        return self.fn("cudnnDestroy", [ctypes.c_void_p])

    def cudnnSetStream(self):  # noqa: N802
        return self.fn("cudnnSetStream", [ctypes.c_void_p, ctypes.c_void_p])

    def cudnnGetStream(self):  # noqa: N802
        return self.fn("cudnnGetStream", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)])

    # ── 版本 ───────────────────────────────────────────────────────────────
    def cudnnGetVersion(self):  # noqa: N802
        return self.fn("cudnnGetVersion", [], ctypes.c_size_t)

    def cudnnGetCudartVersion(self):  # noqa: N802
        return self.fn("cudnnGetCudartVersion", [], ctypes.c_size_t)

    def cudnnGetProperty(self):  # noqa: N802
        return self.fn("cudnnGetProperty", [ctypes.c_int, ctypes.POINTER(ctypes.c_int)])

    def cudnnGraphVersionCheck(self):  # noqa: N802
        return self.fn("cudnnGraphVersionCheck", [])

    def cudnnOpsVersionCheck(self):  # noqa: N802
        return self.fn("cudnnOpsVersionCheck", [])

    def cudnnGetErrorString(self):  # noqa: N802
        return self.fn("cudnnGetErrorString", [ctypes.c_int], ctypes.c_char_p)

    # ── 描述符家族（backend graph API）────────────────────────────────────
    def cudnnBackendCreateDescriptor(self):  # noqa: N802
        return self.fn("cudnnBackendCreateDescriptor",
                       [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)])

    def cudnnBackendDestroyDescriptor(self):  # noqa: N802
        return self.fn("cudnnBackendDestroyDescriptor", [ctypes.c_void_p])

    def cudnnBackendSetAttribute(self):  # noqa: N802
        return self.fn("cudnnBackendSetAttribute",
                       [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int64, ctypes.c_void_p])

    def cudnnBackendGetAttribute(self):  # noqa: N802
        return self.fn("cudnnBackendGetAttribute",
                       [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p])

    def cudnnBackendFinalize(self):  # noqa: N802
        return self.fn("cudnnBackendFinalize", [ctypes.c_void_p])

    def cudnnBackendExecute(self):  # noqa: N802
        return self.fn("cudnnBackendExecute",
                       [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p])

    # ── 经典卷积 API（数值用例走这条）────────────────────────────────────
    def cudnnCreateTensorDescriptor(self):  # noqa: N802
        return self.fn("cudnnCreateTensorDescriptor", [ctypes.POINTER(ctypes.c_void_p)])

    def cudnnDestroyTensorDescriptor(self):  # noqa: N802
        return self.fn("cudnnDestroyTensorDescriptor", [ctypes.c_void_p])

    def cudnnSetTensor4dDescriptor(self):  # noqa: N802
        return self.fn("cudnnSetTensor4dDescriptor",
                       [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int])

    def cudnnCreateFilterDescriptor(self):  # noqa: N802
        return self.fn("cudnnCreateFilterDescriptor", [ctypes.POINTER(ctypes.c_void_p)])

    def cudnnDestroyFilterDescriptor(self):  # noqa: N802
        return self.fn("cudnnDestroyFilterDescriptor", [ctypes.c_void_p])

    def cudnnSetFilter4dDescriptor(self):  # noqa: N802
        return self.fn("cudnnSetFilter4dDescriptor",
                       [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int])

    def cudnnCreateConvolutionDescriptor(self):  # noqa: N802
        return self.fn("cudnnCreateConvolutionDescriptor", [ctypes.POINTER(ctypes.c_void_p)])

    def cudnnDestroyConvolutionDescriptor(self):  # noqa: N802
        return self.fn("cudnnDestroyConvolutionDescriptor", [ctypes.c_void_p])

    def cudnnSetConvolution2dDescriptor(self):  # noqa: N802
        return self.fn("cudnnSetConvolution2dDescriptor",
                       [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int])

    def cudnnGetConvolutionForwardAlgorithm_v7(self):  # noqa: N802
        return self.fn("cudnnGetConvolutionForwardAlgorithm_v7",
                       [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                        ctypes.POINTER(ctypes.c_int), ctypes.c_void_p])

    def cudnnGetConvolutionForwardWorkspaceSize(self):  # noqa: N802
        return self.fn("cudnnGetConvolutionForwardWorkspaceSize",
                       [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                        ctypes.POINTER(ctypes.c_size_t)])

    def cudnnConvolutionForward(self):  # noqa: N802
        return self.fn("cudnnConvolutionForward",
                       [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p])


# ── CUDA 驱动 API（官方 Driver，OpenCuda 保留不替换）─────────────────────
class Driver:
    """最小 CUDA Driver API 封装：显存分配 / 拷贝 / 同步。

    ⚠️ 必须用 ``_v2`` 变体：CUDA 13 的 ``cuda.h`` 里
    ``#define cuMemAlloc cuMemAlloc_v2`` 等，直接调同名导出的**旧版**符号会段错误。
    """

    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1", mode=os.RTLD_NOW | os.RTLD_LOCAL)
        self._bind()
        self.ctx: Optional[ctypes.c_void_p] = None

    def _fn(self, name, argtypes, restype=ctypes.c_int):
        f = getattr(self.lib, name)
        f.argtypes = list(argtypes)
        f.restype = restype
        return f

    def _bind(self) -> None:
        self.cuInit = self._fn("cuInit", [ctypes.c_uint])
        self.cuDeviceGet = self._fn("cuDeviceGet", [ctypes.POINTER(ctypes.c_int), ctypes.c_int])
        self.cuDevicePrimaryCtxRetain = self._fn(
            "cuDevicePrimaryCtxRetain", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int])
        self.cuCtxSetCurrent = self._fn("cuCtxSetCurrent", [ctypes.c_void_p])
        self.cuCtxSynchronize = self._fn("cuCtxSynchronize", [])
        self.cuMemAlloc = self._fn("cuMemAlloc_v2",
                                   [ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_size_t])
        self.cuMemFree = self._fn("cuMemFree_v2", [ctypes.c_ulonglong])
        self.cuMemcpyHtoD = self._fn("cuMemcpyHtoD_v2",
                                     [ctypes.c_ulonglong, ctypes.c_void_p, ctypes.c_size_t])
        self.cuMemcpyDtoH = self._fn("cuMemcpyDtoH_v2",
                                     [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_size_t])

    def init(self) -> int:
        """初始化驱动并**保留 primary context**。"""
        rc = self.cuInit(0)
        if rc != 0:
            raise ProbeError(f"cuInit 失败：rc={rc}")
        dev = ctypes.c_int(0)
        rc = self.cuDeviceGet(ctypes.byref(dev), 0)
        if rc != 0:
            raise ProbeError(f"cuDeviceGet 失败：rc={rc}")
        ctx = ctypes.c_void_p(0)
        rc = self.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev)
        if rc != 0:
            raise ProbeError(f"cuDevicePrimaryCtxRetain 失败：rc={rc}")
        rc = self.cuCtxSetCurrent(ctx)
        if rc != 0:
            raise ProbeError(f"cuCtxSetCurrent 失败：rc={rc}")
        self.ctx = ctx
        return 0

    def alloc(self, nbytes: int) -> int:
        p = ctypes.c_ulonglong(0)
        rc = self.cuMemAlloc(ctypes.byref(p), nbytes)
        if rc != 0:
            raise ProbeError(f"cuMemAlloc({nbytes}) 失败：rc={rc}")
        return p.value

    def free(self, ptr: int) -> None:
        if ptr:
            self.cuMemFree(ctypes.c_ulonglong(ptr))

    def h2d(self, dst: int, src: bytes) -> int:
        return self.cuMemcpyHtoD(ctypes.c_ulonglong(dst), src, len(src))

    def d2h(self, dst: bytearray, src: int) -> int:
        buf = (ctypes.c_char * len(dst)).from_buffer(dst)
        return self.cuMemcpyDtoH(ctypes.cast(buf, ctypes.c_void_p),
                                 ctypes.c_ulonglong(src), len(dst))

    def sync(self) -> int:
        return self.cuCtxSynchronize()


# ── 数值工具 ─────────────────────────────────────────────────────────────
def _f32_to_bf16_bits(x: float) -> int:
    """float32 → bfloat16（截断到高 16 位，round-to-nearest-even）。"""
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    if (bits >> 23) & 0xFF == 0xFF and (bits & 0x7FFFFF):  # NaN
        return (bits >> 16) | 0x40
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return (rounded >> 16) & 0xFFFF


def encode(values: Sequence[float], dtype: str) -> bytes:
    """把 float 序列编码成目标 dtype 的原始字节。"""
    if dtype == "fp32":
        return struct.pack(f"<{len(values)}f", *values)
    if dtype == "fp16":
        return struct.pack(f"<{len(values)}e", *values)
    if dtype == "bf16":
        return b"".join(struct.pack("<H", _f32_to_bf16_bits(v)) for v in values)
    raise ProbeError(f"未知 dtype：{dtype}")


def decode_f32(raw: bytes, dtype: str) -> List[float]:
    """把原始字节解码回 float 列表（bf16 走手工解码）。"""
    if dtype == "fp32":
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))
    if dtype == "fp16":
        return list(struct.unpack(f"<{len(raw) // 2}e", raw))
    if dtype == "bf16":
        out: List[float] = []
        for i in range(0, len(raw), 2):
            (bits,) = struct.unpack_from("<H", raw, i)
            out.append(struct.unpack("<f", struct.pack("<I", bits << 16))[0])
        return out
    raise ProbeError(f"未知 dtype：{dtype}")


def _stat(values: Sequence[float]) -> Dict[str, float]:
    total = math.fsum(values)
    n = len(values) or 1
    mx = max((abs(v) for v in values), default=0.0)
    l2 = math.sqrt(math.fsum(v * v for v in values))
    return {"sum": total, "mean": total / n, "max_abs": mx, "l2": l2}


# ── 探针主体：加载库 + 跑用例 ────────────────────────────────────────────
class Segment:
    """一侧（官方基线 / 被测）的全部状态。

    隔离模型（cuDNN 特有）
    ----------------------
    * 每侧一个**独立目录**，目录里放：
      - 「壳」：官方 ``libcudnn.so.9`` 的副本，``DT_SONAME`` 被改成唯一名
        （``oc_cudnn_base`` / ``oc_cudnn_subj``）；
      - **9 个子库的符号链接**（指向官方原件）—— 壳在运行时按
        ``$ORIGIN`` dlopen 它们，**找不到就 abort()**（实测，ADR-001 §5.2）。
    * 「官方原件」的认定**只针对壳**：
      子库**就是**官方原件，它们**应该**在进程里（壳的算子就在那儿），
      把它们算成「泄漏」是误判 —— 判据必须区分「壳」与「子库」。
    """

    def __init__(self, lib_path: str, isolation_mode: str,
                 official_sonames: Optional[Sequence[str]] = None,
                 official_files: Optional[Sequence[str]] = None,
                 sublibrary_sonames: Optional[Sequence[str]] = None) -> None:
        self.lib_path = lib_path
        self.isolation_mode = isolation_mode
        self.warnings: List[str] = []
        self.official_sonames = {s for s in (official_sonames or ()) if s}
        self.official_files = [p for p in (official_files or ()) if p]
        self.sublibrary_sonames = {s for s in (sublibrary_sonames or ()) if s}

        try:
            self.lib = ctypes.CDLL(lib_path, mode=os.RTLD_NOW | os.RTLD_LOCAL)
        except OSError as exc:
            raise ProbeError(f"无法加载 {lib_path}: {exc}") from exc
        self.api = CudnnApi(self.lib)
        self.driver = Driver()
        self.driver.init()
        self.handle: Optional[ctypes.c_void_p] = None
        self._handle_rc = -1
        self.ownership = self._check_ownership()
        # 本侧文件里各符号的**绑定**（强 T / 弱 W）—— 实测：官方壳全是 T，
        # 我们的产物是 W（转发桩）→ 只记录，不参与判定。
        self._bindings: Optional[Dict[str, str]] = None

    def binding_of(self, symbol: str) -> str:
        """符号在**本侧文件**里的绑定（``"T"`` / ``"W"`` / ``"?"``）。"""
        if self._bindings is None:
            self._bindings = _symbol_bindings(self.lib_path)
        return self._bindings.get(symbol, "?")

    # ── 归属校验（防假绿的核心）──────────────────────────────────────────
    def _check_ownership(self) -> Dict[str, Any]:
        """用 dladdr 反查每个被调用符号**实际**归属的文件。"""
        info: Dict[str, Any] = {}
        real = os.path.realpath(self.lib_path)

        # 覆盖三个层面：生命周期 / 描述符家族 / 经典卷积
        symbols = [
            "cudnnCreate", "cudnnDestroy", "cudnnGetVersion", "cudnnGetProperty",
            "cudnnBackendCreateDescriptor", "cudnnBackendSetAttribute",
            "cudnnBackendGetAttribute", "cudnnBackendFinalize",
            "cudnnBackendExecute", "cudnnBackendDestroyDescriptor",
            "cudnnConvolutionForward", "cudnnGetConvolutionForwardAlgorithm_v7",
        ]
        for name in symbols:
            addr = _symbol_addr(self.lib, name)
            if addr is None:
                continue
            owner = _dladdr_fname(addr)
            info[name] = {"owner": owner, "owned_by_under_test": _same_file(owner, real)}
        return info
    @property
    def exec_file(self) -> Optional[str]:
        """本侧**真正执行**的实现所在文件（dladdr 反查）。"""
        return self.ownership.get("cudnnBackendCreateDescriptor", {}).get("owner")

    # ── 绝对判据 1：官方**壳** ────────────────────────────────────────────
    def _is_official_shell(self, path: Optional[str]) -> bool:
        """该路径是不是「官方原件的壳」。

        两种认定方式（任一成立即算）：
          · **inode 相同** —— 就是官方原件本身（硬链接也算）；
          · **文件名撞上官方 soname** —— 加载器就是按这个名字找库的，
            能被这样找到的文件必然是「按官方身份」被加载的那一份。
        """
        if not path:
            return False
        if os.path.basename(path) in self.official_sonames:
            return True
        for official in self.official_files:
            if _same_inode(path, official):
                return True
        return False

    # ── 绝对判据 2：进程里没有混入官方**壳** ─────────────────────────────
    def official_shell_leaks(self) -> List[str]:
        """进程里加载的、**就是官方壳**的共享对象。

        ⚠️ **只查壳，不查子库** —— 子库是官方原件的一部分，
        它们**应该**在进程里（壳的算子就在那儿），把它们算成泄漏是误判。
        """
        if not self.official_sonames and not self.official_files:
            return []
        leaks: List[str] = []
        for path in _loaded_shared_objects():
            if os.path.basename(path) in self.official_sonames:
                leaks.append(path)
                continue
            for official in self.official_files:
                if _same_inode(path, official):
                    leaks.append(path)
                    break
        return leaks

    # ── 诊断：进程里加载了哪些子库（**预期**在进程里）────────────────────
    def sublibs_present(self) -> List[str]:
        """进程里已加载的 cuDNN 子库（按 soname 排序）。

        这是**诊断信息**，不是判据：子库是官方原件的一部分，必须在进程里。
        """
        present = []
        for path in _loaded_shared_objects():
            base = os.path.basename(path)
            if base in self.sublibrary_sonames:
                present.append(base)
        return sorted(set(present))

    def isolation_problems(self) -> List[str]:
        """返回隔离问题清单（空 = 隔离完好）。判据全部是**绝对**的。"""
        problems: List[str] = []

        # (1) 归属自洽：被调用的符号必须落在本侧加载的文件里
        for name, rec in self.ownership.items():
            if name.startswith("_"):
                continue
            if not rec["owned_by_under_test"]:
                problems.append(
                    f"符号 {name} 实际归属 {rec['owner']!r}，不是本侧加载的文件"
                    "（被测段其实跑的是别的东西 → 差分会假绿）")

        # (2) 本侧真正执行的实现不得是官方壳
        owner = self.exec_file
        if owner and self._is_official_shell(owner):
            problems.append(
                f"本侧执行的 cuDNN 实现落在官方原件 {owner} 上"
                "（差分会变成「官方 vs 官方」→ 永远全绿 = 假绿）")

        # (3) 进程里不得混入官方壳
        for path in self.official_shell_leaks():
            problems.append(
                f"进程里出现了官方原件 {path}"
                f"（soname={os.path.basename(path)}）—— 隔离被打破："
                "官方实现与被测实现会落到同一份代码上")

        return problems

    # ── cuDNN handle ──────────────────────────────────────────────────────
    def ensure_handle(self) -> int:
        if self.handle is None:
            h = ctypes.c_void_p(0)
            self._handle_rc = self.api.cudnnCreate()(ctypes.byref(h))
            self.handle = h if self._handle_rc == 0 else None
        return self._handle_rc

    def identity(self) -> Dict[str, Any]:
        real = os.path.realpath(self.lib_path)
        return {
            "requested_path": self.lib_path,
            "real_path": real,
            "sha256": _sha256_file(real),
            "size": os.path.getsize(real) if os.path.exists(real) else None,
            "dladdr_fname": self.exec_file or real,
            "dladdr_fbase": None,
            "symbol_ownership": self.ownership,
            "exec_file": self.exec_file,
            "official_shell_leaks": self.official_shell_leaks(),
            "sublibs_present": self.sublibs_present(),
            "isolation_problems": self.isolation_problems(),
        }


# ── 用例实现 ─────────────────────────────────────────────────────────────
class Runner:
    """执行一个用例，产出检查项列表。"""

    def __init__(self, seg: Segment, cfg_by_id: Dict[str, Dict[str, Any]]) -> None:
        self.seg = seg
        self.cfg_by_id = cfg_by_id

    # ── 描述符小工具 ───────────────────────────────────────────────────────
    def _create(self, dtype: int):
        d = ctypes.c_void_p(0)
        rc = self.seg.api.cudnnBackendCreateDescriptor()(dtype, ctypes.byref(d))
        return rc, d

    def _set_i64(self, d, attr: int, vals: Sequence[int]) -> int:
        arr = (ctypes.c_int64 * len(vals))(*vals)
        return self.seg.api.cudnnBackendSetAttribute()(
            d, attr, CUDNN_TYPE_INT64, len(vals), arr)

    def _set_i32(self, d, attr: int, vals: Sequence[int]) -> int:
        arr = (ctypes.c_int32 * len(vals))(*vals)
        return self.seg.api.cudnnBackendSetAttribute()(
            d, attr, CUDNN_TYPE_INT32, len(vals), arr)

    def _set_bool(self, d, attr: int, val: bool) -> int:
        b = ctypes.c_bool(val)
        return self.seg.api.cudnnBackendSetAttribute()(
            d, attr, CUDNN_TYPE_BOOLEAN, 1, ctypes.byref(b))

    def _set_f32(self, d, attr: int, val: float) -> int:
        f = ctypes.c_float(val)
        return self.seg.api.cudnnBackendSetAttribute()(
            d, attr, CUDNN_TYPE_FLOAT, 1, ctypes.byref(f))

    def _set_desc(self, d, attr: int, desc) -> int:
        return self.seg.api.cudnnBackendSetAttribute()(
            d, attr, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, ctypes.byref(desc))

    def _get_i64(self, d, attr: int, count: int) -> Tuple[int, List[int]]:
        n = ctypes.c_int64(count)
        buf = (ctypes.c_int64 * max(1, count))()
        rc = self.seg.api.cudnnBackendGetAttribute()(
            d, attr, CUDNN_TYPE_INT64, count, ctypes.byref(n), buf)
        return rc, [int(buf[i]) for i in range(max(0, min(int(n.value), count)))]

    def _get_i32(self, d, attr: int, count: int) -> Tuple[int, List[int]]:
        n = ctypes.c_int64(count)
        buf = (ctypes.c_int32 * max(1, count))()
        rc = self.seg.api.cudnnBackendGetAttribute()(
            d, attr, CUDNN_TYPE_INT32, count, ctypes.byref(n), buf)
        return rc, [int(buf[i]) for i in range(max(0, min(int(n.value), count)))]

    # ── backend tensor 描述符 ─────────────────────────────────────────────
    def _backend_tensor(self, dims: Sequence[int], strides: Sequence[int],
                        uid: int, align: int = 16):
        rc, d = self._create(CUDNN_BACKEND_TENSOR_DESCRIPTOR)
        if rc != 0:
            return rc, None, []
        rcs = [
            self._set_i64(d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, [align]),
            self._set_i32(d, CUDNN_ATTR_TENSOR_DATA_TYPE, [CUDNN_DATA_FLOAT]),
            self._set_i64(d, CUDNN_ATTR_TENSOR_DIMENSIONS, dims),
            self._set_i64(d, CUDNN_ATTR_TENSOR_STRIDES, strides),
            self._set_i64(d, CUDNN_ATTR_TENSOR_UNIQUE_ID, [uid]),
            self._set_bool(d, CUDNN_ATTR_TENSOR_IS_VIRTUAL, False),
            self._set_bool(d, CUDNN_ATTR_TENSOR_IS_BY_VALUE, False),
        ]
        fin = self.seg.api.cudnnBackendFinalize()(d)
        return rc, d, rcs + [fin]

    # ── 经典卷积（数值用例）────────────────────────────────────────────────
    def _classic_descriptors(self, cfg: Dict[str, Any]):
        api = self.seg.api
        n, c, h, w = int(cfg["n"]), int(cfg["c"]), int(cfg["h"]), int(cfg["w"])
        k, r, s = int(cfg["k"]), int(cfg["r"]), int(cfg["s"])
        pad = int(cfg.get("pad", 0))
        stride = int(cfg.get("stride", 1))
        ho = (h + 2 * pad - r) // stride + 1
        wo = (w + 2 * pad - s) // stride + 1

        xd = ctypes.c_void_p(0)
        rc = api.cudnnCreateTensorDescriptor()(ctypes.byref(xd))
        if rc != 0:
            return rc, None
        rc = api.cudnnSetTensor4dDescriptor()(xd, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                              n, c, h, w)
        if rc != 0:
            return rc, None
        wd = ctypes.c_void_p(0)
        rc = api.cudnnCreateFilterDescriptor()(ctypes.byref(wd))
        if rc != 0:
            return rc, None
        rc = api.cudnnSetFilter4dDescriptor()(wd, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
                                              k, c, r, s)
        if rc != 0:
            return rc, None
        yd = ctypes.c_void_p(0)
        rc = api.cudnnCreateTensorDescriptor()(ctypes.byref(yd))
        if rc != 0:
            return rc, None
        rc = api.cudnnSetTensor4dDescriptor()(yd, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                              n, k, ho, wo)
        if rc != 0:
            return rc, None
        cd = ctypes.c_void_p(0)
        rc = api.cudnnCreateConvolutionDescriptor()(ctypes.byref(cd))
        if rc != 0:
            return rc, None
        rc = api.cudnnSetConvolution2dDescriptor()(cd, pad, pad, stride, stride,
                                                  1, 1, CUDNN_CROSS_CORRELATION,
                                                  CUDNN_DATA_FLOAT)
        if rc != 0:
            return rc, None
        return 0, (xd, wd, yd, cd, ho, wo)

    def conv_forward(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        """跑一次经典 API 的前向卷积，并和主机 CPU 参考实现比对。"""
        api = self.seg.api
        drv = self.seg.driver
        n, c, h, w = int(cfg["n"]), int(cfg["c"]), int(cfg["h"]), int(cfg["w"])
        k, r, s = int(cfg["k"]), int(cfg["r"]), int(cfg["s"])
        dtype = cfg.get("dtype", "fp32")

        rc, descs = self._classic_descriptors(cfg)
        if rc != 0 or descs is None:
            return {"rc": rc, "output": None, "desc_rc": rc}
        xd, wd, yd, cd, ho, wo = descs

        hrc = self.seg.ensure_handle()
        if hrc != 0:
            return {"rc": -1, "output": None, "handle_rc": hrc}

        # ── 算法列表 ───────────────────────────────────────────────────────
        nret = ctypes.c_int(0)
        perfs = (_ConvAlgoPerf * 32)()
        algo_rc = api.cudnnGetConvolutionForwardAlgorithm_v7()(
            self.seg.handle, xd, wd, cd, yd, 32, ctypes.byref(nret), perfs)
        algos = [int(perfs[i].algo) for i in range(max(0, min(int(nret.value), 32)))]

        algo = algos[0] if algos else CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM
        ws = ctypes.c_size_t(0)
        ws_rc = api.cudnnGetConvolutionForwardWorkspaceSize()(
            self.seg.handle, xd, wd, cd, yd, algo, ctypes.byref(ws))

        # ── 数据 ───────────────────────────────────────────────────────────
        x_vals = [float((i % 5) - 2) for i in range(n * c * h * w)]
        w_vals = [float((i % 3) - 1) for i in range(k * c * r * s)]
        xb = encode(x_vals, dtype)
        wb = encode(w_vals, dtype)
        nb_y = n * k * ho * wo * (len(xb) // max(1, n * c * h * w))

        dX = dW = dY = dWS = 0
        try:
            dX = drv.alloc(len(xb))
            dW = drv.alloc(len(wb))
            dY = drv.alloc(nb_y)
            if ws.value:
                dWS = drv.alloc(int(ws.value))
            drv.h2d(dX, xb)
            drv.h2d(dW, wb)
            drv.h2d(dY, b"\x00" * nb_y)

            alpha = ctypes.c_float(1.0)
            beta = ctypes.c_float(0.0)
            rc = api.cudnnConvolutionForward()(
                self.seg.handle, ctypes.byref(alpha), xd, ctypes.c_void_p(dX),
                wd, ctypes.c_void_p(dW), cd, algo,
                ctypes.c_void_p(dWS), int(ws.value), ctypes.byref(beta), yd,
                ctypes.c_void_p(dY))
            drv.sync()
            out = bytearray(nb_y)
            drv.d2h(out, dY)
            values = decode_f32(bytes(out), dtype)
        finally:
            for p in (dX, dW, dY, dWS):
                drv.free(p)

        ref = cpu_reference(cfg, x_vals, w_vals)
        diff = max((abs(a - b) for a, b in zip(values, ref)), default=0.0)
        exact = 1 if values == ref else 0
        return {
            "rc": rc,
            "handle_rc": hrc,
            "algo_rc": algo_rc,
            "algo_count": len(algos),
            "algos": algos,
            "algo": algo,
            "ws_rc": ws_rc,
            "ws_bytes": int(ws.value),
            "output": bytes(out),
            "values": values,
            "ref": ref,
            "cpu_ref_max_abs_diff": diff,
            "cpu_ref_exact": exact,
            "desc_rc": rc,
        }


def cpu_reference(cfg: Dict[str, Any], x_vals: Sequence[float],
                  w_vals: Sequence[float]) -> List[float]:
    """主机 CPU 参考实现（NCHW / cross-correlation / fp32）。

    纯 Python、确定性 —— 基线侧与被测侧算出的参考值**逐位相同**，
    所以差分真正比较的是「GPU 结果 vs 参考」这一项。
    """
    n, c, h, w = int(cfg["n"]), int(cfg["c"]), int(cfg["h"]), int(cfg["w"])
    k, r, s = int(cfg["k"]), int(cfg["r"]), int(cfg["s"])
    pad = int(cfg.get("pad", 0))
    stride = int(cfg.get("stride", 1))
    ho = (h + 2 * pad - r) // stride + 1
    wo = (w + 2 * pad - s) // stride + 1

    out: List[float] = []
    for ni in range(n):
        for ki in range(k):
            for oh in range(ho):
                for ow in range(wo):
                    acc = 0.0
                    for ci in range(c):
                        for ri in range(r):
                            for si in range(s):
                                ih = oh * stride - pad + ri
                                iw = ow * stride - pad + si
                                if ih < 0 or ih >= h or iw < 0 or iw >= w:
                                    continue
                                x = x_vals[((ni * c + ci) * h + ih) * w + iw]
                                wt = w_vals[((ki * c + ci) * r + ri) * s + si]
                                acc += x * wt
                    out.append(acc)
    return out


# ── 用例目录驱动的执行器 ─────────────────────────────────────────────────
def _case_isolation(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """隔离与符号归属检查（防假绿的核心检查项）。

    判据语义（与拓扑无关的**绝对**判据）：
      * ``own_*``              —— 被调用的符号落在本侧加载的文件里；
      * ``official_shell_leak_count`` —— 进程里混进的**官方壳**个数（必须为 0）；
      * ``sublib_present_count`` —— 进程里加载的 cuDNN 子库个数
        （子库**就是**官方原件，**应该**在进程里 → 只记录，不判 FAIL）；
      * ``isolation_problem_count`` —— 上述判据的总问题数（必须为 0）。
    """
    seg = runner.seg
    own = seg.ownership
    out: List[Tuple[str, str, Any]] = []
    out.append(err("rc", seg.ensure_handle()))
    for sym, key in (
        ("cudnnCreate", "own_cudnn_create"),
        ("cudnnBackendCreateDescriptor", "own_backend_create"),
        ("cudnnBackendSetAttribute", "own_backend_set_attr"),
        ("cudnnBackendGetAttribute", "own_backend_get_attr"),
        ("cudnnBackendExecute", "own_backend_execute"),
        ("cudnnConvolutionForward", "own_conv_forward"),
    ):
        out.append(num(key, 1 if own.get(sym, {}).get("owned_by_under_test") else 0))
    out.append(num("official_shell_leak_count", len(seg.official_shell_leaks())))
    out.append(num("sublib_present_count", len(seg.sublibs_present())))
    out.append(num("isolation_problem_count", len(seg.isolation_problems())))
    # 符号在本侧文件里的**绑定**（强 T / 弱 W）—— **只记录不判定**：
    # 官方壳导出的是 T（强），我们的产物导出的是 W（弱，转发桩）——
    # 绑定不同**不是**行为差异，实现阶段会变。
    for sym in ("cudnnCreate", "cudnnBackendCreateDescriptor", "cudnnConvolutionForward"):
        out.append(inf(f"binding_{sym}", seg.binding_of(sym)))
    return out


def _case_version(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    api = runner.seg.api
    out: List[Tuple[str, str, Any]] = [err("rc", 0)]
    out.append(num("version", api.cudnnGetVersion()()))
    out.append(num("cudart_version", api.cudnnGetCudartVersion()()))
    for name, prop in (("major", LIBPROP_MAJOR_VERSION),
                       ("minor", LIBPROP_MINOR_VERSION),
                       ("patch", LIBPROP_PATCH_LEVEL)):
        v = ctypes.c_int(-1)
        rc = api.cudnnGetProperty()(prop, ctypes.byref(v))
        out.append(err(f"prop_{name}_rc", rc))
        out.append(num(f"prop_{name}", v.value))
    # 非法属性类型（实测 → CUDNN_STATUS_BAD_PARAM）
    v = ctypes.c_int(-1)
    rc = api.cudnnGetProperty()(99, ctypes.byref(v))
    out.append(err("prop_invalid_rc", rc))
    out.append(err("graph_version_check_rc", api.cudnnGraphVersionCheck()()))
    out.append(err("ops_version_check_rc", api.cudnnOpsVersionCheck()()))
    # 错误**名字**也要一致（不只是错误码）—— 官方实测：
    #   0 → "CUDNN_STATUS_SUCCESS"；2000 → "CUDNN_STATUS_BAD_PARAM"
    for label, code in (("success", 0), ("bad_param", 2000)):
        raw = api.cudnnGetErrorString()(code)
        out.append(strv(f"err_name_{label}", (raw or b"").decode("utf-8", "replace")))
    return out


def _case_handle(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    api = runner.seg.api
    seg = runner.seg
    h = ctypes.c_void_p(0)
    rc = api.cudnnCreate()(ctypes.byref(h))
    out: List[Tuple[str, str, Any]] = [err("rc", rc)]
    out.append(num("handle_nonnull", 1 if h.value else 0))
    stream = ctypes.c_void_p(0)
    out.append(err("get_stream_rc", api.cudnnGetStream()(h, ctypes.byref(stream))))
    out.append(err("set_stream_rc", api.cudnnSetStream()(h, stream)))
    out.append(err("destroy_rc", api.cudnnDestroy()(h)))
    return out


def _case_handle_null(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """空句柄路径。

    ⚠️ **反直觉的官方实测行为**：
      · ``cudnnCreate(NULL)``  → ``CUDNN_STATUS_BAD_PARAM(2000)``；
      · ``cudnnDestroy(NULL)`` → **SUCCESS(0)**（不是报错！）。
    """
    api = runner.seg.api
    out: List[Tuple[str, str, Any]] = []
    out.append(err("rc", api.cudnnCreate()(None)))
    out.append(err("destroy_null_rc", api.cudnnDestroy()(None)))
    h = ctypes.c_void_p(0)
    rc = api.cudnnCreate()(ctypes.byref(h))
    out.append(err("create_rc", rc))
    out.append(err("destroy_rc", api.cudnnDestroy()(h)))
    return out


def _case_desc_create_types(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """各类型描述符的 CreateDescriptor / DestroyDescriptor 返回码。

    ⚠️ **反直觉的官方实测行为**：**非法**描述符类型返回
    ``CUDNN_STATUS_ALLOC_FAILED(4003)``（内部错误），**不是**
    ``BAD_PARAM(2000)``，也不是 ``BAD_PARAM_DESCRIPTOR_TYPE(2012)``。
    """
    r = runner
    out: List[Tuple[str, str, Any]] = []
    out.append(err("rc", 0))
    for name, dtype in (
        ("pointwise", CUDNN_BACKEND_POINTWISE_DESCRIPTOR),
        ("conv", CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR),
        ("engine", CUDNN_BACKEND_ENGINE_DESCRIPTOR),
        ("enginectg", CUDNN_BACKEND_ENGINECFG_DESCRIPTOR),
        ("heur", CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR),
        ("plan", CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR),
        ("intermediate", CUDNN_BACKEND_INTERMEDIATE_INFO_DESCRIPTOR),
        ("op_conv_fwd", CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR),
        ("opgraph", CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR),
        ("variant_pack", CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR),
        ("tensor", CUDNN_BACKEND_TENSOR_DESCRIPTOR),
    ):
        rc, d = r._create(dtype)
        out.append(err(f"create_{name}_rc", rc))
        if d.value:
            r.seg.api.cudnnBackendDestroyDescriptor()(d)
    rc_bad, d_bad = r._create(9999)
    out.append(err("create_invalid_type_rc", rc_bad))
    out.append(num("create_invalid_type_desc_null", 1 if not d_bad.value else 0))
    rc_neg, d_neg = r._create(-1)
    out.append(err("create_invalid_neg_type_rc", rc_neg))
    out.append(num("create_invalid_neg_type_desc_null", 1 if not d_neg.value else 0))
    return out


def _case_desc_tensor_attrs(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """tensor 描述符：Set → Get → Finalize → Destroy 的往返。"""
    r = runner
    api = r.seg.api
    out: List[Tuple[str, str, Any]] = []
    dims = [1, 2, 3, 4]
    strides = [24, 12, 4, 1]
    rc, d = r._create(CUDNN_BACKEND_TENSOR_DESCRIPTOR)
    out.append(err("rc", rc))
    if not d.value:
        return out
    out.append(err("set_align_rc", r._set_i64(d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, [16])))
    out.append(err("set_dtype_rc", r._set_i32(d, CUDNN_ATTR_TENSOR_DATA_TYPE,
                                              [CUDNN_DATA_FLOAT])))
    out.append(err("set_dims_rc", r._set_i64(d, CUDNN_ATTR_TENSOR_DIMENSIONS, dims)))
    out.append(err("set_strides_rc", r._set_i64(d, CUDNN_ATTR_TENSOR_STRIDES, strides)))
    out.append(err("set_uid_rc", r._set_i64(d, CUDNN_ATTR_TENSOR_UNIQUE_ID, [7])))
    out.append(err("set_virtual_rc", r._set_bool(d, CUDNN_ATTR_TENSOR_IS_VIRTUAL, False)))
    out.append(err("set_byvalue_rc", r._set_bool(d, CUDNN_ATTR_TENSOR_IS_BY_VALUE, False)))
    out.append(err("finalize_rc", api.cudnnBackendFinalize()(d)))

    rc, got = r._get_i32(d, CUDNN_ATTR_TENSOR_DATA_TYPE, 1)
    out.append(err("get_dtype_rc", rc))
    out.append(num("get_dtype", got[0] if got else -1))
    rc, got = r._get_i64(d, CUDNN_ATTR_TENSOR_DIMENSIONS, 4)
    out.append(err("get_dims_rc", rc))
    out.append(num("get_dims_match", 1 if got == dims else 0))
    rc, got = r._get_i64(d, CUDNN_ATTR_TENSOR_STRIDES, 4)
    out.append(err("get_strides_rc", rc))
    out.append(num("get_strides_match", 1 if got == strides else 0))
    rc, got = r._get_i64(d, CUDNN_ATTR_TENSOR_UNIQUE_ID, 1)
    out.append(err("get_uid_rc", rc))
    out.append(num("get_uid", got[0] if got else -1))
    rc, got = r._get_i64(d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, 1)
    out.append(err("get_align_rc", rc))
    out.append(num("get_align", got[0] if got else -1))
    out.append(err("destroy_rc", api.cudnnBackendDestroyDescriptor()(d)))
    return out


def _case_desc_conv_attrs(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """convolution 描述符的属性往返。"""
    r = runner
    api = r.seg.api
    out: List[Tuple[str, str, Any]] = []
    rc, d = r._create(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR)
    out.append(err("rc", rc))
    if not d.value:
        return out
    out.append(err("set_comp_rc", r._set_i32(d, CUDNN_ATTR_CONVOLUTION_COMP_TYPE,
                                            [CUDNN_DATA_FLOAT])))
    mode = ctypes.c_int32(CUDNN_CROSS_CORRELATION)
    out.append(err("set_mode_rc", r.seg.api.cudnnBackendSetAttribute()(
        d, CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, 1,
        ctypes.byref(mode))))
    out.append(err("set_spd_rc", r._set_i64(d, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, [2])))
    out.append(err("set_dil_rc", r._set_i64(d, CUDNN_ATTR_CONVOLUTION_DILATIONS, [1, 1])))
    out.append(err("set_stride_rc", r._set_i64(d, CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES,
                                               [1, 1])))
    out.append(err("set_pre_rc", r._set_i64(d, CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, [0, 0])))
    out.append(err("set_post_rc", r._set_i64(d, CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, [0, 0])))
    out.append(err("finalize_rc", api.cudnnBackendFinalize()(d)))
    rc, got = r._get_i32(d, CUDNN_ATTR_CONVOLUTION_COMP_TYPE, 1)
    out.append(err("get_comp_rc", rc))
    out.append(num("get_comp", got[0] if got else -1))
    rc, got = r._get_i64(d, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, 1)
    out.append(err("get_spd_rc", rc))
    out.append(num("get_spd", got[0] if got else -1))
    out.append(err("destroy_rc", api.cudnnBackendDestroyDescriptor()(d)))
    return out


def _case_err_set_attr(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """SetAttribute 的错误路径（实测返回码）。"""
    r = runner
    api = r.seg.api
    out: List[Tuple[str, str, Any]] = []
    rc, d = r._create(CUDNN_BACKEND_TENSOR_DESCRIPTOR)
    out.append(err("rc", rc))
    if not d.value:
        return out
    i64 = ctypes.c_int64(16)
    out.append(err("null_desc_rc", api.cudnnBackendSetAttribute()(
        None, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, ctypes.byref(i64))))
    out.append(err("bad_attr_id_rc", api.cudnnBackendSetAttribute()(
        d, 999999, CUDNN_TYPE_INT64, 1, ctypes.byref(i64))))
    out.append(err("bad_attr_type_rc", api.cudnnBackendSetAttribute()(
        d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, 99, 1, ctypes.byref(i64))))
    out.append(err("null_value_rc", api.cudnnBackendSetAttribute()(
        d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, None)))
    out.append(err("zero_count_rc", api.cudnnBackendSetAttribute()(
        d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 0, ctypes.byref(i64))))
    out.append(err("count_mismatch_rc", api.cudnnBackendSetAttribute()(
        d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 2, ctypes.byref(i64))))
    out.append(err("destroy_rc", api.cudnnBackendDestroyDescriptor()(d)))
    return out


def _case_err_get_attr(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """GetAttribute 的错误路径：未 finalize 的描述符。

    ⚠️ **实测**：未 finalize 就 GetAttribute → ``NOT_INITIALIZED(1001)``。
    """
    r = runner
    api = r.seg.api
    out: List[Tuple[str, str, Any]] = []
    rc, d = r._create(CUDNN_BACKEND_TENSOR_DESCRIPTOR)
    out.append(err("rc", rc))
    if not d.value:
        return out
    r._set_i64(d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, [16])
    n = ctypes.c_int64(1)
    buf = ctypes.c_int32(0)
    out.append(err("get_not_finalized_rc", api.cudnnBackendGetAttribute()(
        d, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_INT32, 1, ctypes.byref(n),
        ctypes.byref(buf))))
    out.append(err("destroy_rc", api.cudnnBackendDestroyDescriptor()(d)))
    return out


def _case_err_finalize(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """Finalize 的错误路径。

    ⚠️ **官方实测（cuDNN 9.24）——「空的」描述符 Finalize 的返回码**：

    ============================  ==========================
    描述符类型                     Finalize(空描述符) 的结果
    ============================  ==========================
    POINTWISE (0)                 SUCCESS(0)
    VARIANT_PACK (16)             SUCCESS(0)
    CONVOLUTION (1)               BAD_PARAM(2000)
    TENSOR (17)                   BAD_PARAM(2000)
    OPERATION_CONV_FWD (10)       BAD_PARAM(2000)
    OPERATIONGRAPH (15)           BAD_PARAM(2000)
    ENGINEHEUR (4)                BAD_PARAM(2000)
    ENGINE (2)                    BAD_PARAM_NULL_POINTER(2002)
    Finalize(NULL)                BAD_PARAM_NULL_POINTER(2002)
    **ENGINECFG (3)**             **段错误（SIGSEGV）**
    **EXECUTION_PLAN (5)**        **段错误（SIGSEGV）**
    ============================  ==========================

    → 后两种**不能**进差分用例：官方会**直接段错误**，整个进程挂掉，
    后面的用例全跑不了（同 cuBLAS 探针 §14.6 记的「官方在 NULL 描述符上
    段错误」是同一类问题）。这里只覆盖**不会崩**的那几种。
    """
    r = runner
    api = r.seg.api
    out: List[Tuple[str, str, Any]] = []
    out.append(err("rc", 0))
    for label, dtype in (
        ("pointwise", CUDNN_BACKEND_POINTWISE_DESCRIPTOR),
        ("variant_pack", CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR),
        ("conv", CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR),
        ("tensor", CUDNN_BACKEND_TENSOR_DESCRIPTOR),
        ("op_conv_fwd", CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR),
        ("opgraph", CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR),
        ("heur", CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR),
        ("engine", CUDNN_BACKEND_ENGINE_DESCRIPTOR),
    ):
        rc, d = r._create(dtype)
        out.append(err(f"create_{label}_rc", rc))
        if d.value:
            out.append(err(f"finalize_{label}_rc", api.cudnnBackendFinalize()(d)))
            out.append(err(f"destroy_{label}_rc", api.cudnnBackendDestroyDescriptor()(d)))
    out.append(err("finalize_null_rc", api.cudnnBackendFinalize()(None)))
    return out


def _case_err_destroy_null(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """DestroyDescriptor(NULL)。⚠️ 实测 → ``BAD_PARAM_NULL_POINTER(2002)``。"""
    api = runner.seg.api
    return [err("rc", api.cudnnBackendDestroyDescriptor()(None))]


def _case_num_conv(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """最小卷积的数值差分（GPU vs 主机 CPU 参考）。"""
    cfg = runner.cfg_by_id[spec["config"]]
    g = runner.conv_forward(cfg)
    out: List[Tuple[str, str, Any]] = [err("rc", g["rc"])]
    out.append(err("algo_rc", g.get("algo_rc", -1)))
    out.append(err("ws_rc", g.get("ws_rc", -1)))
    out.append(num("algo_count", g.get("algo_count", 0)))
    out.append(num("algo", g.get("algo", -1)))
    out.append(num("ws_bytes", g.get("ws_bytes", 0)))
    out.append(num("cpu_ref_max_abs_diff", g.get("cpu_ref_max_abs_diff", 0.0)))
    out.append(num("cpu_ref_exact", g.get("cpu_ref_exact", 0)))
    if g.get("output") is None:
        out.append(inf("output", None))
        for nm in ("out_sum", "out_mean", "out_max_abs", "out_l2"):
            out.append(num(nm, 0.0))
        return out
    st = _stat(g["values"])
    out.append(num("out_sum", st["sum"]))
    out.append(num("out_mean", st["mean"]))
    out.append(num("out_max_abs", st["max_abs"]))
    out.append(num("out_l2", st["l2"]))
    # 输出缓冲的 sha256 **只记录不判定**（计算结果不走 bitwise —— AGENTS.md §7.3）
    out.append(inf("output", {"sha256": hashlib.sha256(g["output"]).hexdigest(),
                               "len": len(g["output"])}))
    return out


def _case_num_backend_graph(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """backend graph 路线：把 conv 图搭起来并查询 heuristics。

    ⚠️ **本环境实测**：官方 cuDNN 9.24 在 RTX 4070 Laptop（sm_89）上
    **返回 0 个可用 engine config**（cuDNN 日志：
    ``No viable engine configs among (N) heuristics result(s)``），
    所以 ``cudnnBackendExecute`` 这条路在本机**跑不到**。
    本用例因此**记录**「图能不能搭起来 + heuristics 返回几个」，
    这本身就是 M3 要对齐的行为（我们自己实现时不能与官方不一致）。
    """
    cfg = runner.cfg_by_id[spec["config"]]
    r = runner
    api = r.seg.api
    n, c, h, w = int(cfg["n"]), int(cfg["c"]), int(cfg["h"]), int(cfg["w"])
    k, rr, s = int(cfg["k"]), int(cfg["r"]), int(cfg["s"])
    pad = int(cfg.get("pad", 0))
    stride = int(cfg.get("stride", 1))
    ho = (h + 2 * pad - rr) // stride + 1
    wo = (w + 2 * pad - s) // stride + 1

    out: List[Tuple[str, str, Any]] = []
    descs = []
    rcx, X, rcs_x = r._backend_tensor([n, c, h, w], [c * h * w, h * w, w, 1], 1)
    descs.append(X)
    rcw, W, rcs_w = r._backend_tensor([k, c, rr, s], [c * rr * s, rr * s, s, 1], 2)
    descs.append(W)
    rcy, Y, rcs_y = r._backend_tensor([n, k, ho, wo], [k * ho * wo, ho * wo, wo, 1], 3)
    descs.append(Y)
    out.append(err("rc", 0))
    out.append(err("tensor_x_rc", rcx))
    out.append(err("tensor_w_rc", rcw))
    out.append(err("tensor_y_rc", rcy))
    out.append(num("tensor_x_attrs_ok", 1 if all(x == 0 for x in rcs_x) else 0))
    out.append(num("tensor_w_attrs_ok", 1 if all(x == 0 for x in rcs_w) else 0))
    out.append(num("tensor_y_attrs_ok", 1 if all(x == 0 for x in rcs_y) else 0))

    rc, cd = r._create(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR)
    descs.append(cd)
    out.append(err("conv_rc", rc))
    if cd.value:
        out.append(err("conv_comp_rc", r._set_i32(cd, CUDNN_ATTR_CONVOLUTION_COMP_TYPE,
                                                   [CUDNN_DATA_FLOAT])))
        mode = ctypes.c_int32(CUDNN_CROSS_CORRELATION)
        out.append(err("conv_mode_rc", api.cudnnBackendSetAttribute()(
            cd, CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, 1,
            ctypes.byref(mode))))
        out.append(err("conv_spd_rc", r._set_i64(cd, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, [2])))
        out.append(err("conv_dil_rc", r._set_i64(cd, CUDNN_ATTR_CONVOLUTION_DILATIONS, [1, 1])))
        out.append(err("conv_stride_rc", r._set_i64(cd, CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES,
                                                    [1, 1])))
        out.append(err("conv_pre_rc", r._set_i64(cd, CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS,
                                                 [pad, pad])))
        out.append(err("conv_post_rc", r._set_i64(cd, CUDNN_ATTR_CONVOLUTION_POST_PADDINGS,
                                                  [pad, pad])))
        out.append(err("conv_finalize_rc", api.cudnnBackendFinalize()(cd)))

    rc, op = r._create(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR)
    descs.append(op)
    out.append(err("op_rc", rc))
    if op.value:
        out.append(err("op_alpha_rc", r._set_f32(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA,
                                                 1.0)))
        out.append(err("op_beta_rc", r._set_f32(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA,
                                                0.0)))
        out.append(err("op_convdesc_rc", r._set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC,
                                                     cd)))
        out.append(err("op_w_rc", r._set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W, W)))
        out.append(err("op_x_rc", r._set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, X)))
        out.append(err("op_y_rc", r._set_desc(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, Y)))
        out.append(err("op_finalize_rc", api.cudnnBackendFinalize()(op)))

    hrc = r.seg.ensure_handle()
    out.append(err("handle_rc", hrc))
    rc, og = r._create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR)
    descs.append(og)
    out.append(err("opgraph_rc", rc))
    if og.value and op.value:
        ops = (ctypes.c_void_p * 1)(op)
        out.append(err("opgraph_ops_rc", api.cudnnBackendSetAttribute()(
            og, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, ops)))
        out.append(err("opgraph_handle_rc", api.cudnnBackendSetAttribute()(
            og, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1,
            ctypes.byref(r.seg.handle))))
        out.append(err("opgraph_finalize_rc", api.cudnnBackendFinalize()(og)))

    rc, heur = r._create(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR)
    descs.append(heur)
    out.append(err("heur_rc", rc))
    engine_count = 0
    if heur.value and og.value:
        hm = ctypes.c_int32(CUDNN_HEUR_MODE_A)
        out.append(err("heur_mode_rc", api.cudnnBackendSetAttribute()(
            heur, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, 1, ctypes.byref(hm))))
        out.append(err("heur_og_rc", r._set_desc(heur, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, og)))
        out.append(err("heur_finalize_rc", api.cudnnBackendFinalize()(heur)))
        n = ctypes.c_int64(64)
        buf = (ctypes.c_void_p * 64)()
        grc = api.cudnnBackendGetAttribute()(
            heur, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 64,
            ctypes.byref(n), ctypes.pointer(buf))
        out.append(err("heur_results_rc", grc))
        engine_count = int(n.value)
        out.append(num("engine_count", engine_count))
        # 官方在拿到的 engine config 上会做「support check」；本机实测 0 个通过。
        for i in range(engine_count):
            if buf[i]:
                api.cudnnBackendDestroyDescriptor()(buf[i])
    else:
        out.append(err("heur_results_rc", -1))
        out.append(num("engine_count", 0))

    for d in descs:
        if d and d.value:
            api.cudnnBackendDestroyDescriptor()(d)
    return out


# ── SA-0072 · 夯实已实现的 CUDA-X（cuDNN T 符号）───────────────────────────
#
# 针对 nm 实测的 cuDNN T 符号补差分背书：cudnnBackendSetAttribute /
# cudnnBackendDestroyDescriptor / cudnnBackendExecute。错误码全部来自 SA-0072
# 官方 survey（独立子进程，确认官方不段错误）。读 src 确认：我们的 SetAttribute /
# DestroyDescriptor 是转发壳（ADR-005），Execute 重建失败即原样转发官方
# （cudnn_backend_execute.cc ForwardToOfficial）→ 错误路径不崩、返回官方码。

def _case_err_set_attr_invalid_combo(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cudnnBackendSetAttribute 错误路径补充（SA-0072 survey）：两个同时非法 + 错属性族。

    · NULL desc + 非法 attr(999999) → 2002（BAD_PARAM_NULL_POINTER，NULL 检查优先）
    · tensor desc 上设 CONV 属性(100) → 2000（BAD_PARAM，属性不属于该描述符类型）
    既有 err.set_attr 覆盖了 null_desc / bad_attr 单独情形，本用例补「同时非法」与
    「错属性族」两类组合。
    """
    r = runner
    api = r.seg.api
    rc, d = r._create(CUDNN_BACKEND_TENSOR_DESCRIPTOR)
    out: List[Tuple[str, str, Any]] = [err("rc", rc)]
    if not d.value:
        return out
    i64 = ctypes.c_int64(16)
    i32 = ctypes.c_int32(CUDNN_DATA_FLOAT)
    out.append(err("null_desc_bad_attr_rc", api.cudnnBackendSetAttribute()(
        None, 999999, CUDNN_TYPE_INT64, 1, ctypes.byref(i64))))
    out.append(err("wrong_family_rc", api.cudnnBackendSetAttribute()(
        d, CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_INT32, 1, ctypes.byref(i32))))
    out.append(err("destroy_rc", api.cudnnBackendDestroyDescriptor()(d)))
    return out


def _case_err_execute_paths(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cudnnBackendExecute 错误路径（SA-0072 survey）——Execute 的首批差分覆盖。

    · Execute(NULL, NULL, NULL) → 2000（BAD_PARAM）
    · Execute(H, NULL, NULL)    → 2000
    我们的 Execute：plan=NULL → 重建失败 → 原样转发官方 → 返回官方码 → 不崩。

    ⚠️ 成功路径在本机**不可达**（heuristics 返回 0 个可用 engine，README §18.5
       已知限制 #19）→ 这里只测错误路径。基于 opgraph 的错误路径
       （Execute(H,og,NULL)→2000、Execute(H,og,空variant_pack)→2004）需要完整
       opgraph 夹具，记为已知限制（见交付说明），不在本用例内。
    """
    r = runner
    api = r.seg.api
    hrc = r.seg.ensure_handle()
    out: List[Tuple[str, str, Any]] = [err("rc", hrc)]
    if hrc != 0:
        return out
    out.append(err("all_null_rc", api.cudnnBackendExecute()(None, None, None)))
    out.append(err("null_graph_rc", api.cudnnBackendExecute()(r.seg.handle, None, None)))
    return out


def _case_life_backend_destroy_valid(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cudnnBackendDestroyDescriptor 成功路径：多类型有效描述符 创建→销毁（SA-0072 survey）。

    官方实测：conv/tensor/op_conv_fwd/opgraph/variant_pack/pointwise/heur 七类
    create→0、destroy→0。desc.create_types 虽也创建+销毁这些类型，但**没断言
    destroy 返回码**；本用例专门断言 destroy_rc=0（夯实 T 符号 DestroyDescriptor
    的有效路径）。

    ⚠️ **双重销毁**（同一描述符 destroy 两次）官方会**段错误**（SA-0072 survey 实测
       SIGSEGV）→ 按 §19.3 **不进**差分用例。
    """
    r = runner
    api = r.seg.api
    out: List[Tuple[str, str, Any]] = [err("rc", 0)]
    for label, dtype in (
        ("conv", CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR),
        ("tensor", CUDNN_BACKEND_TENSOR_DESCRIPTOR),
        ("op_conv_fwd", CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR),
        ("opgraph", CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR),
        ("variant_pack", CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR),
        ("pointwise", CUDNN_BACKEND_POINTWISE_DESCRIPTOR),
        ("heur", CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR),
    ):
        rc, d = r._create(dtype)
        out.append(err(f"create_{label}_rc", rc))
        drc = api.cudnnBackendDestroyDescriptor()(d) if d.value else -1
        out.append(err(f"destroy_{label}_rc", drc))
    return out


CASE_IMPLS = {
    "iso.symbol_ownership": _case_isolation,
    "iso.version": _case_version,
    "life.handle": _case_handle,
    "life.handle_null": _case_handle_null,
    "desc.create_types": _case_desc_create_types,
    "desc.tensor_attrs": _case_desc_tensor_attrs,
    "desc.conv_attrs": _case_desc_conv_attrs,
    "err.set_attr": _case_err_set_attr,
    "err.get_attr": _case_err_get_attr,
    "err.finalize": _case_err_finalize,
    "err.destroy_null": _case_err_destroy_null,
    "num.conv_forward": _case_num_conv,
    "num.backend_graph": _case_num_backend_graph,
    # SA-0072 · 夯实已实现的 CUDA-X（cuDNN T 符号）
    "err.set_attr_invalid_combo": _case_err_set_attr_invalid_combo,
    "err.execute_paths": _case_err_execute_paths,
    "life.backend_destroy_valid": _case_life_backend_destroy_valid,
}


# ── 探针运行 ─────────────────────────────────────────────────────────────
def run_probe(lib_path: str, catalogue: Dict[str, Any],
              isolation_mode: str = "strict",
              official_sonames: Optional[Sequence[str]] = None,
              official_files: Optional[Sequence[str]] = None,
              sublibrary_sonames: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """加载库并执行目录里的全部用例，返回结果文档。"""
    seg = Segment(lib_path, isolation_mode, official_sonames, official_files,
                  sublibrary_sonames)
    problems = seg.isolation_problems()
    if problems and isolation_mode == "strict":
        raise IsolationError(
            "隔离失效（P0）——差分结果会是假绿，拒绝产出结果：\n  - "
            + "\n  - ".join(problems))
    if problems:
        seg.warnings.extend(problems)

    cfg_by_id = {c["id"]: c for c in catalogue.get("configs", [])}
    runner = Runner(seg, cfg_by_id)

    cases_out: List[Dict[str, Any]] = []
    for spec in catalogue["cases"]:
        cid = spec["id"]
        impl = CASE_IMPLS.get(spec.get("impl", cid))
        record: Dict[str, Any] = {
            "id": cid,
            "library": spec.get("library", catalogue.get("library")),
            "symbol": spec["symbol"],
            "title": spec.get("title", cid),
            "expect": spec.get("expect", "success"),
            "expect_error_code": spec.get("expect_error_code"),
            "tags": spec.get("tags", []),
            "status": "ok",
            "error": None,
            "checks": {},
        }
        if impl is None:
            record["status"] = "error"
            record["error"] = f"探针没有实现该用例：{cid}"
            cases_out.append(record)
            continue
        print(f"[probe] 跑用例 {cid}", file=sys.stderr, flush=True)
        try:
            results = impl(runner, spec)
        except MissingSymbol as exc:
            record["status"] = "error"
            record["error"] = str(exc)
            cases_out.append(record)
            continue
        except Exception as exc:  # noqa: BLE001 - 用例异常必须留证据
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["traceback"] = traceback.format_exc()
            cases_out.append(record)
            continue
        for name, kind, value in results:
            record["checks"][name] = {"kind": kind, "value": value}
        cases_out.append(record)

    # ── 复查（转发层是懒加载，官方原件可能这时才被拉进进程）──────────────
    late_problems = seg.isolation_problems()
    if late_problems and isolation_mode == "strict":
        raise IsolationError(
            "隔离失效（P0·复查）——差分结果会是假绿，拒绝产出结果：\n  - "
            + "\n  - ".join(late_problems))
    if late_problems:
        seg.warnings.extend(late_problems)

    _refresh_isolation_case(cases_out, runner, catalogue)

    return {
        "schema": "opencuda/differential-probe/v1",
        "library_under_test": seg.identity(),
        "catalogue_version": catalogue.get("version"),
        "warnings": seg.warnings,
        "cases": cases_out,
    }


def _refresh_isolation_case(cases_out: List[Dict[str, Any]], runner: "Runner",
                             catalogue: Dict[str, Any]) -> None:
    """用**最终**的隔离状态重算 ``iso.symbol_ownership`` 的检查项。"""
    for spec in catalogue.get("cases", []):
        if spec.get("impl", spec.get("id")) != "iso.symbol_ownership":
            continue
        cid = spec["id"]
        try:
            results = _case_isolation(runner, spec)
        except Exception:  # noqa: BLE001 - 刷新失败不该毁掉整轮结果
            return
        for record in cases_out:
            if record.get("id") != cid:
                continue
            for name, kind, value in results:
                record.setdefault("checks", {})[name] = {"kind": kind, "value": value}
            return


# ── 隔离（复制 + 改 DT_SONAME + 子库符号链接）───────────────────────────
def _prepare_isolated(src: str, dst: str, new_soname: str,
                      sublib_dir: Optional[str] = None,
                      sublib_sonames: Sequence[str] = CUDNN_SUBLIBRARY_SONAMES,
                      patch_soname: bool = True) -> Dict[str, Any]:
    """复制一份「壳」到隔离目录，并把 9 个子库符号链接进去。

    ⚠️ **子库链接是必须的**：壳在运行时按 ``$ORIGIN`` dlopen 子库
    （查找顺序 ``libcudnn_graph.so.9.24.0 → .so.9.24 → .so.9``），
    找不到就 **abort()**（实测，ADR-001 §5.2）。
    → 改名副本的 ``$ORIGIN`` 指向隔离目录 → 必须把子库链接进去。

    ⚠️ **子库本身不改名、不替换** —— 它们是官方原件的一部分，
    壳的算子就在里面；隔离判据也只针对「壳」（见 :meth:`Segment.official_shell_leaks`）。
    """
    info: Dict[str, Any] = {}
    if patch_soname:
        info = dict(elf_soname.patch_copy(src, dst, new_soname))
    else:
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o755)
        info = {"src": os.path.abspath(src), "dst": os.path.abspath(dst),
                "old_soname": elf_soname.read_soname(src), "new_soname": None}

    linked: List[str] = []
    if sublib_dir:
        for soname in sublib_sonames:
            real = os.path.join(sublib_dir, soname)
            if not os.path.exists(real):
                continue
            link = os.path.join(os.path.dirname(dst), soname)
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(real, link)
            linked.append(soname)
    info["sublibs_linked"] = linked
    return info


# ── 反证用故障注入 ───────────────────────────────────────────────────────
# 这些开关**只**用于「证明检查仍有分辨力」：故意把机制弄坏，
# 检查必须照样判 FAIL。生产路径永远是 --fault-inject none。
#   none                    正常
#   shared-soname           被测侧副本沿用**基线侧**的 soname
#                           → glibc 按 soname 去重 → 被测段其实还是基线段
#                           → 差分永远全绿（假绿）→ 隔离判据必须判 FAIL
#   leaked-original-shell   被测侧**直接加载官方原件**（按官方原名）
#                           → 官方原件混进进程 → 隔离判据必须判 FAIL
#   corrupt-subject-result  被测侧跑完后**故意改掉一个结果**（out_sum += 1）
#                           → 证明「差分能报红」，不是橡皮图章
FAULT_INJECT_CHOICES = ("none", "shared-soname", "leaked-original-shell",
                        "corrupt-subject-result")

# 被测侧的「身份」—— 决定「产物放错」这条防线要不要开火。
SUBJECT_KIND_CHOICES = ("auto", "opencuda", "official_copy")


def _subject_identity(baseline_lib: str, subject_lib: str) -> Dict[str, Any]:
    """被测侧**源文件**是不是就是官方原件（逐字节相同）。"""
    hits: List[Dict[str, Any]] = []
    if baseline_lib and subject_lib:
        if _same_inode(baseline_lib, subject_lib):
            hits.append({"lib": CUDNN_SHELL_SONAME, "official": baseline_lib,
                         "subject": subject_lib, "how": "inode"})
        elif _files_identical(baseline_lib, subject_lib):
            hits.append({"lib": CUDNN_SHELL_SONAME, "official": baseline_lib,
                         "subject": subject_lib, "how": "sha256"})
    return {"is_official_copy": bool(hits), "hits": hits}


def _corrupt_subject_result(doc: Dict[str, Any]) -> Optional[str]:
    """故意改掉被测侧的一个结果 —— 用来证明「差分能报红」。

    改的是 ``num.conv_forward`` 的 ``out_sum``（数值项），
    比较器必须立刻判 FAIL —— 否则这套差分就是**橡皮图章**。
    """
    for case in doc.get("cases", []):
        if case.get("id") != "num.conv_forward":
            continue
        chk = (case.get("checks") or {}).get("out_sum")
        if not chk:
            continue
        old = chk.get("value")
        chk["value"] = float(old) + 1.0
        return f"num.conv_forward.out_sum: {old} -> {chk['value']}"
    return None


def cmd_two_segment(args: argparse.Namespace) -> int:
    with open(args.cases, "r", encoding="utf-8") as fh:
        catalogue = json.load(fh)

    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    # ── CUDA Runtime 必须先在进程里 ──────────────────────────────────────
    # 实测（cuDNN 9.24 / sm_89）：进程里**没有** libcudart.so.13 时，
    # cuDNN 的 engine 全部 isSupported()==false → heuristics 返回 0 个
    # 可用 engine config（cuDNN 日志：“No viable engine configs among (N)”）。
    # → 显式把官方 CUDA Runtime 装进进程（RTLD_GLOBAL，让 cuDNN 的
    #   dlopen("libcudart.so.13") 命中同一份）。
    cudart_path = getattr(args, "cudart_lib", None)
    if cudart_path:
        try:
            ctypes.CDLL(cudart_path, mode=os.RTLD_NOW | os.RTLD_GLOBAL)
        except OSError as exc:
            print(f"[probe] 无法加载 CUDA Runtime {cudart_path}: {exc}", file=sys.stderr)
            print("[probe] → cuDNN 的 engine 会全部不可用（heuristics 返回 0 个）",
                  file=sys.stderr)
            return 2
        print(f"[probe] CUDA Runtime 已加载：{cudart_path}")

    fault = getattr(args, "fault_inject", "none") or "none"
    if fault not in FAULT_INJECT_CHOICES:
        print(f"[probe] 未知的故障注入模式：{fault}", file=sys.stderr)
        return 2

    iso: Dict[str, Any] = {"mode": "two-segment", "segments": {}, "fault_inject": fault}

    # ── 「产物放错」防线（SA-0018）───────────────────────────────────────
    subject_kind = getattr(args, "subject_kind", "auto") or "auto"
    if subject_kind not in SUBJECT_KIND_CHOICES:
        print(f"[probe] 未知的 subject-kind：{subject_kind}", file=sys.stderr)
        return 2
    identity = _subject_identity(args.baseline_lib, args.subject_lib)
    iso["subject_kind"] = subject_kind
    iso["subject_is_official_copy"] = identity["is_official_copy"]
    iso["subject_identity_hits"] = identity["hits"]

    if identity["is_official_copy"]:
        detail = "；".join(
            f"{h['lib']}（{h['how']} 相同：{h['subject']}）" for h in identity["hits"])
        if subject_kind == "opencuda":
            print("", file=sys.stderr)
            print("!! P0：被测侧其实就是官方代码 —— 差分必然全绿（假绿），拒绝产出",
                  file=sys.stderr)
            print(f"[probe] {detail}", file=sys.stderr)
            print("[probe] 被测侧声明为 opencuda（= 本实现产物），"
                  "但它与官方原件逐字节相同", file=sys.stderr)
            print("[probe] → 产物目录里放的是官方库？或产物被官方原件顶替？"
                  "（检查产物目录 $OPENCUDA_IMPL_LIB_DIR）", file=sys.stderr)
            iso["error"] = "被测侧其实就是官方代码"
            iso["mode"] = "failed"
            _write_json(os.path.join(args.out_dir, "isolation.json"), iso)
            return 5
        if subject_kind == "official_copy":
            print("[probe] 本次是**流水线自检**：被测侧是官方库的副本 —— "
                  "差分必然全绿，**不代表实现正确**", file=sys.stderr)
        else:
            print("[probe] 被测侧与官方原件**逐字节相同**（未声明 subject_kind，"
                  "故不判 FAIL）—— 差分必然全绿，**不代表实现正确**", file=sys.stderr)
    elif subject_kind == "official_copy":
        print("[probe] 声明 subject_kind=official_copy，但被测侧与官方原件不同"
              "（自检模式通常应是官方副本）", file=sys.stderr)

    try:
        base_dir = os.path.join(args.work_dir, "isolated", "base")
        subj_dir = os.path.join(args.work_dir, "isolated", "subj")
        os.makedirs(base_dir, exist_ok=True)
        os.makedirs(subj_dir, exist_ok=True)
        base_shell = os.path.join(base_dir, "oc_cudnn_base")
        subj_shell = os.path.join(subj_dir, "oc_cudnn_subj")

        # 故障注入「shared-soname」：被测侧副本沿用**基线侧**的 soname →
        # glibc 按 soname 去重 → 被测段其实还是基线段 → 差分永远全绿（假绿）。
        if fault == "shared-soname":
            base_soname = "oc_cudnn_base"
            subj_soname = "oc_cudnn_base"
        else:
            base_soname = "oc_cudnn_base"
            subj_soname = "oc_cudnn_subj"

        # 被测侧若就是本实现产物（soname 必须是 libcudnn.so.9），**不能**改 soname。
        subj_is_product = getattr(args, "subject_is_product", False)
        iso["segments"]["baseline"] = _prepare_isolated(
            args.baseline_lib, base_shell, base_soname,
            sublib_dir=args.sublib_dir, sublib_sonames=args.sublib_sonames)
        iso["segments"]["subject"] = _prepare_isolated(
            args.subject_lib, subj_shell, subj_soname,
            sublib_dir=args.sublib_dir, sublib_sonames=args.sublib_sonames,
            patch_soname=not subj_is_product)
    except elf_soname.ElfError as exc:
        print(f"[probe] 隔离失败：{exc}", file=sys.stderr)
        iso["error"] = str(exc)
        iso["mode"] = "failed"
        _write_json(os.path.join(args.out_dir, "isolation.json"), iso)
        return 5

    # 故障注入「leaked-original-shell」：**直接加载官方原件**（按官方原名）→
    # 官方原件进进程 → 隔离判据必须判 FAIL。
    subject_load_path = subj_shell
    if fault == "leaked-original-shell":
        subject_load_path = args.baseline_lib
        iso["leak_path"] = subject_load_path

    # 「官方原件」的锚点 = **基线侧源库**（基线侧本来就是官方原件）。
    official_sonames = [CUDNN_SHELL_SONAME]
    official_files = [args.baseline_lib]
    iso["official_sonames"] = official_sonames
    iso["official_files"] = official_files
    iso["sublibrary_sonames"] = list(args.sublib_sonames)

    try:
        baseline_doc = run_probe(base_shell, catalogue, args.isolation_mode,
                                 official_sonames, official_files, args.sublib_sonames)
        subject_doc = run_probe(subject_load_path, catalogue, args.isolation_mode,
                                official_sonames, official_files, args.sublib_sonames)
    except IsolationError as exc:
        print("", file=sys.stderr)
        print("╔══════════════════════════════════════════════════════════════╗", file=sys.stderr)
        print("║  P0：隔离失效 —— 差分结果会是假绿，拒绝产出                   ║", file=sys.stderr)
        print("╚══════════════════════════════════════════════════════════════╝", file=sys.stderr)
        print(f"[probe] {exc}", file=sys.stderr)
        iso["error"] = str(exc)
        iso["mode"] = "failed"
        _write_json(os.path.join(args.out_dir, "isolation.json"), iso)
        return 5

    b_dl = (baseline_doc.get("library_under_test") or {}).get("dladdr_fname")
    s_dl = (subject_doc.get("library_under_test") or {}).get("dladdr_fname")
    distinct = bool(b_dl and s_dl) and not _same_inode(b_dl, s_dl)
    same_source = _same_inode(args.baseline_lib, args.subject_lib)
    iso["baseline_dladdr_fname"] = b_dl
    iso["subject_dladdr_fname"] = s_dl
    iso["baseline_dladdr_inode"] = _file_identity(b_dl)
    iso["subject_dladdr_inode"] = _file_identity(s_dl)
    iso["distinct_objects"] = distinct
    iso["subject_shares_source_with_baseline"] = same_source

    _write_json(os.path.join(args.out_dir, "baseline.json"), baseline_doc)
    if fault == "corrupt-subject-result":
        changed = _corrupt_subject_result(subject_doc)
        iso["corrupted"] = changed
        if changed:
            print(f"[probe] 故障注入：故意改掉被测侧的结果（{changed}）"
                  "—— 差分**必须**报红", file=sys.stderr)
        else:
            print("[probe] 故障注入失败：没有找到可改的结果项", file=sys.stderr)
    _write_json(os.path.join(args.out_dir, "subject.json"), subject_doc)
    _write_json(os.path.join(args.out_dir, "isolation.json"), iso)

    if not distinct:
        print("", file=sys.stderr)
        print("╔══════════════════════════════════════════════════════════════╗", file=sys.stderr)
        print("║  P0：两段加载到的是同一个共享对象 —— 差分结果无效（假阴性）    ║", file=sys.stderr)
        print("╚══════════════════════════════════════════════════════════════╝", file=sys.stderr)
        print(f"[probe] baseline={b_dl} / subject={s_dl}", file=sys.stderr)
        return 5

    if same_source:
        print("", file=sys.stderr)
        print("!! P0：被测侧与基线侧指向同一个文件 —— 差分必然全绿（假绿）", file=sys.stderr)
        print(f"[probe] baseline={args.baseline_lib} / subject={args.subject_lib}", file=sys.stderr)
        return 5

    for doc, tag in ((baseline_doc, "baseline"), (subject_doc, "subject")):
        for w in doc.get("warnings", []):
            print(f"[probe][{tag}][warn] {w}", file=sys.stderr)

    print(f"[probe] 两段同一进程完成（对象互异已确认）：{b_dl} / {s_dl}")
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    """生成官方侧的**基线资产**（可入库的 JSON）。

    格式照 ``baselines/cublas_lt_heuristics.json``：
    **只记「文件名 + build-id + 版本」等可移植事实，不记绝对路径**。
    """
    import datetime

    lib_path = args.lib
    sublib_dir = args.sublib_dir or os.path.dirname(lib_path)
    api = CudnnApi(ctypes.CDLL(lib_path, mode=os.RTLD_NOW | os.RTLD_LOCAL))

    binds = _symbol_bindings(lib_path)
    strong = sum(1 for v in binds.values() if v == "T")
    weak = sum(1 for v in binds.values() if v == "W")

    doc: Dict[str, Any] = {
        "schema": "opencuda/differential-baseline/v1",
        "library": CUDNN_SHELL_SONAME,
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "note": [
            "官方 cuDNN 的基线资产：只有**可移植事实**（文件名 / build-id / 版本 / 符号数），",
            "**不含绝对路径**（换机器/换 venv 后仍然可比）。",
            "「壳」与「子库」分开记 —— 子库**就是**官方原件，隔离判据只查壳（README §18.2）。",
        ],
        "shell": {
            "file": os.path.basename(lib_path),
            "build_id": _elf_build_id(lib_path),
            "bytes": os.path.getsize(lib_path),
            "soname": elf_soname.read_soname(lib_path),
            "needed": elf_soname.read_needed(lib_path),
            "runpath": elf_soname.read_runpath(lib_path),
            "exported_symbols": len(binds),
            "strong_symbols": strong,
            "weak_symbols": weak,
        },
        "sublibraries": [],
        "runtime": {
            "cudnn_version": int(api.cudnnGetVersion()()),
            "cudart_version": int(api.cudnnGetCudartVersion()()),
            "major": 0, "minor": 0, "patch": 0,
        },
        "api": {
            "backend_api_present": "cudnnBackendCreateDescriptor" in binds,
            "classic_conv_api_present": "cudnnConvolutionForward" in binds,
        },
    }
    for name, value in (("major", 0), ("minor", 1), ("patch", 2)):
        v = ctypes.c_int(-1)
        rc = api.cudnnGetProperty()(value, ctypes.byref(v))
        doc["runtime"][{"major": "major", "minor": "minor", "patch": "patch"}[name]] = v.value
        doc["runtime"][f"prop_{name}_rc"] = rc

    for soname in CUDNN_SUBLIBRARY_SONAMES:
        path = os.path.join(sublib_dir, soname)
        if not os.path.exists(path):
            continue
        sub_binds = _symbol_bindings(path)
        doc["sublibraries"].append({
            "file": soname,
            "build_id": _elf_build_id(path),
            "bytes": os.path.getsize(path),
            "soname": elf_soname.read_soname(path),
            "exported_symbols": len(sub_binds),
        })

    _write_json(args.out, doc)
    print(f"[probe] 基线资产：{args.out}")
    print(f"[probe]   壳：{doc['shell']['exported_symbols']} 个导出符号"
          f"（T {strong} / W {weak}）· build-id {doc['shell']['build_id']}")
    print(f"[probe]   子库：{len(doc['sublibraries'])} 个")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    """单段：跑一遍并把结果写成比较器能消费的 JSON。"""
    with open(args.cases, "r", encoding="utf-8") as fh:
        catalogue = json.load(fh)
    cudart_path = getattr(args, "cudart_lib", None)
    if cudart_path:
        ctypes.CDLL(cudart_path, mode=os.RTLD_NOW | os.RTLD_GLOBAL)
    doc = run_probe(args.lib, catalogue, args.isolation_mode)
    _write_json(args.out, doc)
    print(f"[probe] 结果：{args.out}")
    return 0


def _elf_build_id(path: str) -> Optional[str]:
    """读 build-id（用于基线资产，不含绝对路径）。

    实现：扫 ``PT_NOTE`` 风格的 GNU build-id note（标准 ELF note 布局：
    ``namesz(4) · descsz(4) · type(4) · name · desc``，
    ``type == 3 (NT_GNU_BUILD_ID)``、``name == "GNU"``）。
    """
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    # namesz=4（"GNU\0"）、descsz=20（SHA-1）、type=3（NT_GNU_BUILD_ID）
    marker = struct.pack("<III", 4, 20, 3) + b"GNU\x00"
    idx = data.find(marker)
    if idx < 0:
        return None
    desc_off = idx + len(marker)
    descsz = struct.unpack_from("<I", data, idx + 4)[0]
    desc = data[desc_off:desc_off + descsz]
    if len(desc) != descsz:
        return None
    return desc.hex()


def _write_json(path: str, doc: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="OpenCuda cuDNN 差分探针")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p2 = sub.add_parser("two-segment", help="同一进程内跑「基线」与「被测」两段")
    p2.add_argument("--baseline-lib", required=True, help="官方 libcudnn.so.9 绝对路径")
    p2.add_argument("--subject-lib", required=True, help="被测 libcudnn.so.9 绝对路径")
    p2.add_argument("--sublib-dir", default=None,
                    help="官方子库所在目录（会符号链接进隔离目录）")
    p2.add_argument("--cudart-lib", default=None,
                    help="官方 libcudart.so.13 绝对路径（cuDNN 的 engine 需要它，缺了 heuristics 返回 0 个）")
    p2.add_argument("--sublib-sonames", nargs="*", default=list(CUDNN_SUBLIBRARY_SONAMES))
    p2.add_argument("--subject-is-product", action="store_true",
                    help="被测侧是本实现产物（**不能**改它的 DT_SONAME）")
    p2.add_argument("--cases", required=True)
    p2.add_argument("--out-dir", required=True)
    p2.add_argument("--work-dir", required=True)
    p2.add_argument("--subject-kind", default="auto", choices=list(SUBJECT_KIND_CHOICES))
    p2.add_argument("--isolation-mode", default="strict", choices=["strict", "warn"])
    p2.add_argument("--fault-inject", default="none", choices=list(FAULT_INJECT_CHOICES))
    p2.set_defaults(func=cmd_two_segment)

    p1 = sub.add_parser("probe", help="单段")
    p1.add_argument("--lib", required=True)
    p1.add_argument("--cases", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--cudart-lib", default=None,
                    help="官方 libcudart.so.13 绝对路径（cuDNN 的 engine 需要它）")
    p1.add_argument("--isolation-mode", default="warn", choices=["strict", "warn"])
    p1.set_defaults(func=cmd_probe)

    p3 = sub.add_parser("baseline", help="生成官方侧的基线资产（可入库的 JSON）")
    p3.add_argument("--lib", required=True, help="官方 libcudnn.so.9 绝对路径")
    p3.add_argument("--sublib-dir", default=None)
    p3.add_argument("--out", required=True)
    p3.set_defaults(func=cmd_baseline)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
