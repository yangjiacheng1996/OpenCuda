#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cuBLAS / cuBLASLt 差分探针（E4 续作 · M2 · SA-0015）。

作用
----
在**同一个进程**里加载「官方基线侧」与「被测侧」两份 cuBLAS + cuBLASLt，
对同一组代表性 GEMM 配置记录：

1. **数值差分**：C = A×B 的输出缓冲区（sha256 + 主机端归约）；
2. **错误码差分**：非法参数下两侧 ``cublasStatus_t`` 必须完全一致；
3. **heuristics 捕获**：``cublasLtMatmulAlgoGetHeuristic`` 返回的**每一个**算法
   的完整字段（``algoId`` / tile / splitK / reductionScheme / ctaSwizzling /
   stages / customOption / workspaceSize / state / wavesCount），
   官方侧与被测侧**逐字段比对**。

设计约束
--------
1. **按绝对路径加载**：框架必须能分别加载「官方那份」和「被测那份」，
   不能依赖 ``LD_LIBRARY_PATH`` 的隐式解析顺序。
2. **同一调用序列**：所有用例由 ``cases/cublas_cases.json`` 驱动，
   探针产出的检查项必须与目录**逐项一致**（多一项 / 少一项 / 类型不符 → 判 FAIL），
   杜绝「用例与实现漂移」。
3. **只测公开行为**：调用的是公开头文件（``cublasLt.h`` / ``cublas_api.h`` /
   ``driver_types.h``）里声明的 API；不反编译、不看实现细节（净室，``AGENTS.md`` §7.2）。
4. **防假阴性（重点）**：加载后用 ``dladdr()`` 反查**真正被加载**的那个文件路径。
   差分框架最危险的失效模式是「被测段其实又跑了一遍官方」→
   差分永远全绿（假绿）。本探针把「符号归属」做成**检查项**
   （``own_*`` 布尔量），一旦归属错位，比较器立刻判 FAIL。
5. **可判定性**：每项检查都带一个 kind —— ``error_code``（完全一致）/
   ``numeric``（带容差）/ ``bytes`` / ``string`` / ``informational``（只记录）。

隔离（two-segment）怎么做
--------------------------
``libcublas.so.13`` 的 ``DT_NEEDED`` 指向 ``libcublasLt.so.13``。
若只改 ``DT_SONAME`` 而不改 ``DT_NEEDED``，加载器会把**原版** Lt 拉进来，
进程里出现两份 Lt 实现 → 假绿风险（``AGENTS.md`` §5.3 实测记录）。

本探针采用**每侧一个目录**的布局来同时满足两个条件：

* 副本的**文件名保持原名**（``libcublas.so.13`` / ``libcublasLt.so.13``），
  于是副本的 ``DT_RUNPATH=$ORIGIN`` 能解析到**同目录下的兄弟副本**；
* 副本的 ``DT_SONAME`` 被改成唯一名（``oc_cb_base`` / ``oc_lt_base`` …），
  于是 glibc 不会把两侧去重成同一个对象。

这样「cuBLAS → Lt」的内部绑定也落在**本侧的隔离副本**上，
探针再用 ``dladdr`` 把这件事**验出来**（``lt_bound_via_cublas`` 检查项）。

用法
----
    # 单段（产出比较器可消费的结果 JSON）
    python3 probe_cublas.py probe \
        --lib /abs/libcublas.so.13 --lt-lib /abs/libcublasLt.so.13 \
        --cases cases/cublas_cases.json --out result.json

    # 同一进程内跑「官方基线」与「被测」两段
    python3 probe_cublas.py two-segment \
        --baseline-lib ... --baseline-lt-lib ... \
        --subject-lib ... --subject-lt-lib ... \
        --cases ... --out-dir ... --work-dir ...

    # 生成 heuristics 基线资产（官方侧）
    python3 probe_cublas.py baseline \
        --lib ... --lt-lib ... --cases ... --out baselines/cublas_lt_heuristics.json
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
import re
import subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import elf_soname  # noqa: E402  （只读复用：改 DT_SONAME 的现成工具）

# ── CUDA 13.0 公开 ABI 常量 ───────────────────────────────────────────────
# 来源：/usr/local/cuda-13.0/targets/x86_64-linux/include/
#   driver_types.h → cudaDataType_t
#   cublas_api.h   → cublasComputeType_t / cublasStatus_t / cublasOperation_t
#   cublasLt.h     → cublasLt* 枚举
# 只抄**声明与枚举值**，不复制实现（AGENTS.md §7.2 净室）。

# cudaDataType_t (driver_types.h)
CUDA_R_32F = 0
CUDA_R_16F = 2
CUDA_R_16BF = 14

# cublasComputeType_t (cublas_api.h)
CUBLAS_COMPUTE_16F = 64
CUBLAS_COMPUTE_32F = 68
CUBLAS_COMPUTE_32F_FAST_16F = 74
CUBLAS_COMPUTE_32F_FAST_16BF = 75
CUBLAS_COMPUTE_32F_FAST_TF32 = 77

# cublasStatus_t (cublas_api.h)
CUBLAS_STATUS_SUCCESS = 0
CUBLAS_STATUS_NOT_INITIALIZED = 1
CUBLAS_STATUS_ALLOC_FAILED = 3
CUBLAS_STATUS_INVALID_VALUE = 7
CUBLAS_STATUS_ARCH_MISMATCH = 8
CUBLAS_STATUS_MAPPING_ERROR = 11
CUBLAS_STATUS_EXECUTION_FAILED = 13
CUBLAS_STATUS_INTERNAL_ERROR = 14
CUBLAS_STATUS_NOT_SUPPORTED = 15

# cublasOperation_t (cublas_api.h)
CUBLAS_OP_N = 0
CUBLAS_OP_T = 1
CUBLAS_OP_C = 2

# cublasLtMatrixLayoutAttribute_t (cublasLt.h)
CUBLASLT_MATRIX_LAYOUT_TYPE = 0
CUBLASLT_MATRIX_LAYOUT_ORDER = 1
CUBLASLT_MATRIX_LAYOUT_ROWS = 2
CUBLASLT_MATRIX_LAYOUT_COLS = 3
CUBLASLT_MATRIX_LAYOUT_LD = 4

# cublasLtMatmulDescAttributes_t (cublasLt.h)
CUBLASLT_MATMUL_DESC_COMPUTE_TYPE = 0
CUBLASLT_MATMUL_DESC_SCALE_TYPE = 1
CUBLASLT_MATMUL_DESC_POINTER_MODE = 2
CUBLASLT_MATMUL_DESC_TRANSA = 3
CUBLASLT_MATMUL_DESC_TRANSB = 4

# cublasLtMatmulPreferenceAttributes_t (cublasLt.h)
CUBLASLT_MATMUL_PREF_SEARCH_MODE = 0
CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1

# cublasLtMatmulAlgoConfigAttributes_t (cublasLt.h)
CUBLASLT_ALGO_CONFIG_ID = 0
CUBLASLT_ALGO_CONFIG_TILE_ID = 1
CUBLASLT_ALGO_CONFIG_SPLITK_NUM = 2
CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME = 3
CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING = 4
CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION = 5
CUBLASLT_ALGO_CONFIG_STAGES_ID = 6
CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID = 7
CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID = 8

# cublasLtOrder_t (cublasLt.h)
CUBLASLT_ORDER_COL = 0
CUBLASLT_ORDER_ROW = 1

# cublasLtPointerMode_t (cublasLt.h)
CUBLASLT_POINTER_MODE_HOST = 0

# cublasLtMatmulSearch_t (cublasLt.h)
CUBLASLT_SEARCH_BEST_FIT = 0
CUBLASLT_SEARCH_LIMITED_BY_ALGO_ID = 1

# cublasLtReductionScheme_t (cublasLt.h)
CUBLASLT_REDUCTION_SCHEME_NONE = 0
CUBLASLT_REDUCTION_SCHEME_INPLACE = 1
CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE = 2
CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE = 4

# ── 结构体布局（gcc + offsetof 实测，见交付说明）──────────────────────────
# cublasLtMatmulAlgo_t            : uint64_t data[8]                  → 64 字节
# cublasLtMatmulHeuristicResult_t : algo(64) + workspaceSize(8) +
#                                   state(4) + wavesCount(4) + reserved(16) → 96 字节
#   偏移：algo=0 workspaceSize=64 state=72 wavesCount=76 reserved=80
LT_ALGO_SIZE = 64
LT_HEUR_RESULT_SIZE = 96


class _LtAlgo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _LtHeurResult(ctypes.Structure):
    _fields_ = [
        ("algo", _LtAlgo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


assert ctypes.sizeof(_LtAlgo) == LT_ALGO_SIZE
assert ctypes.sizeof(_LtHeurResult) == LT_HEUR_RESULT_SIZE


class MissingSymbol(RuntimeError):
    """被测库没有导出该符号。"""


class ProbeError(RuntimeError):
    """探针自身的问题（加载失败 / 用例执行异常 / 隔离失效）。"""


class IsolationError(ProbeError):
    """隔离失效 —— 差分结果会变成假绿，必须硬失败。"""


# ── 检查项构造 ───────────────────────────────────────────────────────────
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
    """取符号地址（**不经过**绑定器的缓存，避免污染 argtypes）。

    ``dlsym(handle, name)`` 会连同依赖一起搜索 —— 这正是我们要的：
    用 cuBLAS 的句柄查 ``cublasLtMatmul``，能看出「cuBLAS 实际会用哪个 Lt 实现」。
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

    为什么不能只用 realpath 比较：
      realpath 只能认出「同一条路径」，认不出**硬链接**
      （同一个 inode、两个路径名）。而「差分两侧落到同一个文件」
      恰恰是假绿最隐蔽的一种形态（测试侧其实还是基线）。
      → 跨侧比较一律用 inode（dev/ino），路径只作辅助说明。
    """
    if not path:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _same_inode(a: Optional[str], b: Optional[str]) -> bool:
    """两个路径是否指向**同一个文件**（硬链接也算）。"""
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
      · 前者只列真正被加载的 ELF 共享对象，不会把普通文件映射算进来；
      · 后者的路径可能是被截断的（> 4096 字符时写成 "… (deleted)"）。

    这是「进程里有没有混进官方原件」这条判据的数据来源。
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


def _files_identical(a: str, b: str) -> bool:
    """两个文件是否**逐字节**相同。

    先比大小再比 inode，最后才哈希 —— cuBLASLt 有 **541 MB**，
    无谓地哈希两遍要好几秒。
    """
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


def _sha256_file(path: str) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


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


class LtApi(_Binder):
    """cuBLASLt 符号集。"""

    def __init__(self, lib: ctypes.CDLL) -> None:
        super().__init__(lib, "libcublasLt.so.13")

    def cublasLtCreate(self):  # noqa: N802
        return self.fn("cublasLtCreate", [ctypes.POINTER(ctypes.c_void_p)])

    def cublasLtDestroy(self):  # noqa: N802
        return self.fn("cublasLtDestroy", [ctypes.c_void_p])

    def cublasLtGetVersion(self):  # noqa: N802
        return self.fn("cublasLtGetVersion", [], ctypes.c_size_t)

    def cublasLtGetCudartVersion(self):  # noqa: N802
        return self.fn("cublasLtGetCudartVersion", [], ctypes.c_size_t)

    def cublasLtGetStatusName(self):  # noqa: N802
        return self.fn("cublasLtGetStatusName", [ctypes.c_int], ctypes.c_char_p)

    def cublasLtMatmulDescCreate(self):  # noqa: N802
        return self.fn("cublasLtMatmulDescCreate",
                       [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int])

    def cublasLtMatmulDescDestroy(self):  # noqa: N802
        return self.fn("cublasLtMatmulDescDestroy", [ctypes.c_void_p])

    def cublasLtMatmulDescSetAttribute(self):  # noqa: N802
        return self.fn("cublasLtMatmulDescSetAttribute",
                       [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t])

    def cublasLtMatrixLayoutCreate(self):  # noqa: N802
        return self.fn("cublasLtMatrixLayoutCreate",
                       [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
                        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64])

    def cublasLtMatrixLayoutDestroy(self):  # noqa: N802
        return self.fn("cublasLtMatrixLayoutDestroy", [ctypes.c_void_p])

    def cublasLtMatrixLayoutSetAttribute(self):  # noqa: N802
        return self.fn("cublasLtMatrixLayoutSetAttribute",
                       [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t])

    def cublasLtMatmulPreferenceCreate(self):  # noqa: N802
        return self.fn("cublasLtMatmulPreferenceCreate", [ctypes.POINTER(ctypes.c_void_p)])

    def cublasLtMatmulPreferenceDestroy(self):  # noqa: N802
        return self.fn("cublasLtMatmulPreferenceDestroy", [ctypes.c_void_p])

    def cublasLtMatmulPreferenceSetAttribute(self):  # noqa: N802
        return self.fn("cublasLtMatmulPreferenceSetAttribute",
                       [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t])

    def cublasLtMatmulAlgoGetHeuristic(self):  # noqa: N802
        return self.fn("cublasLtMatmulAlgoGetHeuristic",
                       [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                        ctypes.POINTER(_LtHeurResult), ctypes.POINTER(ctypes.c_int)])

    def cublasLtMatmulAlgoConfigGetAttribute(self):  # noqa: N802
        return self.fn("cublasLtMatmulAlgoConfigGetAttribute",
                       [ctypes.POINTER(_LtAlgo), ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)])

    def cublasLtMatmul(self):  # noqa: N802
        return self.fn("cublasLtMatmul",
                       [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.POINTER(_LtAlgo), ctypes.c_void_p, ctypes.c_size_t,
                        ctypes.c_void_p])


class CublasApi(_Binder):
    """经典 cuBLAS API 符号集（PyTorch 也会调 cublasCreate_v2）。"""

    def __init__(self, lib: ctypes.CDLL) -> None:
        super().__init__(lib, "libcublas.so.13")

    def cublasCreate_v2(self):  # noqa: N802
        return self.fn("cublasCreate_v2", [ctypes.POINTER(ctypes.c_void_p)])

    def cublasDestroy_v2(self):  # noqa: N802
        return self.fn("cublasDestroy_v2", [ctypes.c_void_p])

    def cublasGetVersion_v2(self):  # noqa: N802
        # 官方签名：cublasStatus_t cublasGetVersion_v2(cublasHandle_t handle, int* version)
        # ⚠️ 它**要 handle**（不是无参函数）—— 按无参调用会把野指针传进去 → 段错误。
        return self.fn("cublasGetVersion_v2",
                       [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)])

    def cublasSgemm_v2(self):  # noqa: N802
        # ⚠️ 必须用 **_v2**：CUDA 13.0 的 cublas_api.h **只声明** cublasSgemm_v2，
        # 没有声明无后缀的 cublasSgemm。.so 里那个无后缀的遗留符号会打印
        # "** On entry to SGEMM parameter number 1 had an illegal value"，
        # 然后**返回 SUCCESS 但结果全 0** —— 静默错误，比崩溃更危险。
        return self.fn("cublasSgemm_v2",
                       [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int])

    def cublasSgemmStridedBatched(self):  # noqa: N802
        # 经典批量 GEMM（列主序）。
        # ⚠️ stride 的单位是**元素个数**，不是字节（官方公开文档）。
        return self.fn("cublasSgemmStridedBatched",
                       [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong,
                        ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong,
                        ctypes.c_int])

    def cublasSgemv_v2(self):  # noqa: N802
        # 经典 GEMV（列主序）。
        # ⚠️ 必须用 **_v2**：无后缀的 cublasSgemv 是旧原型（同 cublasSgemm 的坑）。
        return self.fn("cublasSgemv_v2",
                       [ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int])

    # ── SA-0081 · 状态/配置族（SA-0076 六符号 + SA-0079 十八符号）──────────
    # argtypes 逐一对照官方 cublas_api.h（CUDA 13.0，/usr/local/cuda-13.0/
    # targets/x86_64-linux/include/cublas_api.h 行 248–311）抄录声明，
    # 不含任何实现细节（净室，AGENTS.md §7.2）。枚举一律按 32 位 int 传。

    def cublasSetPointerMode_v2(self):  # noqa: N802
        # cublasStatus_t cublasSetPointerMode_v2(cublasHandle_t, cublasPointerMode_t)
        return self.fn("cublasSetPointerMode_v2", [ctypes.c_void_p, ctypes.c_int])

    def cublasGetPointerMode_v2(self):  # noqa: N802
        # cublasStatus_t cublasGetPointerMode_v2(cublasHandle_t, cublasPointerMode_t*)
        return self.fn("cublasGetPointerMode_v2",
                       [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)])

    def cublasSetStream_v2(self):  # noqa: N802
        # cublasStatus_t cublasSetStream_v2(cublasHandle_t, cudaStream_t)
        return self.fn("cublasSetStream_v2", [ctypes.c_void_p, ctypes.c_void_p])

    def cublasGetStream_v2(self):  # noqa: N802
        # cublasStatus_t cublasGetStream_v2(cublasHandle_t, cudaStream_t*)
        return self.fn("cublasGetStream_v2",
                       [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)])

    def cublasGetMathMode(self):  # noqa: N802
        return self.fn("cublasGetMathMode",
                       [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)])

    def cublasSetMathMode(self):  # noqa: N802
        return self.fn("cublasSetMathMode", [ctypes.c_void_p, ctypes.c_int])

    def cublasGetAtomicsMode(self):  # noqa: N802
        return self.fn("cublasGetAtomicsMode",
                       [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)])

    def cublasSetAtomicsMode(self):  # noqa: N802
        return self.fn("cublasSetAtomicsMode", [ctypes.c_void_p, ctypes.c_int])

    def cublasGetEmulationStrategy(self):  # noqa: N802
        # ⚠️ C++ 侧这是重载名（cublas_api.h 的 #ifdef __cplusplus 段有 inline 重载，
        # SA-0079 §7 坑 1）—— 但 dlsym 走的是 C 符号表，按名解析没有歧义。
        return self.fn("cublasGetEmulationStrategy",
                       [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)])

    def cublasSetEmulationStrategy(self):  # noqa: N802
        return self.fn("cublasSetEmulationStrategy", [ctypes.c_void_p, ctypes.c_int])

    def cublasGetEmulationSpecialValuesSupport(self):  # noqa: N802
        return self.fn("cublasGetEmulationSpecialValuesSupport",
                       [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)])

    def cublasSetEmulationSpecialValuesSupport(self):  # noqa: N802
        return self.fn("cublasSetEmulationSpecialValuesSupport",
                       [ctypes.c_void_p, ctypes.c_int])

    def cublasGetFixedPointEmulationMantissaControl(self):  # noqa: N802
        return self.fn("cublasGetFixedPointEmulationMantissaControl",
                       [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)])

    def cublasSetFixedPointEmulationMantissaControl(self):  # noqa: N802
        return self.fn("cublasSetFixedPointEmulationMantissaControl",
                       [ctypes.c_void_p, ctypes.c_int])

    def cublasGetFixedPointEmulationMaxMantissaBitCount(self):  # noqa: N802
        return self.fn("cublasGetFixedPointEmulationMaxMantissaBitCount",
                       [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)])

    def cublasSetFixedPointEmulationMaxMantissaBitCount(self):  # noqa: N802
        return self.fn("cublasSetFixedPointEmulationMaxMantissaBitCount",
                       [ctypes.c_void_p, ctypes.c_int])

    def cublasGetFixedPointEmulationMantissaBitOffset(self):  # noqa: N802
        return self.fn("cublasGetFixedPointEmulationMantissaBitOffset",
                       [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)])

    def cublasSetFixedPointEmulationMantissaBitOffset(self):  # noqa: N802
        return self.fn("cublasSetFixedPointEmulationMantissaBitOffset",
                       [ctypes.c_void_p, ctypes.c_int])

    def cublasGetFixedPointEmulationMantissaBitCountPointer(self):  # noqa: N802
        # cublasStatus_t cublasGetFixedPointEmulationMantissaBitCountPointer(
        #     cublasHandle_t, int** mantissaBitCount)
        # ⚠️ 出参按**原始指针**（c_void_p）传：调用侧用 byref(c_void_p 实例)，
        # declare 成 POINTER(POINTER(c_int)) 会因 LP_c_void_p ≠ LP_LP_c_int 被
        # ctypes 拒绝（实测 ArgumentError）。取回的值再 cast 成 POINTER(c_int) 解引用。
        return self.fn("cublasGetFixedPointEmulationMantissaBitCountPointer",
                       [ctypes.c_void_p, ctypes.c_void_p])

    def cublasSetFixedPointEmulationMantissaBitCountPointer(self):  # noqa: N802
        # cublasStatus_t cublasSetFixedPointEmulationMantissaBitCountPointer(
        #     cublasHandle_t, int* mantissaBitCount)
        return self.fn("cublasSetFixedPointEmulationMantissaBitCountPointer",
                       [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)])

    def cublasGetProperty(self):  # noqa: N802
        # cublasStatus_t cublasGetProperty(libraryPropertyType type, int* value)
        # ⚠️ 库级函数：**没有 handle 参数**（13.0 实测签名，SA-0079 §2.3）。
        return self.fn("cublasGetProperty", [ctypes.c_int, ctypes.POINTER(ctypes.c_int)])

    def cublasSetWorkspace_v2(self):  # noqa: N802
        # cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t, void*, size_t)
        return self.fn("cublasSetWorkspace_v2",
                       [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t])


# ── CUDA 驱动 API（官方 Driver，OpenCuda 保留不替换）────────────────────
class Driver:
    """最小 CUDA Driver API 封装：只做显存分配 / 拷贝 / 同步。

    ⚠️ 必须用 ``_v2`` 变体：CUDA 13 的 ``cuda.h`` 里
    ``#define cuMemAlloc cuMemAlloc_v2`` 等，
    直接调同名导出的**旧版**符号会段错误（实测）。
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
        # SA-0081：cublasSetStream_v2 差分需要**真实流**（§9.2.1 第 4 条：不伪造句柄）。
        # cuda.h 实测（CUDA 13.0）：cuStreamCreate 无 _v2 变体；
        # `#define cuStreamDestroy cuStreamDestroy_v2` → 调 _v2 导出名。
        self.cuStreamCreate = self._fn("cuStreamCreate",
                                       [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint])
        self.cuStreamDestroy = self._fn("cuStreamDestroy_v2", [ctypes.c_void_p])

    def stream_create(self) -> Tuple[int, int]:
        """创建真实流，返回 ``(rc, 句柄值)``（供 cublasSetStream_v2 差分用）。"""
        s = ctypes.c_void_p(0)
        rc = self.cuStreamCreate(ctypes.byref(s), 0)
        return rc, (s.value or 0)

    def stream_destroy(self, stream: int) -> int:
        if not stream:
            return -1
        return self.cuStreamDestroy(ctypes.c_void_p(stream))

    def init(self) -> int:
        """初始化驱动并**保留 primary context**。

        ⚠️ 实测坑：cuBLASLt 在**非 primary** 上下文下
        ``cublasLtCreate`` 直接返回 ``CUBLAS_STATUS_ALLOC_FAILED(3)``。
        所以这里必须 ``cuDevicePrimaryCtxRetain`` + ``cuCtxSetCurrent``。
        """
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
        # ⚠️ ctypes 不会把 bytearray 自动转成 c_void_p —— 必须显式取缓冲区指针
        buf = (ctypes.c_char * len(dst)).from_buffer(dst)
        return self.cuMemcpyDtoH(ctypes.cast(buf, ctypes.c_void_p),
                                 ctypes.c_ulonglong(src), len(dst))

    def sync(self) -> int:
        return self.cuCtxSynchronize()


# ── 数据类型工具 ─────────────────────────────────────────────────────────
_DT_INFO = {
    "fp32": {"cuda": CUDA_R_32F, "itemsize": 4, "fmt": "f"},
    "fp16": {"cuda": CUDA_R_16F, "itemsize": 2, "fmt": "e"},
    "bf16": {"cuda": CUDA_R_16BF, "itemsize": 2, "fmt": None},  # 手工编码
}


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
    """把目标 dtype 的原始字节解回 float32 列表（精确，无损）。"""
    if dtype == "fp32":
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))
    if dtype == "fp16":
        return list(struct.unpack(f"<{len(raw) // 2}e", raw))
    if dtype == "bf16":
        out: List[float] = []
        for i in range(0, len(raw), 2):
            (h,) = struct.unpack_from("<H", raw, i)
            out.append(struct.unpack("<f", struct.pack("<I", h << 16))[0])
        return out
    raise ProbeError(f"未知 dtype：{dtype}")


def _element(i: int) -> float:
    """确定性输入元素。

    取值刻意选成 ``k/8``（|k| ≤ 125）：在 fp16（11 位有效位）与
    bf16（8 位有效位）里都**精确可表示** → 主机参考实现与 GPU 看到
    完全相同的输入，不会因为「输入被舍入」而污染差分结论。
    """
    return ((i * 37) % 251 - 125) / 8.0


# ── 配置 → 矩阵布局 ───────────────────────────────────────────────────────
def resolve_layout(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """把逻辑 GEMM (m,n,k) + layout/trans 翻译成四张矩阵的物理布局。"""
    m, n, k = int(cfg["m"]), int(cfg["n"]), int(cfg["k"])
    order = CUBLASLT_ORDER_ROW if cfg.get("layout", "row") == "row" else CUBLASLT_ORDER_COL
    ta = cfg.get("trans_a", "n") == "t"
    tb = cfg.get("trans_b", "n") == "t"

    # 存储的是 op(A)/op(B) 的「未转置前」形状
    a_rows, a_cols = (k, m) if ta else (m, k)
    b_rows, b_cols = (n, k) if tb else (k, n)
    c_rows, c_cols = m, n

    def _ld(rows: int, cols: int) -> int:
        # ROW major：ld = 列数；COL major：ld = 行数
        return cols if order == CUBLASLT_ORDER_ROW else rows

    return {
        "order": order,
        "a": {"rows": a_rows, "cols": a_cols, "ld": _ld(a_rows, a_cols)},
        "b": {"rows": b_rows, "cols": b_cols, "ld": _ld(b_rows, b_cols)},
        "c": {"rows": c_rows, "cols": c_cols, "ld": _ld(c_rows, c_cols)},
        "d": {"rows": c_rows, "cols": c_cols, "ld": _ld(c_rows, c_cols)},
        "ta": ta,
        "tb": tb,
    }


def _stored_index(order: int, ld: int, r: int, c: int) -> int:
    """(行, 列) → 线性下标（ROW / COL 两种存储）。"""
    return r * ld + c if order == CUBLASLT_ORDER_ROW else c * ld + r


def build_inputs(cfg: Dict[str, Any]) -> Tuple[bytes, bytes, List[float], List[float]]:
    """构造 A / B 的原始字节，以及逻辑 A(m×k) / B(k×n) 的 float32 视图。"""
    lay = resolve_layout(cfg)
    m, n, k = int(cfg["m"]), int(cfg["n"]), int(cfg["k"])
    dtype = cfg.get("dtype", "fp32")

    # 逻辑矩阵（fp32 视图）
    log_a = [_element(i) for i in range(m * k)]
    log_b = [_element(i) for i in range(k * n)]

    a_raw = [0.0] * (lay["a"]["rows"] * lay["a"]["cols"])
    for r in range(lay["a"]["rows"]):
        for c in range(lay["a"]["cols"]):
            if lay["ta"]:
                val = log_a[c * k + r]          # A_stored[p][i] = A[i][p]
            else:
                val = log_a[r * k + c]          # A_stored[i][p] = A[i][p]
            a_raw[_stored_index(lay["order"], lay["a"]["ld"], r, c)] = val

    b_raw = [0.0] * (lay["b"]["rows"] * lay["b"]["cols"])
    for r in range(lay["b"]["rows"]):
        for c in range(lay["b"]["cols"]):
            if lay["tb"]:
                val = log_b[c * n + r]          # B_stored[j][p] = B[p][j]
            else:
                val = log_b[r * n + c]          # B_stored[p][j] = B[p][j]
            b_raw[_stored_index(lay["order"], lay["b"]["ld"], r, c)] = val

    return encode(a_raw, dtype), encode(b_raw, dtype), log_a, log_b


# ── heuristics 结果的规范化序列化 ─────────────────────────────────────────
_ALGO_CFG_ATTRS = (
    ("id", CUBLASLT_ALGO_CONFIG_ID, ctypes.c_uint32),
    ("tile_id", CUBLASLT_ALGO_CONFIG_TILE_ID, ctypes.c_uint32),
    ("splitk_num", CUBLASLT_ALGO_CONFIG_SPLITK_NUM, ctypes.c_int32),
    ("reduction_scheme", CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, ctypes.c_uint32),
    ("cta_swizzling", CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, ctypes.c_uint32),
    ("custom_option", CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, ctypes.c_uint32),
    ("stages_id", CUBLASLT_ALGO_CONFIG_STAGES_ID, ctypes.c_uint32),
    ("inner_shape_id", CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, ctypes.c_uint16),
    ("cluster_shape_id", CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, ctypes.c_uint16),
)


def read_algo_config(lt: LtApi, algo: _LtAlgo) -> Dict[str, int]:
    """读出算法的公开配置字段（``cublasLtMatmulAlgoConfigGetAttribute``）。"""
    out: Dict[str, int] = {}
    for name, attr, ctype in _ALGO_CFG_ATTRS:
        buf = ctype(0)
        written = ctypes.c_size_t(0)
        rc = lt.cublasLtMatmulAlgoConfigGetAttribute()(
            ctypes.byref(algo), attr, ctypes.byref(buf),
            ctypes.sizeof(buf), ctypes.byref(written))
        out[name] = int(buf.value) if rc == 0 else -1
    return out


def canon_algo(cfgd: Dict[str, int], workspace: int, state: int, waves: float) -> str:
    """单个 heuristic 结果的规范字符串（可逐字符比对）。"""
    # wavesCount 用 float32 的位模式表示 → 无损且无十进制舍入歧义
    wave_hex = struct.pack("<f", waves).hex()
    return ",".join([
        f"id={cfgd['id']}",
        f"tile={cfgd['tile_id']}",
        f"splitk={cfgd['splitk_num']}",
        f"red={cfgd['reduction_scheme']}",
        f"ctaswz={cfgd['cta_swizzling']}",
        f"custom={cfgd['custom_option']}",
        f"stages={cfgd['stages_id']}",
        f"inner={cfgd['inner_shape_id']}",
        f"cluster={cfgd['cluster_shape_id']}",
        f"ws={workspace}",
        f"state={state}",
        f"waves={wave_hex}",
    ])


def algo_blob(algo: _LtAlgo) -> bytes:
    return bytes(memoryview(algo).cast("B"))


# ── 探针主体：加载库 + 跑用例 ────────────────────────────────────────────
class Segment:
    """一侧（官方基线 / 被测）的全部状态。

    两种拓扑（SA-0018 · 2026-12-02）
    ------------------------------
    * **M0 自检模式**：被测侧 = 官方库的**副本**。
      隔离靠「改名副本 + 改 DT_NEEDED」；cuBLAS → Lt 的绑定是
      **DT_NEEDED 直连**（``dlsym(cuBLAS 句柄, "cublasLtMatmul")`` 能命中）。
    * **M2 多产物模式**：被测侧 = 本项目的**转发桩**。
      桩**不导出** Lt 符号、也**不** NEEDED Lt —— 转发层按**绝对路径**
      dlopen 改名副本（``libcuBL.so.13`` → NEEDED ``libcuBLt.so.13``）。
      于是 ``dlsym(cuBLAS 句柄, "cublasLtMatmul")`` **解析不到任何东西**。

    旧判据为什么失效
    ----------------
    旧判据是「cuBLAS 句柄上 dlsym 出来的 Lt 归属，必须等于**本侧准备好的
    Lt 文件**」。这是个**相对**判据（相对于本侧），在 M2 桩拓扑下：
      · 本侧准备好的 Lt 文件**就是桩自己**；
      · 而桩不导出 Lt 符号 → dlsym 解析不到 → 归属是 ``None`` → 误判 P0。
    换句话说：旧判据把「相对本侧的归属」当成了「隔离完好」的代理指标，
    而这个代理在桩拓扑下与真问题**脱钩**了。

    真问题与新的（绝对）判据
    ----------------------
    真问题只有一个：**基线侧与被测侧会不会落到同一个实现上**。
    为此本类回答四个**绝对**问题（与拓扑无关）：

    1. **归属自洽**：被调用的符号落在本侧加载的文件里吗？
    2. **不是官方原件**：本侧**真正执行**的实现是官方原件吗？（不是）
    3. **进程无原版**：进程里混进官方原件了吗？（没有）
    4. **Lt 绑定不落原版**：cuBLAS 侧触达的 Lt 是官方原件吗？（不是）

    这四条在任何拓扑下都是同一句话，所以不再需要「按拓扑分叉的判据」。
    """

    def __init__(self, cublas_path: str, lt_path: str, isolation_mode: str,
                 official_sonames: Optional[Sequence[str]] = None,
                 official_files: Optional[Sequence[str]] = None) -> None:
        self.cublas_path = cublas_path
        self.lt_path = lt_path
        self.isolation_mode = isolation_mode
        self.warnings: List[str] = []
        # 「官方原件」的锚点：soname 集合 + 文件路径集合。
        # 两者都由 cmd_two_segment 从**基线侧源库**推出（基线侧 = 官方原件）。
        self.official_sonames = {s for s in (official_sonames or ()) if s}
        self.official_files = [p for p in (official_files or ()) if p]

        # 先加载 Lt，再加载 cuBLAS —— cuBLAS 的 DT_NEEDED 会解析到同目录的 Lt 副本
        try:
            self.lt_lib = ctypes.CDLL(lt_path, mode=os.RTLD_NOW | os.RTLD_LOCAL)
        except OSError as exc:
            raise ProbeError(f"无法加载 {lt_path}: {exc}") from exc
        try:
            self.cublas_lib = ctypes.CDLL(cublas_path, mode=os.RTLD_NOW | os.RTLD_LOCAL)
        except OSError as exc:
            raise ProbeError(f"无法加载 {cublas_path}: {exc}") from exc

        self.lt = LtApi(self.lt_lib)
        self.cublas = CublasApi(self.cublas_lib)
        self.driver = Driver()
        self.driver.init()
        self.handle: Optional[ctypes.c_void_p] = None
        self._handle_rc = -1
        self.ownership = self._check_ownership()

    # ── 归属校验（防假绿的核心）──────────────────────────────────────────
    def _check_ownership(self) -> Dict[str, Any]:
        """用 dladdr 反查每个被调用符号**实际**归属的文件。"""
        info: Dict[str, Any] = {}
        lt_real = os.path.realpath(self.lt_path)
        cb_real = os.path.realpath(self.cublas_path)

        lt_syms = [
            "cublasLtCreate", "cublasLtMatmul", "cublasLtMatmulAlgoGetHeuristic",
            "cublasLtMatmulAlgoConfigGetAttribute", "cublasLtMatmulDescCreate",
            "cublasLtMatrixLayoutCreate", "cublasLtMatmulPreferenceCreate",
        ]
        cb_syms = ["cublasCreate_v2", "cublasSgemm_v2"]

        for name in lt_syms:
            addr = _symbol_addr(self.lt.lib, name)
            if addr is None:
                continue
            owner = _dladdr_fname(addr)
            info[name] = {"owner": owner, "owned_by_under_test": _same_file(owner, lt_real)}

        for name in cb_syms:
            addr = _symbol_addr(self.cublas.lib, name)
            if addr is None:
                continue
            owner = _dladdr_fname(addr)
            info[name] = {"owner": owner, "owned_by_under_test": _same_file(owner, cb_real)}

        # 「cuBLAS → cuBLASLt」的跨库绑定：dlsym(cuBLAS 句柄, "cublasLtMatmul")
        # 会顺着 DT_NEEDED 找到真正被 cuBLAS 使用的那个 Lt 实现。
        #
        # ⚠️ 在 **M2 桩拓扑**下本侧的 cuBLAS 是转发桩：它既不导出 Lt 符号，
        #    也不 NEEDED Lt（转发层按绝对路径 dlopen 改名副本）→ 这里解析不到，
        #    ``owner`` 是 None。这**不是**隔离故障，而是拓扑差异 ——
        #    判定改由 lt_binding_isolated() 给出（绝对判据）。
        dep_addr = _symbol_addr(self.cublas.lib, "cublasLtMatmul")
        dep_owner = _dladdr_fname(dep_addr) if dep_addr else None
        info["_dep_cublas_to_lt"] = {
            "owner": dep_owner,
            "resolved": dep_addr is not None,
            # 旧判据（相对本侧）：在桩拓扑下没有意义，保留仅作诊断记录。
            "owned_by_lt_under_test": _same_file(dep_owner, lt_real),
        }
        return info

    # ── 本侧真正执行的实现 ──────────────────────────────────────────────
    @property
    def exec_cb_file(self) -> Optional[str]:
        """本侧**真正执行**的 cuBLAS 实现所在文件（dladdr 反查）。"""
        return self.ownership.get("cublasCreate_v2", {}).get("owner")

    @property
    def exec_lt_file(self) -> Optional[str]:
        """本侧**真正执行**的 cuBLASLt 实现所在文件（dladdr 反查）。"""
        return self.ownership.get("cublasLtMatmul", {}).get("owner")

    # ── 绝对判据 1：官方原件 ────────────────────────────────────────────
    def _is_official_file(self, path: Optional[str]) -> bool:
        """该路径是不是「官方原件」。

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

    # ── 绝对判据 2：进程里没有混入官方原件 ──────────────────────────────
    def official_leaks(self) -> List[str]:
        """进程里加载的、**就是官方原件**的共享对象。

        两条认定方式（任一成立即算泄漏）：

        1. **文件名等于官方 soname** —— 官方原件、以及任何「按官方名字被加载器
           找到」的副本，文件名必然等于官方 soname（加载器就是按这个名字找库
           的）；而隔离后的副本一律带**唯一的新名字**（``oc_*`` 隔离副本 /
           ``libcuBL*`` 改名副本 / ``*.real`` 实体文件），绝不会撞上官方名字。
        2. **inode 等于官方原件** —— 官方原件被**软链接**成别的名字时
           （例如把 ``libcuBLt.so.13`` 指向官方原件），文件名就不撞了，
           但它**就是**官方原件 —— 用 dev/ino 才能认出来。

        为什么这一条够用（**ELF 符号版本**给了硬保证）：
        官方 ``libcublas.so.13`` 的 ``VERNEED`` 要求版本节点
        ``libcublasLt.so.13``；改名副本把 ``DT_NEEDED`` 与 ``VERNEED``
        一起改名后，要求的版本节点变成 ``libcuBLt.so.13`` —— **只有正牌改名
        副本**提供它。官方原件只提供 ``libcublasLt.so.13`` → 版本校验失败 →
        ``dlopen`` 直接失败（响亮失败，不是假绿）。
        → 所以「官方原件的代码进进程」只可能发生在 **NEEDED 没跟着改名**那条
        路上，而那条路上的文件名必然撞上官方 soname → 被判据 1 抓住。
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

    # ── 绝对判据 3：cuBLAS → Lt 的绑定不落在官方原件上 ──────────────────
    def lt_binding_owner(self) -> Tuple[Optional[str], str]:
        """cuBLAS 侧触达的 cuBLASLt 实现归属，以及**绑定方式**。

        返回 ``(归属文件, 方式)``：
          * ``("…/oc_lt_subj", "dlsym(cuBLAS)")`` —— M0 自检模式：
            cuBLAS 的 DT_NEEDED 直连本侧的 Lt 隔离副本；
          * ``(None, "forward-stub")`` —— M2 多产物模式：本侧的 cuBLAS 是
            转发桩，**不导出也不依赖** Lt 符号；Lt 的绑定由转发层按
            **绝对路径** dlopen 改名副本建立（``libcuBL.so.13`` →
            NEEDED ``libcuBLt.so.13``）。此时「在 cuBLAS 句柄上 dlsym Lt
            符号」解析不到任何东西 —— 这正是旧判据失效的根因。
        """
        addr = _symbol_addr(self.cublas.lib, "cublasLtMatmul")
        if addr is None:
            return None, "forward-stub"
        return _dladdr_fname(addr), "dlsym(cuBLAS)"

    def lt_binding_isolated(self) -> bool:
        """cuBLAS 侧触达的 Lt 是否落在「本侧世界」里（没漏到官方原件）。

        两种拓扑各自的落地方式，但**问的是同一句话**：
          · M0 自检模式（能直连解析）：归属必须是**本侧的 Lt 隔离副本**
            或本侧的 cuBLAS 副本自身 —— 否则就是漏到了别处（官方原件），
            进程里会有两份 Lt 实现 → 假绿。
          * M2 桩拓扑（解析不到）：绑定由转发层经**改名副本**建立，
            合法性由「进程里没有混入官方原件」保证（见 official_leaks）。
        """
        owner, _how = self.lt_binding_owner()
        if owner is None:
            # 桩拓扑：没有直连绑定 → 只要没混进官方原件就算隔离完好
            return not self.official_leaks()
        if self._is_official_file(owner):
            return False
        return _same_file(owner, self.lt_path) or _same_file(owner, self.cublas_path)

    def isolation_problems(self) -> List[str]:
        """返回隔离问题清单（空 = 隔离完好）。

        判据全部是**绝对**的（与拓扑无关），详见类文档。
        """
        problems: List[str] = []

        # ── (1) 归属自洽：被调用的符号必须落在本侧加载的文件里 ──────────
        for name, rec in self.ownership.items():
            if name.startswith("_"):
                continue
            if not rec["owned_by_under_test"]:
                problems.append(
                    f"符号 {name} 实际归属 {rec['owner']!r}，不是本侧加载的文件"
                    "（被测段其实跑的是别的东西 → 差分会假绿）")

        # ── (2) 本侧真正执行的实现不得是官方原件 ─────────────────────────
        for label, owner in (("cuBLAS", self.exec_cb_file),
                             ("cuBLASLt", self.exec_lt_file)):
            if owner and self._is_official_file(owner):
                problems.append(
                    f"本侧执行的 {label} 实现落在官方原件 {owner} 上"
                    "（差分会变成「官方 vs 官方」→ 永远全绿 = 假绿）")

        # ── (3) 进程里不得混入官方原件 ───────────────────────────────────
        for path in self.official_leaks():
            problems.append(
                f"进程里出现了官方原件 {path}"
                f"（soname={os.path.basename(path)}）—— 隔离被打破："
                "官方实现与被测实现会落到同一份代码上")

        # ── (4) cuBLAS → cuBLASLt 的绑定不得落在官方原件上 ───────────────
        if not self.lt_binding_isolated():
            owner, how = self.lt_binding_owner()
            problems.append(
                "cuBLAS → cuBLASLt 的绑定落在了本侧世界之外"
                f"（归属={owner!r}，绑定方式={how}）"
                "（DT_NEEDED 未跟着改名 → 进程里存在两份 Lt 实现 → 假绿）")
        return problems

    # ── cuBLASLt handle ──────────────────────────────────────────────────
    def ensure_handle(self) -> int:
        if self.handle is None:
            h = ctypes.c_void_p(0)
            self._handle_rc = self.lt.cublasLtCreate()(ctypes.byref(h))
            self.handle = h if self._handle_rc == 0 else None
        return self._handle_rc

    def identity(self) -> Dict[str, Any]:
        lt_real = os.path.realpath(self.lt_path)
        cb_real = os.path.realpath(self.cublas_path)
        own = self.ownership
        binding_owner, binding_how = self.lt_binding_owner()
        return {
            "requested_path": self.cublas_path,
            "real_path": cb_real,
            "sha256": _sha256_file(cb_real),
            "size": os.path.getsize(cb_real) if os.path.exists(cb_real) else None,
            "dladdr_fname": own.get("cublasCreate_v2", {}).get("owner") or cb_real,
            "dladdr_fbase": None,
            "lt": {
                "requested_path": self.lt_path,
                "real_path": lt_real,
                "sha256": _sha256_file(lt_real),
                "size": os.path.getsize(lt_real) if os.path.exists(lt_real) else None,
                "dladdr_fname": own.get("cublasLtMatmul", {}).get("owner") or lt_real,
            },
            "symbol_ownership": self.ownership,
            # ── 隔离证据（SA-0018）────────────────────────────────----
            "exec_cb_file": self.exec_cb_file,
            "exec_lt_file": self.exec_lt_file,
            "lt_binding_owner": binding_owner,
            "lt_binding_how": binding_how,
            "lt_binding_isolated": self.lt_binding_isolated(),
            "official_leaks": self.official_leaks(),
            "isolation_problems": self.isolation_problems(),
        }


# ── 用例实现 ─────────────────────────────────────────────────────────────
class Runner:
    """执行一个用例，产出检查项列表。"""

    def __init__(self, seg: Segment, cfg_by_id: Dict[str, Dict[str, Any]]) -> None:
        self.seg = seg
        self.cfg_by_id = cfg_by_id

    # ── 公共小工具 ───────────────────────────────────────────────────────
    def _layout(self, rows: int, cols: int, ld: int, dtype: str, order: int):
        lay = ctypes.c_void_p(0)
        rc = self.seg.lt.cublasLtMatrixLayoutCreate()(
            ctypes.byref(lay), _DT_INFO[dtype]["cuda"], rows, cols, ld)
        if rc != 0:
            return rc, None
        v = ctypes.c_int32(order)
        rc = self.seg.lt.cublasLtMatrixLayoutSetAttribute()(
            lay, CUBLASLT_MATRIX_LAYOUT_ORDER, ctypes.byref(v), 4)
        if rc != 0:
            self.seg.lt.cublasLtMatrixLayoutDestroy()(lay)
            return rc, None
        return 0, lay

    def _desc(self, cfg: Dict[str, Any]):
        compute = CUBLAS_COMPUTE_32F
        scale = CUDA_R_32F
        if cfg.get("compute_type") == "compute_16f":
            compute = CUBLAS_COMPUTE_16F
            scale = CUDA_R_16F
        desc = ctypes.c_void_p(0)
        rc = self.seg.lt.cublasLtMatmulDescCreate()(ctypes.byref(desc), compute, scale)
        if rc != 0:
            return rc, None
        for attr, val in ((CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T if cfg.get("trans_a") == "t" else CUBLAS_OP_N),
                          (CUBLASLT_MATMUL_DESC_TRANSB, CUBLAS_OP_T if cfg.get("trans_b") == "t" else CUBLAS_OP_N)):
            v = ctypes.c_int32(val)
            rc = self.seg.lt.cublasLtMatmulDescSetAttribute()(desc, attr, ctypes.byref(v), 4)
            if rc != 0:
                self.seg.lt.cublasLtMatmulDescDestroy()(desc)
                return rc, None
        return 0, desc

    def _pref(self, cfg: Dict[str, Any]):
        pref = ctypes.c_void_p(0)
        rc = self.seg.lt.cublasLtMatmulPreferenceCreate()(ctypes.byref(pref))
        if rc != 0:
            return rc, None
        mode = ctypes.c_int32(CUBLASLT_SEARCH_BEST_FIT)
        rc = self.seg.lt.cublasLtMatmulPreferenceSetAttribute()(
            pref, CUBLASLT_MATMUL_PREF_SEARCH_MODE, ctypes.byref(mode), 4)
        if rc != 0:
            self.seg.lt.cublasLtMatmulPreferenceDestroy()(pref)
            return rc, None
        ws = ctypes.c_uint64(int(cfg.get("max_workspace_bytes", 32 << 20)))
        rc = self.seg.lt.cublasLtMatmulPreferenceSetAttribute()(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, ctypes.byref(ws), 8)
        if rc != 0:
            self.seg.lt.cublasLtMatmulPreferenceDestroy()(pref)
            return rc, None
        return 0, pref

    # ── heuristics ───────────────────────────────────────────────────────
    def heuristic(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        """跑一次 heuristics 查询，返回完整结构化结果。"""
        lay = resolve_layout(cfg)
        dtype = cfg.get("dtype", "fp32")
        nalgo = int(cfg.get("requested_algo_count", 8))

        rc_d, desc = self._desc(cfg)
        if rc_d != 0:
            return {"rc": rc_d, "results": [], "desc_rc": rc_d}
        rc_a, la = self._layout(lay["a"]["rows"], lay["a"]["cols"], lay["a"]["ld"], dtype, lay["order"])
        rc_b, lb = self._layout(lay["b"]["rows"], lay["b"]["cols"], lay["b"]["ld"], dtype, lay["order"])
        rc_c, lc = self._layout(lay["c"]["rows"], lay["c"]["cols"], lay["c"]["ld"], dtype, lay["order"])
        rc_dd, ld = self._layout(lay["d"]["rows"], lay["d"]["cols"], lay["d"]["ld"], dtype, lay["order"])
        rc_p, pref = self._pref(cfg)
        if any(x != 0 for x in (rc_a, rc_b, rc_c, rc_dd, rc_p)):
            for x in (la, lb, lc, ld):
                if x:
                    self.seg.lt.cublasLtMatrixLayoutDestroy()(x)
            self.seg.lt.cublasLtMatmulDescDestroy()(desc)
            if pref:
                self.seg.lt.cublasLtMatmulPreferenceDestroy()(pref)
            return {"rc": -1, "results": [], "desc_rc": rc_d}

        hrc = self.seg.ensure_handle()
        arr = (_LtHeurResult * nalgo)()
        cnt = ctypes.c_int(0)
        rc = self.seg.lt.cublasLtMatmulAlgoGetHeuristic()(
            self.seg.handle, desc, la, lb, lc, ld, pref, nalgo, arr, ctypes.byref(cnt))

        results: List[Dict[str, Any]] = []
        for i in range(max(0, min(cnt.value, nalgo))):
            r = arr[i]
            cfgd = read_algo_config(self.seg.lt, r.algo)
            results.append({
                "index": i,
                "config": cfgd,
                "workspaceSize": int(r.workspaceSize),
                "state": int(r.state),
                "wavesCount": float(r.wavesCount),
                "algo_raw": list(r.algo.data),
                "algo_blob_hex": algo_blob(r.algo).hex(),
                "algo_blob_sha256": hashlib.sha256(algo_blob(r.algo)).hexdigest(),
                "canon": canon_algo(cfgd, int(r.workspaceSize), int(r.state), float(r.wavesCount)),
            })

        for x in (la, lb, lc, ld):
            if x:
                self.seg.lt.cublasLtMatrixLayoutDestroy()(x)
        self.seg.lt.cublasLtMatmulDescDestroy()(desc)
        if pref:
            self.seg.lt.cublasLtMatmulPreferenceDestroy()(pref)
        return {"rc": rc, "results": results, "desc_rc": rc_d, "handle_rc": hrc}

    # ── GEMM ─────────────────────────────────────────────────────────────
    def gemm(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        """用 heuristics 选出的 index-0 算法跑一次 GEMM。"""
        lay = resolve_layout(cfg)
        dtype = cfg.get("dtype", "fp32")
        itemsize = _DT_INFO[dtype]["itemsize"]
        m, n, k = int(cfg["m"]), int(cfg["n"]), int(cfg["k"])

        heur = self.heuristic(cfg)
        if heur["rc"] != 0 or not heur["results"]:
            return {"matmul_rc": heur["rc"], "output": None, "heur": heur}

        rc_d, desc = self._desc(cfg)
        rc_a, la = self._layout(lay["a"]["rows"], lay["a"]["cols"], lay["a"]["ld"], dtype, lay["order"])
        rc_b, lb = self._layout(lay["b"]["rows"], lay["b"]["cols"], lay["b"]["ld"], dtype, lay["order"])
        rc_c, lc = self._layout(lay["c"]["rows"], lay["c"]["cols"], lay["c"]["ld"], dtype, lay["order"])
        rc_dd, ld = self._layout(lay["d"]["rows"], lay["d"]["cols"], lay["d"]["ld"], dtype, lay["order"])
        if any(x != 0 for x in (rc_d, rc_a, rc_b, rc_c, rc_dd)):
            for x in (la, lb, lc, ld):
                if x:
                    self.seg.lt.cublasLtMatrixLayoutDestroy()(x)
            self.seg.lt.cublasLtMatmulDescDestroy()(desc)
            return {"matmul_rc": -1, "output": None, "heur": heur}

        a_bytes, b_bytes, _log_a, _log_b = build_inputs(cfg)
        drv = self.seg.driver
        dA = dB = dD = dW = 0
        try:
            dA = drv.alloc(len(a_bytes))
            dB = drv.alloc(len(b_bytes))
            dD = drv.alloc(m * n * itemsize)
            drv.h2d(dA, a_bytes)
            drv.h2d(dB, b_bytes)
            drv.h2d(dD, b"\x00" * (m * n * itemsize))

            ws_size = int(heur["results"][0]["workspaceSize"])
            if ws_size:
                dW = drv.alloc(ws_size)

            algo = _LtAlgo()
            # 复用 heuristics 返回的 index-0 算法（PyTorch 实际就取 index 0）
            algo.data = (ctypes.c_uint64 * 8)(*heur["results"][0]["algo_raw"])

            if cfg.get("compute_type") == "compute_16f":
                alpha = struct.pack("<e", 1.0)
                beta = struct.pack("<e", 0.0)
                alpha_buf = ctypes.create_string_buffer(alpha, len(alpha))
                beta_buf = ctypes.create_string_buffer(beta, len(beta))
            else:
                alpha_buf = ctypes.create_string_buffer(struct.pack("<f", 1.0), 4)
                beta_buf = ctypes.create_string_buffer(struct.pack("<f", 0.0), 4)

            rc = self.seg.lt.cublasLtMatmul()(
                self.seg.handle, desc, alpha_buf, ctypes.c_void_p(dA), la,
                ctypes.c_void_p(dB), lb, beta_buf, ctypes.c_void_p(dD), lc,
                ctypes.c_void_p(dD), ld, ctypes.byref(algo),
                ctypes.c_void_p(dW), ws_size, None)
            drv.sync()
            out = bytearray(m * n * itemsize)
            drv.d2h(out, dD)

            # 复跑一次 → 确定性自检（同一段内两次必须逐位一致）
            drv.h2d(dD, b"\x00" * (m * n * itemsize))
            rc2 = self.seg.lt.cublasLtMatmul()(
                self.seg.handle, desc, alpha_buf, ctypes.c_void_p(dA), la,
                ctypes.c_void_p(dB), lb, beta_buf, ctypes.c_void_p(dD), lc,
                ctypes.c_void_p(dD), ld, ctypes.byref(algo),
                ctypes.c_void_p(dW), ws_size, None)
            drv.sync()
            out2 = bytearray(m * n * itemsize)
            drv.d2h(out2, dD)

            vals = decode_f32(bytes(out), dtype)
            return {
                "matmul_rc": rc,
                "matmul_rc_rerun": rc2,
                "output": bytes(out),
                "values": vals,
                "rerun_identical": bytes(out) == bytes(out2),
                "heur": heur,
            }
        finally:
            for p in (dA, dB, dD, dW):
                if p:
                    drv.free(p)
            for x in (la, lb, lc, ld):
                if x:
                    self.seg.lt.cublasLtMatrixLayoutDestroy()(x)
            if desc:
                self.seg.lt.cublasLtMatmulDescDestroy()(desc)

    def _stat(self, values: Sequence[float]) -> Dict[str, float]:
        total = math.fsum(values)
        n = len(values) or 1
        mx = max((abs(v) for v in values), default=0.0)
        l2 = math.sqrt(math.fsum(v * v for v in values))
        return {"sum": total, "mean": total / n, "max_abs": mx, "l2": l2}


# ── 用例目录驱动的执行器 ─────────────────────────────────────────────────
def _case_isolation(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """隔离与符号归属检查（防假绿的核心检查项）。

    判据语义（SA-0018 · 绝对化，与拓扑无关）：
      * ``own_*``          —— 被调用的符号落在本侧加载的文件里；
      * ``lt_bound_via_cublas`` —— cuBLAS 侧触达的 Lt **不是官方原件**
        （M0 拓扑是 DT_NEEDED 直连本侧副本；M2 桩拓扑是转发层经改名副本）；
      * ``official_leak_count`` —— 进程里混进的官方原件个数（必须为 0）；
      * ``isolation_problem_count`` —— 上述判据的总问题数（必须为 0）。
    """
    seg = runner.seg
    own = seg.ownership
    out: List[Tuple[str, str, Any]] = []
    out.append(err("rc", seg.ensure_handle()))
    out.append(num("own_lt_matmul", 1 if own.get("cublasLtMatmul", {}).get("owned_by_under_test") else 0))
    out.append(num("own_lt_heuristic",
                   1 if own.get("cublasLtMatmulAlgoGetHeuristic", {}).get("owned_by_under_test") else 0))
    out.append(num("own_lt_algo_cfg",
                   1 if own.get("cublasLtMatmulAlgoConfigGetAttribute", {}).get("owned_by_under_test") else 0))
    out.append(num("own_cublas_create",
                   1 if own.get("cublasCreate_v2", {}).get("owned_by_under_test") else 0))
    out.append(num("lt_bound_via_cublas",
                   1 if seg.lt_binding_isolated() else 0))
    out.append(num("official_leak_count", len(seg.official_leaks())))
    out.append(num("isolation_problem_count", len(seg.isolation_problems())))
    return out


def _case_lt_version(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    seg = runner.seg
    v = seg.lt.cublasLtGetVersion()()
    return [
        err("rc", 0),
        num("lt_version", v),
        inf("lt_cudart_version", seg.lt.cublasLtGetCudartVersion()()),
    ]


def _case_heuristic(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    cfg = runner.cfg_by_id[spec["config"]]
    h = runner.heuristic(cfg)
    out: List[Tuple[str, str, Any]] = [err("rc", h["rc"])]
    out.append(num("returned_count", len(h["results"])))
    if h["results"]:
        a0 = h["results"][0]
        out.append(num("algo0_id", a0["config"]["id"]))
        out.append(num("algo0_tile_id", a0["config"]["tile_id"]))
        out.append(num("algo0_splitk_num", a0["config"]["splitk_num"]))
        out.append(num("algo0_reduction_scheme", a0["config"]["reduction_scheme"]))
        out.append(num("algo0_cta_swizzling", a0["config"]["cta_swizzling"]))
        out.append(num("algo0_custom_option", a0["config"]["custom_option"]))
        out.append(num("algo0_stages_id", a0["config"]["stages_id"]))
        out.append(num("algo0_inner_shape_id", a0["config"]["inner_shape_id"]))
        out.append(num("algo0_cluster_shape_id", a0["config"]["cluster_shape_id"]))
        out.append(num("algo0_workspace_size", a0["workspaceSize"]))
        out.append(err("algo0_state", a0["state"]))
        out.append(num("algo0_waves_count", a0["wavesCount"]))
        out.append(inf("algo0_blob", {"sha256": a0["algo_blob_sha256"],
                                      "len": LT_ALGO_SIZE}))
        out.append(strv("results_canon", ";".join(r["canon"] for r in h["results"])))
    else:
        for name in ("algo0_id", "algo0_tile_id", "algo0_splitk_num", "algo0_reduction_scheme",
                     "algo0_cta_swizzling", "algo0_custom_option", "algo0_stages_id",
                     "algo0_inner_shape_id", "algo0_cluster_shape_id", "algo0_workspace_size",
                     "algo0_waves_count"):
            out.append(num(name, -1))
        out.append(err("algo0_state", -1))
        out.append(inf("algo0_blob", None))
        out.append(strv("results_canon", ""))
    return out


def _sha(value: bytes) -> Dict[str, Any]:
    """sha256 摘要（给 informational 检查项用：只记录，不判定）。"""
    return {"sha256": hashlib.sha256(value).hexdigest(), "len": len(value)}


def _case_gemm(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    cfg = runner.cfg_by_id[spec["config"]]
    g = runner.gemm(cfg)
    out: List[Tuple[str, str, Any]] = [err("matmul_rc", g["matmul_rc"])]
    out.append(err("heur_rc", g["heur"]["rc"]))
    out.append(num("algo_count", len(g["heur"]["results"])))
    if g.get("output") is None:
        out.append(inf("output", None))
        out.append(num("out_sum", 0.0))
        out.append(num("out_mean", 0.0))
        out.append(num("out_max_abs", 0.0))
        out.append(num("out_l2", 0.0))
        out.append(num("rerun_identical", 0))
        return out
    st = runner._stat(g["values"])
    out.append(inf("output", _sha(g["output"])))
    out.append(num("out_sum", st["sum"]))
    out.append(num("out_mean", st["mean"]))
    out.append(num("out_max_abs", st["max_abs"]))
    out.append(num("out_l2", st["l2"]))
    out.append(num("rerun_identical", 1 if g.get("rerun_identical") else 0))
    return out


def _case_gemm_cpu_ref(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """小形状 + 主机 CPU 参考实现 → 验证 GPU 结果**真的对**（而不只是两侧一致）。"""
    cfg = runner.cfg_by_id[spec["config"]]
    g = runner.gemm(cfg)
    out: List[Tuple[str, str, Any]] = [err("matmul_rc", g["matmul_rc"])]
    out.append(err("heur_rc", g["heur"]["rc"]))
    if g.get("output") is None:
        out.append(num("cpu_ref_max_abs_diff", -1.0))
        out.append(num("cpu_ref_max_rel_diff", -1.0))
        out.append(inf("output", None))
        return out
    m, n, k = int(cfg["m"]), int(cfg["n"]), int(cfg["k"])
    _a, _b, log_a, log_b = build_inputs(cfg)
    vals = g["values"]
    lay = resolve_layout(cfg)
    # 输出矩阵 D：m×n，按 lay["d"] 的存储顺序取值
    dvals: List[float] = [0.0] * (m * n)
    for r in range(m):
        for c in range(n):
            idx = _stored_index(lay["order"], lay["d"]["ld"], r, c)
            dvals[r * n + c] = vals[idx]
    max_abs = 0.0
    max_rel = 0.0
    for i in range(m):
        for j in range(n):
            ref = math.fsum(log_a[i * k + p] * log_b[p * n + j] for p in range(k))
            got = dvals[i * n + j]
            diff = abs(ref - got)
            max_abs = max(max_abs, diff)
            denom = max(abs(ref), 1e-30)
            max_rel = max(max_rel, diff / denom)
    out.append(num("cpu_ref_max_abs_diff", max_abs))
    out.append(num("cpu_ref_max_rel_diff", max_rel))
    out.append(inf("output", _sha(g["output"])))
    return out


def _case_cublas_handle(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    seg = runner.seg
    h = ctypes.c_void_p(0)
    rc = seg.cublas.cublasCreate_v2()(ctypes.byref(h))
    rc2 = -1
    version = 0
    rc_ver = -1
    if rc == 0:
        v = ctypes.c_int(0)
        rc_ver = seg.cublas.cublasGetVersion_v2()(h, ctypes.byref(v))
        version = v.value
        rc2 = seg.cublas.cublasDestroy_v2()(h)
    return [
        err("rc", rc),
        err("destroy_rc", rc2),
        err("version_rc", rc_ver),
        num("handle_nonnull", 1 if (rc == 0 and h.value) else 0),
        num("cublas_version", version),
    ]


def _case_cublas_sgemm(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """经典 API：cublasSgemm（列主序约定）—— 覆盖 PyTorch 也会走的 cublasCreate_v2 链路。"""
    seg = runner.seg
    cfg = runner.cfg_by_id[spec["config"]]
    m = n = k = int(cfg.get("m", 256))
    h = ctypes.c_void_p(0)
    rc = seg.cublas.cublasCreate_v2()(ctypes.byref(h))
    out: List[Tuple[str, str, Any]] = [err("rc", rc)]
    if rc != 0:
        out.append(err("matmul_rc", -1))
        out.append(inf("output", None))
        out.append(num("out_sum", 0.0))
        out.append(num("out_max_abs", 0.0))
        return out
    # 列主序：A(m×k) lda=m，B(k×n) ldb=k，C(m×n) ldc=m
    a = [_element(i) for i in range(m * k)]
    b = [_element(i) for i in range(k * n)]
    drv = seg.driver
    dA = drv.alloc(m * k * 4)
    dB = drv.alloc(k * n * 4)
    dC = drv.alloc(m * n * 4)
    try:
        drv.h2d(dA, struct.pack(f"<{m * k}f", *a))
        drv.h2d(dB, struct.pack(f"<{k * n}f", *b))
        drv.h2d(dC, b"\x00" * (m * n * 4))
        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)
        rc2 = seg.cublas.cublasSgemm_v2()(
            h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
            ctypes.byref(alpha), ctypes.c_void_p(dA), m,
            ctypes.c_void_p(dB), k,
            ctypes.byref(beta), ctypes.c_void_p(dC), m)
        drv.sync()
        outb = bytearray(m * n * 4)
        drv.d2h(outb, dC)
        vals = list(struct.unpack(f"<{m * n}f", bytes(outb)))
        out.append(err("matmul_rc", rc2))
        out.append(inf("output", _sha(bytes(outb))))
        out.append(num("out_sum", math.fsum(vals)))
        out.append(num("out_max_abs", max((abs(v) for v in vals), default=0.0)))
        seg.cublas.cublasDestroy_v2()(h)
        return out
    finally:
        drv.free(dA)
        drv.free(dB)
        drv.free(dC)


def _classic_col_major_pack(rows: int, cols: int, ld: int, seed: int) -> List[float]:
    """**列主序**打包（经典 cuBLAS API 的约定）。

    线性下标 = 列 * ld + 行。

    ``seed`` 让每一批用**不同的数据** —— 否则「stride 写错」这个 bug
    在差分里根本看不出来（所有批次都算同一个矩阵，两侧照样一致）。
    """
    buf = [0.0] * (cols * ld)
    for r in range(rows):
        for c in range(cols):
            buf[c * ld + r] = _element(seed + r * cols + c)
    return buf


def _case_cublas_sgemm_strided_batched(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """经典 API：cublasSgemmStridedBatched（批量 GEMM · 列主序）。

    ⚠️ stride 的单位是**元素个数**（官方公开文档："the stride between two
    consecutive matrices"）—— 不是字节。
    """
    seg = runner.seg
    cfg = runner.cfg_by_id[spec["config"]]
    m = int(cfg.get("m", 64))
    n = int(cfg.get("n", 48))
    k = int(cfg.get("k", 32))
    batch_count = int(cfg.get("batch_count", 2))
    trans_a = cfg.get("trans_a", "n") == "t"
    trans_b = cfg.get("trans_b", "n") == "t"

    h = ctypes.c_void_p(0)
    rc = seg.cublas.cublasCreate_v2()(ctypes.byref(h))
    out: List[Tuple[str, str, Any]] = [err("rc", rc)]
    if rc != 0:
        out.append(err("matmul_rc", -1))
        out.append(inf("output", None))
        out.append(num("out_sum", 0.0))
        out.append(num("out_max_abs", 0.0))
        return out

    # 存储形状（列主序）：A 是 m×k 或 k×m，B 是 k×n 或 n×k，C 是 m×n。
    a_rows, a_cols = (k, m) if trans_a else (m, k)
    b_rows, b_cols = (n, k) if trans_b else (k, n)
    lda = a_rows + int(cfg.get("lda_extra", 0))
    ldb = b_rows + int(cfg.get("ldb_extra", 0))
    ldc = m + int(cfg.get("ldc_extra", 0))
    stride_a = lda * a_cols
    stride_b = ldb * b_cols
    stride_c = ldc * n

    a_elems = (batch_count - 1) * stride_a + a_cols * lda
    b_elems = (batch_count - 1) * stride_b + b_cols * ldb
    c_elems = (batch_count - 1) * stride_c + n * ldc

    a_buf = [0.0] * a_elems
    b_buf = [0.0] * b_elems
    c_buf = [0.0] * c_elems
    for i in range(batch_count):
        for j, v in enumerate(_classic_col_major_pack(a_rows, a_cols, lda, 1000 * (i + 1))):
            a_buf[i * stride_a + j] = v
        for j, v in enumerate(_classic_col_major_pack(b_rows, b_cols, ldb, 2000 * (i + 1))):
            b_buf[i * stride_b + j] = v
        for j, v in enumerate(_classic_col_major_pack(m, n, ldc, 3000 * (i + 1))):
            c_buf[i * stride_c + j] = v

    drv = seg.driver
    dA = dB = dC = 0
    try:
        dA = drv.alloc(len(a_buf) * 4)
        dB = drv.alloc(len(b_buf) * 4)
        dC = drv.alloc(len(c_buf) * 4)
        drv.h2d(dA, struct.pack(f"<{len(a_buf)}f", *a_buf))
        drv.h2d(dB, struct.pack(f"<{len(b_buf)}f", *b_buf))
        drv.h2d(dC, struct.pack(f"<{len(c_buf)}f", *c_buf))
        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)
        rc2 = seg.cublas.cublasSgemmStridedBatched()(
            h,
            CUBLAS_OP_T if trans_a else CUBLAS_OP_N,
            CUBLAS_OP_T if trans_b else CUBLAS_OP_N,
            m, n, k,
            ctypes.byref(alpha), ctypes.c_void_p(dA), lda, stride_a,
            ctypes.c_void_p(dB), ldb, stride_b,
            ctypes.byref(beta), ctypes.c_void_p(dC), ldc, stride_c,
            batch_count)
        drv.sync()
        outb = bytearray(len(c_buf) * 4)
        drv.d2h(outb, dC)
        vals = list(struct.unpack(f"<{len(c_buf)}f", bytes(outb)))
        out.append(err("matmul_rc", rc2))
        out.append(inf("output", _sha(bytes(outb))))
        out.append(num("out_sum", math.fsum(vals)))
        out.append(num("out_max_abs", max((abs(v) for v in vals), default=0.0)))
        seg.cublas.cublasDestroy_v2()(h)
        return out
    finally:
        drv.free(dA)
        drv.free(dB)
        drv.free(dC)


def _case_cublas_sgemv(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """经典 API：cublasSgemv_v2（GEMV · 列主序）。

    ⚠️ **反直觉行为（官方实测，CUDA 13.0）**：A 在两种 trans 下**都是**
       m×n 的列主序矩阵（lda ≥ m）；trans == T 时**归约长度是 m、输出长度是 n**
       （x 长度 m、y 长度 n）—— 与 trans == N 相比 **m / n 的角色互换**。
    """
    seg = runner.seg
    cfg = runner.cfg_by_id[spec["config"]]
    m = int(cfg.get("m", 64))
    n = int(cfg.get("n", 48))
    trans = cfg.get("trans", "n") == "t"
    lda = m + int(cfg.get("lda_extra", 0))
    x_len = m if trans else n
    y_len = n if trans else m

    h = ctypes.c_void_p(0)
    rc = seg.cublas.cublasCreate_v2()(ctypes.byref(h))
    out: List[Tuple[str, str, Any]] = [err("rc", rc)]
    if rc != 0:
        out.append(err("matmul_rc", -1))
        out.append(inf("output", None))
        out.append(num("out_sum", 0.0))
        out.append(num("out_max_abs", 0.0))
        return out

    a_buf = _classic_col_major_pack(m, n, lda, 11)
    x_buf = [_element(77 + i) for i in range(x_len)]
    y_buf = [_element(99 + i) for i in range(y_len)]

    drv = seg.driver
    dA = dX = dY = 0
    try:
        dA = drv.alloc(len(a_buf) * 4)
        dX = drv.alloc(len(x_buf) * 4)
        dY = drv.alloc(len(y_buf) * 4)
        drv.h2d(dA, struct.pack(f"<{len(a_buf)}f", *a_buf))
        drv.h2d(dX, struct.pack(f"<{len(x_buf)}f", *x_buf))
        drv.h2d(dY, struct.pack(f"<{len(y_buf)}f", *y_buf))
        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)
        rc2 = seg.cublas.cublasSgemv_v2()(
            h, CUBLAS_OP_T if trans else CUBLAS_OP_N, m, n,
            ctypes.byref(alpha), ctypes.c_void_p(dA), lda,
            ctypes.c_void_p(dX), 1,
            ctypes.byref(beta), ctypes.c_void_p(dY), 1)
        drv.sync()
        outb = bytearray(len(y_buf) * 4)
        drv.d2h(outb, dY)
        vals = list(struct.unpack(f"<{len(y_buf)}f", bytes(outb)))
        out.append(err("matmul_rc", rc2))
        out.append(inf("output", _sha(bytes(outb))))
        out.append(num("out_sum", math.fsum(vals)))
        out.append(num("out_max_abs", max((abs(v) for v in vals), default=0.0)))
        seg.cublas.cublasDestroy_v2()(h)
        return out
    finally:
        drv.free(dA)
        drv.free(dX)
        drv.free(dY)


def _case_err_layout_zero_rows(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    lay = ctypes.c_void_p(0)
    rc = runner.seg.lt.cublasLtMatrixLayoutCreate()(ctypes.byref(lay), CUDA_R_32F, 0, 16, 16)
    out = [err("rc", rc)]
    if rc == 0 and lay:
        runner.seg.lt.cublasLtMatrixLayoutDestroy()(lay)
    return out


def _case_err_layout_bad_ld(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    lay = ctypes.c_void_p(0)
    rc = runner.seg.lt.cublasLtMatrixLayoutCreate()(ctypes.byref(lay), CUDA_R_32F, 16, 16, 8)
    out = [err("rc", rc)]
    if rc == 0 and lay:
        runner.seg.lt.cublasLtMatrixLayoutDestroy()(lay)
    return out


def _case_err_desc_bad_compute_type(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    desc = ctypes.c_void_p(0)
    rc = runner.seg.lt.cublasLtMatmulDescCreate()(ctypes.byref(desc), 9999, CUDA_R_32F)
    out = [err("rc", rc)]
    if rc == 0 and desc:
        runner.seg.lt.cublasLtMatmulDescDestroy()(desc)
    return out


def _case_err_desc_set_attr_bad_size(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    desc = ctypes.c_void_p(0)
    rc0 = runner.seg.lt.cublasLtMatmulDescCreate()(ctypes.byref(desc), CUBLAS_COMPUTE_32F, CUDA_R_32F)
    if rc0 != 0 or not desc:
        return [err("rc", rc0)]
    v = ctypes.c_int32(CUBLAS_COMPUTE_32F)
    rc = runner.seg.lt.cublasLtMatmulDescSetAttribute()(
        desc, CUBLASLT_MATMUL_DESC_COMPUTE_TYPE, ctypes.byref(v), 8)  # 尺寸错误：应为 4
    runner.seg.lt.cublasLtMatmulDescDestroy()(desc)
    return [err("rc", rc)]


def _case_err_pref_set_attr_bad_size(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    pref = ctypes.c_void_p(0)
    rc0 = runner.seg.lt.cublasLtMatmulPreferenceCreate()(ctypes.byref(pref))
    if rc0 != 0 or not pref:
        return [err("rc", rc0)]
    v = ctypes.c_uint64(1 << 20)
    rc = runner.seg.lt.cublasLtMatmulPreferenceSetAttribute()(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, ctypes.byref(v), 4)  # 尺寸错误：应为 8
    runner.seg.lt.cublasLtMatmulPreferenceDestroy()(pref)
    return [err("rc", rc)]


def _case_err_layout_set_attr_bad_size(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    lay = ctypes.c_void_p(0)
    rc0 = runner.seg.lt.cublasLtMatrixLayoutCreate()(ctypes.byref(lay), CUDA_R_32F, 16, 16, 16)
    if rc0 != 0 or not lay:
        return [err("rc", rc0)]
    v = ctypes.c_int32(CUBLASLT_ORDER_ROW)
    rc = runner.seg.lt.cublasLtMatrixLayoutSetAttribute()(
        lay, CUBLASLT_MATRIX_LAYOUT_ORDER, ctypes.byref(v), 8)  # 尺寸错误：应为 4
    runner.seg.lt.cublasLtMatrixLayoutDestroy()(lay)
    return [err("rc", rc)]


def _case_err_matmul_null_handle(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """NULL cuBLASLt handle 调用 cublasLtMatmul。

    ⚠️ 官方在「描述符为 NULL」时会**段错误**（实测，进程直接挂掉），
    所以本轮**不**把 desc=NULL 纳入用例 —— 差分测试不能包含让进程崩溃的输入。
    这里改测 NULL handle（应当返回 NOT_INITIALIZED 之类的错误码，而不是崩）。
    """
    cfg = runner.cfg_by_id[spec["config"]]
    lay = resolve_layout(cfg)
    rc_a, la = runner._layout(lay["a"]["rows"], lay["a"]["cols"], lay["a"]["ld"], "fp32", lay["order"])
    rc_b, lb = runner._layout(lay["b"]["rows"], lay["b"]["cols"], lay["b"]["ld"], "fp32", lay["order"])
    rc_c, lc = runner._layout(lay["c"]["rows"], lay["c"]["cols"], lay["c"]["ld"], "fp32", lay["order"])
    if any(x != 0 for x in (rc_a, rc_b, rc_c)):
        return [err("rc", -1)]
    rc_d, desc = runner._desc(cfg)
    alpha = ctypes.c_float(1.0)
    beta = ctypes.c_float(0.0)
    algo = _LtAlgo()
    rc = runner.seg.lt.cublasLtMatmul()(
        None, desc, ctypes.byref(alpha), None, la,
        None, lb, ctypes.byref(beta), None, lc,
        None, lc, ctypes.byref(algo), None, 0, None)
    for x in (la, lb, lc):
        if x:
            runner.seg.lt.cublasLtMatrixLayoutDestroy()(x)
    if desc:
        runner.seg.lt.cublasLtMatmulDescDestroy()(desc)
    return [err("rc", rc)]


def _case_err_heuristic_shape_mismatch(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """A 是 m×k、B 是 (k+1)×n —— 形状不匹配时的官方行为。"""
    cfg = dict(runner.cfg_by_id[spec["config"]])
    cfg["k"] = int(cfg["k"]) + 1
    h = runner.heuristic(cfg)
    return [err("rc", h["rc"]), num("returned_count", len(h["results"]))]


def _case_err_destroy_null(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    rc = runner.seg.lt.cublasLtMatmulDescDestroy()(None)
    return [err("rc", rc)]


# ── SA-0072 · 夯实已实现的 CUDA-X（T-harden-cudax-implemented）──────────────
#
# 下面这组用例针对 nm 实测的 T（自研强定义）符号补差分背书。错误路径的期望码
# 全部来自 SA-0072 的官方 survey（每个探测独立子进程，确认官方不段错误）。
# 关键前提（读 src 确认）：我们的实现一律「不满足准入就原样转发官方」
# （ADR-003 §2.2 / cublas_sgemm_v2.cc TryBuildLocalProblem / cudnn_backend_execute.cc
#  ForwardToOfficial）→ 错误路径转发官方、返回官方码、**不会段错误** → 可安全入差分。

def _case_cublas_sgemm_ab(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """经典 cublasSgemm_v2 · alpha≠1 / beta≠0 / C 预置非零（夯实 scale+accumulate 路径）。

    既有 cublas.sgemm_256 只用 alpha=1 / beta=0 / C 全零 —— **beta 分支**
    （D = alpha·op(A)op(B) + beta·C_in，经典 API 是 in-place：C 既是输入也是输出）
    从没被覆盖。本用例把 C 预置成非零、alpha=2.5 / beta=0.5，专门验证我们内核
    「读旧 C + 缩放 + 累加」是否正确（beta 处理错了会立刻被差分抓到）。
    数值走 models.cublas_lt_gemm.fp32 档（rtol=1e-5, atol=1e-4）：覆盖 fp32 GEMM
    实测 2 ulp ≈ 1.3e-7 的累加顺序差，又不至于宽到掩盖真错误（AGENTS.md §7.3）。
    """
    seg = runner.seg
    cfg = runner.cfg_by_id[spec["config"]]
    m = n = k = int(cfg.get("m", 256))
    alpha = float(spec.get("alpha", 2.5))
    beta = float(spec.get("beta", 0.5))
    h = ctypes.c_void_p(0)
    rc = seg.cublas.cublasCreate_v2()(ctypes.byref(h))
    out: List[Tuple[str, str, Any]] = [err("rc", rc)]
    if rc != 0:
        out.append(err("matmul_rc", -1))
        out.append(inf("output", None))
        out.append(num("out_sum", 0.0))
        out.append(num("out_max_abs", 0.0))
        return out
    a = [_element(i) for i in range(m * k)]
    b = [_element(i) for i in range(k * n)]
    c0 = [_element(50000 + i) for i in range(m * n)]
    drv = seg.driver
    dA = drv.alloc(m * k * 4)
    dB = drv.alloc(k * n * 4)
    dC = drv.alloc(m * n * 4)
    try:
        drv.h2d(dA, struct.pack(f"<{m * k}f", *a))
        drv.h2d(dB, struct.pack(f"<{k * n}f", *b))
        drv.h2d(dC, struct.pack(f"<{m * n}f", *c0))
        alp = ctypes.c_float(alpha)
        bet = ctypes.c_float(beta)
        rc2 = seg.cublas.cublasSgemm_v2()(
            h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
            ctypes.byref(alp), ctypes.c_void_p(dA), m,
            ctypes.c_void_p(dB), k,
            ctypes.byref(bet), ctypes.c_void_p(dC), m)
        drv.sync()
        outb = bytearray(m * n * 4)
        drv.d2h(outb, dC)
        vals = list(struct.unpack(f"<{m * n}f", bytes(outb)))
        out.append(err("matmul_rc", rc2))
        out.append(inf("output", _sha(bytes(outb))))
        out.append(num("out_sum", math.fsum(vals)))
        out.append(num("out_max_abs", max((abs(v) for v in vals), default=0.0)))
        seg.cublas.cublasDestroy_v2()(h)
        return out
    finally:
        drv.free(dA)
        drv.free(dB)
        drv.free(dC)


def _case_cublas_sgemv_beta(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """经典 cublasSgemv_v2 · beta≠0 / y 预置非零（夯实 GEMV 的 beta 路径）。

    既有 cublas.sgemv_n/t 都用 beta=0（y 被整体覆盖）→ beta 分支没覆盖。
    本用例 beta=0.5、y 预置非零：y_final = alpha·op(A)·x + beta·y_in。
    """
    seg = runner.seg
    cfg = runner.cfg_by_id[spec["config"]]
    m = int(cfg.get("m", 64))
    n = int(cfg.get("n", 48))
    trans = cfg.get("trans", "n") == "t"
    beta = float(spec.get("beta", 0.5))
    lda = m + int(cfg.get("lda_extra", 0))
    x_len = m if trans else n
    y_len = n if trans else m
    h = ctypes.c_void_p(0)
    rc = seg.cublas.cublasCreate_v2()(ctypes.byref(h))
    out: List[Tuple[str, str, Any]] = [err("rc", rc)]
    if rc != 0:
        out.append(err("matmul_rc", -1))
        out.append(inf("output", None))
        out.append(num("out_sum", 0.0))
        out.append(num("out_max_abs", 0.0))
        return out
    a_buf = _classic_col_major_pack(m, n, lda, 11)
    x_buf = [_element(77 + i) for i in range(x_len)]
    y_buf = [_element(9900 + i) for i in range(y_len)]
    drv = seg.driver
    dA = dX = dY = 0
    try:
        dA = drv.alloc(len(a_buf) * 4)
        dX = drv.alloc(len(x_buf) * 4)
        dY = drv.alloc(len(y_buf) * 4)
        drv.h2d(dA, struct.pack(f"<{len(a_buf)}f", *a_buf))
        drv.h2d(dX, struct.pack(f"<{len(x_buf)}f", *x_buf))
        drv.h2d(dY, struct.pack(f"<{len(y_buf)}f", *y_buf))
        alp = ctypes.c_float(1.0)
        bet = ctypes.c_float(beta)
        rc2 = seg.cublas.cublasSgemv_v2()(
            h, CUBLAS_OP_T if trans else CUBLAS_OP_N, m, n,
            ctypes.byref(alp), ctypes.c_void_p(dA), lda,
            ctypes.c_void_p(dX), 1,
            ctypes.byref(bet), ctypes.c_void_p(dY), 1)
        drv.sync()
        outb = bytearray(len(y_buf) * 4)
        drv.d2h(outb, dY)
        vals = list(struct.unpack(f"<{len(y_buf)}f", bytes(outb)))
        out.append(err("matmul_rc", rc2))
        out.append(inf("output", _sha(bytes(outb))))
        out.append(num("out_sum", math.fsum(vals)))
        out.append(num("out_max_abs", max((abs(v) for v in vals), default=0.0)))
        seg.cublas.cublasDestroy_v2()(h)
        return out
    finally:
        drv.free(dA)
        drv.free(dX)
        drv.free(dY)


def _case_err_cublas_sgemm_params(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cublasSgemm_v2 错误路径（官方实测码 · SA-0072 survey，全部确认官方不崩）。

    覆盖任务要求的三类：出参 NULL / 非法 enum / 两个同时非法。
    我们的实现对这些都「原样转发官方」→ 返回官方码 → 不段错误。
    """
    seg = runner.seg
    cb = seg.cublas
    h = ctypes.c_void_p(0)
    rc = cb.cublasCreate_v2()(ctypes.byref(h))
    out: List[Tuple[str, str, Any]] = [err("rc", rc)]
    if rc != 0:
        return out
    drv = seg.driver
    m = n = k = 16
    dA = drv.alloc(m * k * 4)
    dB = drv.alloc(k * n * 4)
    dC = drv.alloc(m * n * 4)
    for d, sz in ((dA, m * k * 4), (dB, k * n * 4), (dC, m * n * 4)):
        drv.h2d(d, b"\x00" * sz)
    alp = ctypes.c_float(1.0)
    bet = ctypes.c_float(0.0)
    f = cb.cublasSgemm_v2()
    NUL = ctypes.c_void_p(0)
    A_, B_, C_ = ctypes.c_void_p(dA), ctypes.c_void_p(dB), ctypes.c_void_p(dC)
    al, be = ctypes.byref(alp), ctypes.byref(bet)
    out.append(err("null_handle_rc", f(NUL, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, al, A_, m, B_, k, be, C_, m)))
    out.append(err("null_alpha_rc", f(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, NUL, A_, m, B_, k, be, C_, m)))
    out.append(err("null_beta_rc", f(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, al, A_, m, B_, k, NUL, C_, m)))
    out.append(err("null_a_rc", f(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, al, NUL, m, B_, k, be, C_, m)))
    out.append(err("null_b_rc", f(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, al, A_, m, NUL, k, be, C_, m)))
    out.append(err("null_c_rc", f(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, al, A_, m, B_, k, be, NUL, m)))
    out.append(err("bad_transa_rc", f(h, 99, CUBLAS_OP_N, m, n, k, al, A_, m, B_, k, be, C_, m)))
    out.append(err("bad_transb_rc", f(h, CUBLAS_OP_N, 99, m, n, k, al, A_, m, B_, k, be, C_, m)))
    out.append(err("double_invalid_rc", f(h, 99, CUBLAS_OP_N, m, n, k, al, A_, m, B_, k, be, NUL, m)))
    out.append(err("neg_lda_rc", f(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, al, A_, -1, B_, k, be, C_, m)))
    drv.free(dA)
    drv.free(dB)
    drv.free(dC)
    cb.cublasDestroy_v2()(h)
    return out


def _case_err_cublas_sgemv_params(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cublasSgemv_v2 错误路径（官方实测 · SA-0072 survey）。

    ⚠️ 反直觉（官方实测）：trans=99（非法 enum）→ **SUCCESS(0)**，官方在 GEMV 上
    **不校验 trans**；我们同样原样转发 → 返回 0。NULL handle → 1；y=NULL → 7。
    """
    seg = runner.seg
    cb = seg.cublas
    h = ctypes.c_void_p(0)
    rc = cb.cublasCreate_v2()(ctypes.byref(h))
    out: List[Tuple[str, str, Any]] = [err("rc", rc)]
    if rc != 0:
        return out
    drv = seg.driver
    m = n = 16
    dA = drv.alloc(m * n * 4)
    dX = drv.alloc(m * 4)
    dY = drv.alloc(n * 4)
    for d, sz in ((dA, m * n * 4), (dX, m * 4), (dY, n * 4)):
        drv.h2d(d, b"\x00" * sz)
    alp = ctypes.c_float(1.0)
    bet = ctypes.c_float(0.0)
    f = cb.cublasSgemv_v2()
    NUL = ctypes.c_void_p(0)
    dA_, dX_, dY_ = ctypes.c_void_p(dA), ctypes.c_void_p(dX), ctypes.c_void_p(dY)
    al, be = ctypes.byref(alp), ctypes.byref(bet)
    out.append(err("null_handle_rc", f(NUL, CUBLAS_OP_N, m, n, al, dA_, m, dX_, 1, be, dY_, 1)))
    out.append(err("bad_trans_rc", f(h, 99, m, n, al, dA_, m, dX_, 1, be, dY_, 1)))
    out.append(err("null_y_rc", f(h, CUBLAS_OP_N, m, n, al, dA_, m, dX_, 1, be, NUL, 1)))
    drv.free(dA)
    drv.free(dX)
    drv.free(dY)
    cb.cublasDestroy_v2()(h)
    return out


def _case_err_cublas_sbatch_params(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cublasSgemmStridedBatched 错误路径（官方实测 · SA-0072 survey）。

    ⚠️ 反直觉（官方实测）：batch_count=0 → **SUCCESS(0)**（0 批是合法空操作）；
    我们同样原样转发 → 返回 0。NULL handle → 1；transa=99 → 7（参数 1）。
    """
    seg = runner.seg
    cb = seg.cublas
    h = ctypes.c_void_p(0)
    rc = cb.cublasCreate_v2()(ctypes.byref(h))
    out: List[Tuple[str, str, Any]] = [err("rc", rc)]
    if rc != 0:
        return out
    drv = seg.driver
    m = n = k = 16
    batch = 2
    stride_a = m * k
    stride_b = k * n
    stride_c = m * n
    dA = drv.alloc(m * k * 4 * batch)
    dB = drv.alloc(k * n * 4 * batch)
    dC = drv.alloc(m * n * 4 * batch)
    for d, sz in ((dA, m * k * 4 * batch), (dB, k * n * 4 * batch), (dC, m * n * 4 * batch)):
        drv.h2d(d, b"\x00" * sz)
    alp = ctypes.c_float(1.0)
    bet = ctypes.c_float(0.0)
    f = cb.cublasSgemmStridedBatched()
    NUL = ctypes.c_void_p(0)
    dA_, dB_, dC_ = ctypes.c_void_p(dA), ctypes.c_void_p(dB), ctypes.c_void_p(dC)
    al, be = ctypes.byref(alp), ctypes.byref(bet)
    out.append(err("null_handle_rc", f(NUL, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, al, dA_, m, stride_a, dB_, k, stride_b, be, dC_, m, stride_c, batch)))
    out.append(err("zero_batch_rc", f(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, al, dA_, m, stride_a, dB_, k, stride_b, be, dC_, m, stride_c, 0)))
    out.append(err("bad_transa_rc", f(h, 99, CUBLAS_OP_N, m, n, k, al, dA_, m, stride_a, dB_, k, stride_b, be, dC_, m, stride_c, batch)))
    drv.free(dA)
    drv.free(dB)
    drv.free(dC)
    cb.cublasDestroy_v2()(h)
    return out


def _case_err_cublas_handle_null(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cublas handle 生命周期的 NULL/边界路径（官方实测 · SA-0072 survey，多处反直觉）。

    · cublasCreate_v2(NULL)   → 7 (INVALID_VALUE)
    · cublasDestroy_v2(NULL)  → **1 (NOT_INITIALIZED)** —— 不是 0！（反直觉）
    · cublasGetVersion_v2(NULL,&v) → **0 (SUCCESS) 且真把版本写进 v** ——
      官方在 GetVersion 上**不校验 handle**（反直觉）；我们原样转发 → 同样 0 + 写值。
    """
    seg = runner.seg
    cb = seg.cublas
    out: List[Tuple[str, str, Any]] = []
    out.append(err("rc", cb.cublasCreate_v2()(None)))
    out.append(err("destroy_null_rc", cb.cublasDestroy_v2()(None)))
    v = ctypes.c_int(0)
    out.append(err("getversion_null_rc", cb.cublasGetVersion_v2()(None, ctypes.byref(v))))
    out.append(num("getversion_null_val", v.value))
    return out


def _case_lt_desc_pref_layout_destroy(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cuBLASLt desc/pref/layout 生命周期：有效 创建→销毁 + NULL 销毁（成功路径）。

    夯实三个 T 符号：MatmulDescDestroy / MatmulPreferenceDestroy / MatrixLayoutDestroy。
    官方实测（SA-0072 survey）：有效 destroy→0；**三者 NULL destroy 都→0**（与
    edge.destroy_null 钉的 MatmulDescDestroy(NULL)→0 一致的反直觉行为）。
    注：这三个 Destroy 在产物里是 T 强符号但实现是薄转发壳 → 转发官方 → 返回官方码。
    """
    seg = runner.seg
    lt = seg.lt
    out: List[Tuple[str, str, Any]] = [err("rc", 0)]
    desc = ctypes.c_void_p(0)
    rc_c = lt.cublasLtMatmulDescCreate()(ctypes.byref(desc), CUBLAS_COMPUTE_32F, CUDA_R_32F)
    out.append(err("desc_create_rc", rc_c))
    out.append(err("desc_destroy_rc", lt.cublasLtMatmulDescDestroy()(desc) if desc else -1))
    pref = ctypes.c_void_p(0)
    rc_p = lt.cublasLtMatmulPreferenceCreate()(ctypes.byref(pref))
    out.append(err("pref_create_rc", rc_p))
    out.append(err("pref_destroy_rc", lt.cublasLtMatmulPreferenceDestroy()(pref) if pref else -1))
    lay = ctypes.c_void_p(0)
    rc_l = lt.cublasLtMatrixLayoutCreate()(ctypes.byref(lay), CUDA_R_32F, 16, 16, 16)
    out.append(err("layout_create_rc", rc_l))
    out.append(err("layout_destroy_rc", lt.cublasLtMatrixLayoutDestroy()(lay) if lay else -1))
    out.append(err("desc_destroy_null_rc", lt.cublasLtMatmulDescDestroy()(None)))
    out.append(err("pref_destroy_null_rc", lt.cublasLtMatmulPreferenceDestroy()(None)))
    out.append(err("layout_destroy_null_rc", lt.cublasLtMatrixLayoutDestroy()(None)))
    return out


def _case_err_lt_desc_set_attr_invalid(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cublasLtMatmulDescSetAttribute 错误路径（官方实测 · SA-0072 survey，全部 →7）。

    · NULL desc → 7 · 非法 attr(999999) → 7 · 两个同时非法(NULL+非法attr) → 7 · buf=NULL → 7。
    我们的 MatmulDescSetAttribute 是薄转发壳 → 转发官方 → 返回官方码 → 不崩。
    """
    seg = runner.seg
    lt = seg.lt
    desc = ctypes.c_void_p(0)
    rc_c = lt.cublasLtMatmulDescCreate()(ctypes.byref(desc), CUBLAS_COMPUTE_32F, CUDA_R_32F)
    out: List[Tuple[str, str, Any]] = [err("rc", rc_c)]
    if rc_c != 0 or not desc:
        return out
    v = ctypes.c_int32(CUBLAS_COMPUTE_32F)
    f = lt.cublasLtMatmulDescSetAttribute()
    out.append(err("null_desc_rc", f(None, CUBLASLT_MATMUL_DESC_COMPUTE_TYPE, ctypes.byref(v), 4)))
    out.append(err("bad_attr_rc", f(desc, 999999, ctypes.byref(v), 4)))
    out.append(err("double_invalid_rc", f(None, 999999, ctypes.byref(v), 4)))
    out.append(err("null_buf_rc", f(desc, CUBLASLT_MATMUL_DESC_COMPUTE_TYPE, None, 4)))
    lt.cublasLtMatmulDescDestroy()(desc)
    return out


def _case_err_lt_pref_set_attr_invalid(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cublasLtMatmulPreferenceSetAttribute 错误路径（官方实测 · SA-0072 survey，全部 →7）。

    · NULL pref → 7 · 非法 attr(999999) → 7 · 两个同时非法(NULL+非法attr) → 7。
    """
    seg = runner.seg
    lt = seg.lt
    pref = ctypes.c_void_p(0)
    rc_p = lt.cublasLtMatmulPreferenceCreate()(ctypes.byref(pref))
    out: List[Tuple[str, str, Any]] = [err("rc", rc_p)]
    if rc_p != 0 or not pref:
        return out
    v = ctypes.c_uint64(1 << 20)
    f = lt.cublasLtMatmulPreferenceSetAttribute()
    out.append(err("null_pref_rc", f(None, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, ctypes.byref(v), 8)))
    out.append(err("bad_attr_rc", f(pref, 999999, ctypes.byref(v), 8)))
    out.append(err("double_invalid_rc", f(None, 999999, ctypes.byref(v), 8)))
    lt.cublasLtMatmulPreferenceDestroy()(pref)
    return out


# ── SA-0081 · cublas 状态/配置族差分（SA-0076 + SA-0079 期望值转写批）──────
#
# 期望值**一律**取自两份报告的实测节（不许凭记忆/猜测，AGENTS.md §9.2.1 第 1 条）：
#   · docs/reports/surface/SA-0076.md §3（Q1–Q5：状态族 6 符号）
#   · docs/reports/surface/SA-0079.md §3（Q1–Q11：配置族 18 符号）
#
# 红线（任务书 §二.4 + §9.2.1）：
#   · 伪造句柄严禁进（官方段错误）→ 只用 NULL 与合法句柄 / 真实流；
#   · UAF 路径（Destroy 后再操作）裁掉 —— 同进程双段下内存复用可能不稳定，
#     已由单测的独立进程用例覆盖（裁剪清单见交付报告）；
#   · 改状态的用例自清理（handle 用完即 Destroy；流用完即 Destroy；
#     workspace 先 Destroy handle 再 free —— SA-0079 §3 Q9 的安全顺序）；
#   · 出参哨兵预置（「官方不写出参」与「写了 NULL/0」必须可区分）；
#   · 所有「调用 + 读出参」都先存变量再进检查项（SA-0079 §7 坑 2 求值顺序教训）。
_STATE_SENTINEL_INT = 0xAB     # int 出参哨兵（报告实测用 0xAB）
_STATE_SENTINEL_PTR = 0x1      # 指针出参哨兵（报告实测用 0x1）


def _case_state_enum_family(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cublas handle 状态 Set/Get 族的**通用**用例（家族参数来自 spec["family"]）。

    覆盖符号（8 个用例共用本实现，家族由 JSON 声明）：
      Set/GetPointerMode_v2 · Set/GetMathMode · Set/GetAtomicsMode ·
      Set/GetEmulationStrategy · Set/GetEmulationSpecialValuesSupport ·
      Set/GetFixedPointEmulationMantissaControl ·
      Set/GetFixedPointEmulationMaxMantissaBitCount ·
      Set/GetFixedPointEmulationMantissaBitOffset

    检查序列（与 cublas_cases.json 的 checks 声明**逐项一致**，由生成脚本镜像）：
      rc（create）→ 默认读 → 往返（set→get==set 值）→ [拒绝值→7 且状态保持] →
      NULL 句柄（set/get→1 且出参哨兵保持）→ NULL 出参（→7）→
      跨 handle 隔离（新 handle 读默认值）→ destroy。
    """
    fam = spec["family"]
    cb = runner.seg.cublas
    get_fn = getattr(cb, fam["get"])()
    set_fn = getattr(cb, fam["set"])()
    roundtrip = [int(v) for v in fam.get("roundtrip_values", [])]
    reject = [int(v) for v in fam.get("reject_values", [])]
    keep_val = int(fam.get("keep_val", 0))
    SENT = _STATE_SENTINEL_INT

    out: List[Tuple[str, str, Any]] = []
    h = ctypes.c_void_p(0)
    rc = cb.cublasCreate_v2()(ctypes.byref(h))
    out.append(err("rc", rc))
    ok = (rc == 0 and bool(h))
    h2 = ctypes.c_void_p(0)
    h2_ok = False
    try:
        # 默认读（出参预置哨兵：官方失败路径不写 → 哨兵保持）
        m = ctypes.c_int(SENT)
        gd_rc = get_fn(h, ctypes.byref(m)) if ok else -1
        out.append(err("get_default_rc", gd_rc))
        out.append(num("get_default_val", m.value))

        # Set→Get 往返（取值 = 报告实测「接受」集的代表子集；两侧逐值比对）
        for i, v in enumerate(roundtrip):
            s_rc = set_fn(h, v) if ok else -1
            out.append(err(f"rt{i}_set_rc", s_rc))
            m2 = ctypes.c_int(SENT)
            g2_rc = -1
            g2_val = SENT
            if ok and s_rc == 0:
                g2_rc = get_fn(h, ctypes.byref(m2))
                g2_val = m2.value
            out.append(err(f"rt{i}_get_rc", g2_rc))
            out.append(num(f"rt{i}_get_val", g2_val))

        # 拒绝路径：非法值 → 7 且**已有状态不被破坏**（官方先校验后落状态）
        if reject:
            k_rc = set_fn(h, keep_val) if ok else -1
            out.append(err("keep_set_rc", k_rc))
            for j, b in enumerate(reject):
                out.append(err(f"bad{j}_set_rc", set_fn(h, b) if ok else -1))
            m3 = ctypes.c_int(SENT)
            kg_rc = -1
            kg_val = SENT
            if ok and k_rc == 0:
                kg_rc = get_fn(h, ctypes.byref(m3))
                kg_val = m3.value
            out.append(err("keep_get_rc", kg_rc))
            out.append(num("keep_get_val", kg_val))

        # NULL 句柄：set/get → 1 且不写出参（哨兵保持，SA-0076 Q3 / SA-0079 Q11）
        out.append(err("null_set_rc", set_fn(None, 1)))
        m4 = ctypes.c_int(SENT)
        out.append(err("null_get_rc", get_fn(None, ctypes.byref(m4))))
        out.append(num("null_get_sentinel", 1 if m4.value == SENT else 0))

        # 合法句柄 + NULL 出参 → 7
        out.append(err("null_out_rc", get_fn(h, None) if ok else -1))

        # 跨 handle 隔离：新 handle 读回默认值（SA-0076 Q1 / SA-0079 Q11）
        iso_create_rc = cb.cublasCreate_v2()(ctypes.byref(h2)) if ok else -1
        if iso_create_rc == 0:
            h2_ok = True
            m5 = ctypes.c_int(SENT)
            iso_rc = get_fn(h2, ctypes.byref(m5))
            iso_val = m5.value
        else:
            iso_rc = iso_create_rc
            iso_val = -1
        out.append(err("iso_get_rc", iso_rc))
        out.append(num("iso_get_val", iso_val))
    finally:
        if h2_ok:
            cb.cublasDestroy_v2()(h2)
        out.append(err("destroy_rc", cb.cublasDestroy_v2()(h) if ok else -1))
    return out


def _case_state_stream(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cublasSetStream_v2 / cublasGetStream_v2（SA-0076 §3 Q1/Q3 转写）。

    实测语义：默认 stream=NULL；Set 真实流 → Get 读回同一指针；跨 handle 隔离；
    NULL 句柄 set/get → 1 且出参哨兵保持；合法句柄 + NULL 出参 → 7。
    ⚠️ 流用驱动 API ``cuStreamCreate`` 创建的**真实流**（§9.2.1 第 4 条：不伪造句柄；
    报告实测用的是 cudaStreamCreate 的真实流，CUstream 与 cudaStream_t 同一句柄域）。
    流句柄的**数值**跨侧必然不同（两侧各建各的）→ 只比「是否 NULL / 往返是否一致」
    这类**每侧本地可判定**的布尔量。
    """
    seg = runner.seg
    cb = seg.cublas
    drv = seg.driver
    set_fn = cb.cublasSetStream_v2()
    get_fn = cb.cublasGetStream_v2()
    SENT = _STATE_SENTINEL_PTR

    out: List[Tuple[str, str, Any]] = []
    h = ctypes.c_void_p(0)
    rc = cb.cublasCreate_v2()(ctypes.byref(h))
    out.append(err("rc", rc))
    ok = (rc == 0 and bool(h))
    h2 = ctypes.c_void_p(0)
    h2_ok = False
    stream_rc, stream = -1, 0
    try:
        # 默认：stream = NULL（哨兵预置，区分「写了 NULL」与「根本没写」）
        # ⚠️ ctypes 的 c_void_p.value 对 NULL 返回 **None**（不是 0）→ 判 NULL 用 not。
        s = ctypes.c_void_p(SENT)
        gd_rc = get_fn(h, ctypes.byref(s)) if ok else -1
        out.append(err("get_default_rc", gd_rc))
        out.append(num("stream_default_null",
                       1 if (ok and gd_rc == 0 and not s.value) else 0))

        # 真实流：创建 → Set → Get 读回同一指针
        stream_rc, stream = drv.stream_create()
        out.append(err("stream_create_rc", stream_rc))

        s_rc = set_fn(h, stream) if (ok and stream_rc == 0) else -1
        out.append(err("set_rc", s_rc))

        s2 = ctypes.c_void_p(0)
        g2_rc = -1
        rt_ok = 0
        if ok and s_rc == 0:
            g2_rc = get_fn(h, ctypes.byref(s2))
            rt_ok = 1 if (g2_rc == 0 and s2.value == stream) else 0
        out.append(err("get_rc", g2_rc))
        out.append(num("stream_roundtrip_ok", rt_ok))

        # 跨 handle 隔离：新 handle 的 stream 仍为 NULL
        iso_create_rc = cb.cublasCreate_v2()(ctypes.byref(h2)) if ok else -1
        if iso_create_rc == 0:
            h2_ok = True
            s3 = ctypes.c_void_p(SENT)
            iso_rc = get_fn(h2, ctypes.byref(s3))
            out.append(err("iso_get_rc", iso_rc))
            out.append(num("iso_stream_null",
                           1 if (iso_rc == 0 and not s3.value) else 0))
        else:
            out.append(err("iso_get_rc", iso_create_rc))
            out.append(num("iso_stream_null", 0))

        # NULL 句柄 / NULL 出参
        out.append(err("null_set_rc", set_fn(None, stream)))
        s4 = ctypes.c_void_p(SENT)
        out.append(err("null_get_rc", get_fn(None, ctypes.byref(s4))))
        out.append(num("null_get_sentinel", 1 if s4.value == SENT else 0))
        out.append(err("null_out_rc", get_fn(h, None) if ok else -1))
    finally:
        if h2_ok:
            cb.cublasDestroy_v2()(h2)
        out.append(err("stream_destroy_rc", drv.stream_destroy(stream)))
        out.append(err("destroy_rc", cb.cublasDestroy_v2()(h) if ok else -1))
    return out


def _case_state_getversion_destroy(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cublasGetVersion_v2 / cublasDestroy_v2（SA-0076 §3 Q2/Q3 转写）。

    实测语义：
      · GetVersion(合法 handle) → 0 且写版本号（13.0 实测 130101，两侧比对）；
      · GetVersion(合法 handle, NULL 出参) → 7；
      · ⚠️ GetVersion(**NULL 句柄**) → **0（SUCCESS）且把版本写进出参** ——
        Q3 的关键分歧点（其余 Set/Get 对 NULL 句柄一律回 1）；
      · Destroy(合法) → 0；Destroy(NULL) → **1（NOT_INITIALIZED）**，不是 0。
    既有 err.cublas_handle_null / cublas.handle 已覆盖部分路径，本用例补上
    「NULL 出参 → 7」与「NULL 句柄 → 0 且写值」两条转写点。
    """
    cb = runner.seg.cublas
    out: List[Tuple[str, str, Any]] = []
    h = ctypes.c_void_p(0)
    rc = cb.cublasCreate_v2()(ctypes.byref(h))
    out.append(err("rc", rc))
    ok = (rc == 0 and bool(h))

    v = ctypes.c_int(0)
    ver_rc = cb.cublasGetVersion_v2()(h, ctypes.byref(v)) if ok else -1
    out.append(err("version_rc", ver_rc))
    out.append(num("version_val", v.value))

    out.append(err("version_null_out_rc",
                   cb.cublasGetVersion_v2()(h, None) if ok else -1))

    v2 = ctypes.c_int(0)
    out.append(err("version_null_handle_rc",
                   cb.cublasGetVersion_v2()(None, ctypes.byref(v2))))
    out.append(num("version_null_handle_val", v2.value))

    out.append(err("destroy_rc", cb.cublasDestroy_v2()(h) if ok else -1))
    out.append(err("destroy_null_rc", cb.cublasDestroy_v2()(None)))
    return out


def _case_state_mantissa_bitcount_pointer(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cublasSet/GetFixedPointEmulationMantissaBitCountPointer（SA-0079 §3 Q10 转写）。

    **活引用**语义（报告实测）：官方只存指针不拷贝；Get 返回同一指针；
    改指向内存立即可见；set(h, NULL) 是合法复位；跨 handle 隔离（未 Set → NULL）。
    错误路径：get(h, NULL) → 7；set(NULL, &v) → 1；get(NULL, &out) → 1。
    ⚠️ 指针**数值**跨侧必然不同（各侧各有一份 ctypes 缓冲）→ 只比
    「存储是否原样 / 活引用是否可见 / 是否 NULL」这类每侧本地可判定的量。
    v 的生命周期覆盖整个用例（官方不接管指向内存的生命周期，Q10 契约）。
    """
    cb = runner.seg.cublas
    set_fn = cb.cublasSetFixedPointEmulationMantissaBitCountPointer()
    get_fn = cb.cublasGetFixedPointEmulationMantissaBitCountPointer()
    SENT = _STATE_SENTINEL_PTR

    out: List[Tuple[str, str, Any]] = []
    h = ctypes.c_void_p(0)
    rc = cb.cublasCreate_v2()(ctypes.byref(h))
    out.append(err("rc", rc))
    ok = (rc == 0 and bool(h))
    h2 = ctypes.c_void_p(0)
    h2_ok = False
    v = ctypes.c_int(7)
    try:
        # 默认：出参 = NULL（哨兵预置；⚠️ c_void_p.value 对 NULL 是 None → 用 not 判）
        o = ctypes.c_void_p(SENT)
        gd_rc = get_fn(h, ctypes.byref(o)) if ok else -1
        out.append(err("get_default_rc", gd_rc))
        out.append(num("default_null", 1 if (ok and gd_rc == 0 and not o.value) else 0))

        # 存指针原样 + Get 读回同一指针
        s_rc = set_fn(h, ctypes.byref(v)) if ok else -1
        out.append(err("set_rc", s_rc))
        o2 = ctypes.c_void_p(SENT)
        g_rc = -1
        stored_ok = 0
        if ok and s_rc == 0:
            g_rc = get_fn(h, ctypes.byref(o2))
            stored_ok = 1 if (g_rc == 0 and o2.value == ctypes.addressof(v)) else 0
        out.append(err("get_rc", g_rc))
        out.append(num("ptr_stored_ok", stored_ok))

        # 活引用：改指向内存 → Get 立即可见新值
        v.value = 9
        o3 = ctypes.c_void_p(SENT)
        lg_rc = -1
        live_val = -1
        if ok and s_rc == 0:
            lg_rc = get_fn(h, ctypes.byref(o3))
            if lg_rc == 0 and o3.value:
                live_val = ctypes.cast(o3.value,
                                       ctypes.POINTER(ctypes.c_int)).contents.value
        out.append(err("live_get_rc", lg_rc))
        out.append(num("live_val", live_val))

        # set(h, NULL) 复位合法；复位后 Get 出参 = NULL
        r_rc = set_fn(h, None) if ok else -1
        out.append(err("reset_rc", r_rc))
        o4 = ctypes.c_void_p(SENT)
        rr_rc = -1
        if ok and r_rc == 0:
            rr_rc = get_fn(h, ctypes.byref(o4))
        out.append(num("reset_null", 1 if (rr_rc == 0 and not o4.value) else 0))

        # 跨 handle 隔离：h2 未 Set 过 → 出参 = NULL
        iso_create_rc = cb.cublasCreate_v2()(ctypes.byref(h2)) if ok else -1
        if iso_create_rc == 0:
            h2_ok = True
            o5 = ctypes.c_void_p(SENT)
            iso_rc = get_fn(h2, ctypes.byref(o5))
            out.append(err("iso_get_rc", iso_rc))
            out.append(num("iso_null", 1 if (iso_rc == 0 and not o5.value) else 0))
        else:
            out.append(err("iso_get_rc", iso_create_rc))
            out.append(num("iso_null", 0))

        # 错误路径（Q10 实测三件套）
        out.append(err("null_out_rc", get_fn(h, None) if ok else -1))
        out.append(err("null_set_rc", set_fn(None, ctypes.byref(v))))
        o6 = ctypes.c_void_p(SENT)
        out.append(err("null_get_rc", get_fn(None, ctypes.byref(o6))))
    finally:
        if h2_ok:
            cb.cublasDestroy_v2()(h2)
        out.append(err("destroy_rc", cb.cublasDestroy_v2()(h) if ok else -1))
    return out


def _case_state_get_property(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cublasGetProperty（**库级，无 handle**；SA-0079 §3 Q8 转写）。

    实测语义：type=0/1/2（MAJOR/MINOR/PATCH）→ 0 且写值（13.0 实测 13/1/1，
    与头文件宏 CUBLAS_VER_* 一致；两侧比对，不写死版本数）；
    非法 type（3 / -1）→ 7 且出参不写（哨兵保持）；NULL 出参 → 7。
    """
    cb = runner.seg.cublas
    f = cb.cublasGetProperty()
    SENT = _STATE_SENTINEL_INT
    out: List[Tuple[str, str, Any]] = []

    v = ctypes.c_int(0)
    out.append(err("rc", f(0, ctypes.byref(v))))
    out.append(num("major_val", v.value))

    v1 = ctypes.c_int(0)
    out.append(err("minor_rc", f(1, ctypes.byref(v1))))
    out.append(num("minor_val", v1.value))

    v2 = ctypes.c_int(0)
    out.append(err("patch_rc", f(2, ctypes.byref(v2))))
    out.append(num("patch_val", v2.value))

    s1 = ctypes.c_int(SENT)
    out.append(err("bad_type_rc", f(3, ctypes.byref(s1))))
    out.append(num("bad_type_sentinel", 1 if s1.value == SENT else 0))

    s2 = ctypes.c_int(SENT)
    out.append(err("neg_type_rc", f(-1, ctypes.byref(s2))))

    out.append(err("null_out_rc", f(0, None)))
    return out


def _case_state_set_workspace(runner: Runner, spec: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """cublasSetWorkspace_v2 的 rc 矩阵（SA-0079 §3 Q9 转写，**不含 UAF 行**）。

    实测语义：重复 Set 合法 / 换指针换大小合法 / size=0 接受 /
    **NULL 指针 + size>0 也接受**（官方不校验指针非空，反直觉）/ NULL 句柄 → 1。

    ⚠️ 有意**不收**的两条路径（裁剪清单见交付报告）：
      · ``set(已 Destroy 的 h, …)`` → UAF 容忍语义，同进程双段下内存复用可能
        不稳定（任务书 §二.4：拿不准就裁掉并说明）；
      · 「Destroy 后调用方自己 free」的所有权验证 → 需要独立进程才能安全观测
        （double-free 会 SIGABRT 拖垮整个探针进程）。
    两条均已由单测 test_cublas_config_state.cc 的独立进程用例覆盖。

    自清理：先 Destroy handle 再 free workspace（Q9 实测的安全顺序）。
    """
    seg = runner.seg
    cb = seg.cublas
    drv = seg.driver
    f = cb.cublasSetWorkspace_v2()
    out: List[Tuple[str, str, Any]] = []
    h = ctypes.c_void_p(0)
    rc = cb.cublasCreate_v2()(ctypes.byref(h))
    out.append(err("rc", rc))
    ok = (rc == 0 and bool(h))
    ws1 = ws2 = 0
    try:
        if ok:
            ws1 = drv.alloc(1 << 20)
            ws2 = drv.alloc(4096)
        out.append(err("set_rc", f(h, ws1, 1 << 20) if ok else -1))
        out.append(err("repeat_rc", f(h, ws1, 1 << 20) if ok else -1))
        out.append(err("swap_rc", f(h, ws2, 4096) if ok else -1))
        out.append(err("zero_size_rc", f(h, ws1, 0) if ok else -1))
        out.append(err("null_ws_zero_rc", f(h, None, 0) if ok else -1))
        out.append(err("null_ws_nonzero_rc", f(h, None, 1024) if ok else -1))
        out.append(err("null_handle_rc", f(None, ws1, 1024)))
        out.append(err("null_handle_null_rc", f(None, None, 0)))
    finally:
        if ok:
            # 先 Destroy 再 free（Q9 实测的安全顺序）
            out.append(err("destroy_rc", cb.cublasDestroy_v2()(h)))
        else:
            out.append(err("destroy_rc", -1))
        if ws1:
            drv.free(ws1)
        if ws2:
            drv.free(ws2)
    return out


CASE_IMPLS = {
    "iso.symbol_ownership": _case_isolation,
    "iso.lt_version": _case_lt_version,
    "heur.mlpf32": _case_heuristic,
    "gemm.mm": _case_gemm,
    "gemm.cpu_ref": _case_gemm_cpu_ref,
    "cublas.handle": _case_cublas_handle,
    "cublas.sgemm": _case_cublas_sgemm,
    "cublas.sgemm_strided_batched": _case_cublas_sgemm_strided_batched,
    "cublas.sgemv": _case_cublas_sgemv,
    "edge.layout_zero_rows": _case_err_layout_zero_rows,
    "edge.layout_bad_ld": _case_err_layout_bad_ld,
    "edge.desc_bad_compute_type": _case_err_desc_bad_compute_type,
    "edge.heuristic_shape_mismatch": _case_err_heuristic_shape_mismatch,
    "edge.destroy_null": _case_err_destroy_null,
    "err.desc_set_attr_bad_size": _case_err_desc_set_attr_bad_size,
    "err.pref_set_attr_bad_size": _case_err_pref_set_attr_bad_size,
    "err.layout_set_attr_bad_size": _case_err_layout_set_attr_bad_size,
    "err.matmul_null_handle": _case_err_matmul_null_handle,
    # SA-0072 · 夯实已实现的 CUDA-X（经典 cuBLAS T 符号）
    "cublas.sgemm_ab": _case_cublas_sgemm_ab,
    "cublas.sgemv_beta": _case_cublas_sgemv_beta,
    "err.cublas_sgemm_params": _case_err_cublas_sgemm_params,
    "err.cublas_sgemv_params": _case_err_cublas_sgemv_params,
    "err.cublas_sbatch_params": _case_err_cublas_sbatch_params,
    "err.cublas_handle_null": _case_err_cublas_handle_null,
    # SA-0072 · 夯实已实现的 CUDA-X（cuBLASLt T 符号）
    "life.lt_desc_pref_layout_destroy": _case_lt_desc_pref_layout_destroy,
    "err.lt_desc_set_attr_invalid": _case_err_lt_desc_set_attr_invalid,
    "err.lt_pref_set_attr_invalid": _case_err_lt_pref_set_attr_invalid,
    # SA-0081 · cublas 状态/配置族差分转写（SA-0076 六符号 + SA-0079 十八符号）
    # 8 个枚举族用例共用 _case_state_enum_family（家族参数在 JSON 的 family 段）
    "state.pointer_mode": _case_state_enum_family,
    "state.math_mode": _case_state_enum_family,
    "state.atomics_mode": _case_state_enum_family,
    "state.emulation_strategy": _case_state_enum_family,
    "state.special_values_support": _case_state_enum_family,
    "state.mantissa_control": _case_state_enum_family,
    "state.max_mantissa_bits": _case_state_enum_family,
    "state.mantissa_bit_offset": _case_state_enum_family,
    "state.stream": _case_state_stream,
    "state.getversion_destroy": _case_state_getversion_destroy,
    "state.mantissa_bitcount_pointer": _case_state_mantissa_bitcount_pointer,
    "state.get_property": _case_state_get_property,
    "state.set_workspace": _case_state_set_workspace,
}


# ── 探针运行 ─────────────────────────────────────────────────────────────
def run_probe(cublas_path: str, lt_path: str, catalogue: Dict[str, Any],
              isolation_mode: str = "strict",
              official_sonames: Optional[Sequence[str]] = None,
              official_files: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """加载库并执行目录里的全部用例，返回结果文档。

    ``official_sonames`` / ``official_files`` 是「官方原件」的锚点 ——
    由 ``cmd_two_segment`` 从**基线侧源库**推出（基线侧就是官方原件）。
    没有它们时，判据 (2)(3) 退化为「不检查」（单段模式用）。
    """
    seg = Segment(cublas_path, lt_path, isolation_mode,
                  official_sonames, official_files)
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

    # ── 复查（SA-0018）─────────────────────────────────────────────────
    # 转发层是**懒加载**：改名副本（libcuBL.so.13 → NEEDED libcuBLt.so.13）
    # 是跑用例的过程中才被 dlopen 的 → 官方原件可能**这时**才被拉进进程。
    # 所以隔离必须**复查**一次，否则「进程里混入原版」这条判据会漏。
    late_problems = seg.isolation_problems()
    if late_problems and isolation_mode == "strict":
        raise IsolationError(
            "隔离失效（P0·复查）——差分结果会是假绿，拒绝产出结果：\n  - "
            + "\n  - ".join(late_problems))
    if late_problems:
        seg.warnings.extend(late_problems)

    # 隔离类检查项必须报告**最终**状态：
    # 「进程里混入原版」这条判据的值是随进程演进的（转发层懒加载），
    # 用例跑完时的值才是最终结论 —— 否则检查项会报出一个「中途」的 0。
    # → 重跑一次隔离用例并覆盖它的检查项。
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


# ── 隔离（复制 + 改 DT_SONAME / DT_NEEDED）────────────────────────────────
def _dynstr_occurrences(path: str, needle: str) -> int:
    """统计某个字符串在 .dynstr 里出现几次。

    >1 说明该字符串被 SONAME / VERDEF / NEEDED / VERNEED **共用** ——
    就地改写会连带改掉版本定义名 → 加载器报 "version ... not found" → 库加载不了。
    """
    elf = elf_soname._Elf(path)  # noqa: SLF001 - 复用框架内的 ELF 解析器
    base = elf.strtab_base()
    strtab = elf.strtab()
    n = 0
    pos = 0
    while True:
        idx = strtab.find(needle.encode() + b"\x00", pos)
        if idx < 0:
            break
        n += 1
        pos = idx + 1
    return n


def _prepare_isolated(src: str, dst: str, new_soname: str) -> Dict[str, Any]:
    """复制并改写 DT_SONAME（**只**改 SONAME，不改 NEEDED）。

    底层用共享实现 :func:`elf_soname.patch_copy`（SA-0014 交付）——
    它保证「缩短 ELF 字符串时用 NUL 补齐到原槽位长度」，不会把文件改坏。
    """
    original = elf_soname.read_soname(src)
    info = elf_soname.patch_copy(src, dst, new_soname)
    info["dynstr_occurrences_of_soname"] = _dynstr_occurrences(src, original or "")
    return info


def _prepare_isolated_pair(cublas_src: str, lt_src: str, cublas_dst: str, lt_dst: str,
                           cb_soname: str, lt_soname: str,
                           patch_needed: bool = True) -> Dict[str, Any]:
    """成对隔离：子库（Lt）改 SONAME，父库（cuBLAS）改 SONAME **并**改 NEEDED。

    为什么必须成对（实测，2026-12-01）
    ------------------------------
    ``libcublas.so.13`` 的 ``.dynstr`` 里字符串 ``"libcublasLt.so.13"`` **只出现一次**，
    它同时是 ``DT_NEEDED`` 的库名、``.gnu.version_r`` 里 VERNEED 的**文件名**、
    以及同一条 VERNEED 里的**版本名**；而 ``libcublasLt.so.13`` 的同名字符串也只出现一次，
    同时充当 ``DT_SONAME`` 与两条 **VERDEF**（BASE + 非 BASE）的名字。

    所以：

    * 只改 ``DT_SONAME`` → 版本定义名被改坏 → **库直接加载失败**
      （``version 'libcublasLt.so.13' not found``），不是假绿，是加载不了；
    * 父库的 ``DT_NEEDED`` 若仍写原名 → 加载器把**原版** Lt 拉进进程 →
      进程里两份 Lt 实现、符号名相同 → **差分变成「官方 vs 官方」→ 永远全绿（假绿）**。

    两边必须用**同一个**新名字，版本名才对得上。

    ``patch_needed=False`` 只用于**反证**（故意把 NEEDED 改回原名，
    证明隔离检查仍会判 FAIL）——生产路径永远走 ``True``。
    """
    lt_info = elf_soname.patch_copy(lt_src, lt_dst, lt_soname)
    lt_info["dynstr_occurrences_of_soname"] = _dynstr_occurrences(
        lt_src, lt_info["old_soname"] or "")
    needed_map: Dict[str, str] = {}
    if patch_needed and lt_info["old_soname"]:
        needed_map[lt_info["old_soname"]] = lt_soname
    cb_info = elf_soname.patch_copy(cublas_src, cublas_dst, cb_soname, needed_map=needed_map)
    cb_info["dynstr_occurrences_of_soname"] = _dynstr_occurrences(
        cublas_src, cb_info["old_soname"] or "")
    return {"cublas": cb_info, "cublasLt": lt_info}


def _segment_dir(work_dir: str, role: str, filename: str) -> str:
    """每侧一个目录；副本**按新 soname 命名**。

    文件名用新 soname，是为了让「父库的 DT_NEEDED（已改成新 soname）」
    即使在加载列表里没命中，也能通过 ``$ORIGIN`` 在同目录找到文件。
    """
    d = os.path.join(work_dir, "isolated", role)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, filename)


# ── 反证用故障注入（SA-0018）──────────────────────────────────────────────
# 这些开关**只**用于「证明隔离检查仍有分辨力」：故意把隔离机制弄坏，
# 检查必须照样判 FAIL。生产路径永远是 --fault-inject none。
FAULT_INJECT_CHOICES = ("none", "shared-soname", "leaked-original-lt")

# 被测侧的「身份」—— 决定「产物放错」这条防线要不要开火（见 _subject_identity）。
SUBJECT_KIND_CHOICES = ("auto", "opencuda", "official_copy")


def _subject_identity(baseline_lib: str, baseline_lt_lib: str,
                      subject_lib: str, subject_lt_lib: str) -> Dict[str, Any]:
    """被测侧**源文件**是不是就是官方原件（逐字节相同）。

    为什么必须判「源文件」而不是隔离副本：
      隔离副本的 ``DT_SONAME`` 被**原地**改写过（等长写入）→ 它的 sha256
      **必然**与官方不同 → 判它没有意义（永远判不出「放错」）。
      真正会「放错」的是**产物目录**里的那份文件 —— 它被原样拷进隔离流程。

    返回 ``{"is_official_copy": bool, "hits": [...]}``。
    """
    pairs = (
        ("libcublas.so.13", baseline_lib, subject_lib),
        ("libcublasLt.so.13", baseline_lt_lib, subject_lt_lib),
    )
    hits: List[Dict[str, Any]] = []
    for label, official, subject in pairs:
        if not (official and subject):
            continue
        if _same_inode(official, subject):
            hits.append({"lib": label, "official": official,
                         "subject": subject, "how": "inode"})
        elif _files_identical(official, subject):
            hits.append({"lib": label, "official": official,
                         "subject": subject, "how": "sha256"})
    return {"is_official_copy": bool(hits), "hits": hits}


def cmd_two_segment(args: argparse.Namespace) -> int:
    with open(args.cases, "r", encoding="utf-8") as fh:
        catalogue = json.load(fh)

    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    fault = getattr(args, "fault_inject", "none") or "none"
    if fault not in FAULT_INJECT_CHOICES:
        print(f"[probe] 未知的故障注入模式：{fault}", file=sys.stderr)
        return 2

    iso: Dict[str, Any] = {"mode": "two-segment", "segments": {}, "fault_inject": fault}

    # ── 「产物放错」防线（SA-0018 第二轮）────────────────────────────────
    # 场景：产物目录里误放了官方库（或产物被官方原件顶替）→
    # 两侧是**不同文件**但**内容相同** → 判据 2/3/5 全过 → 差分必然全绿，
    # 却什么都没测 —— 这是最常见的人为失误，而且失败方式是「绿色」。
    #
    # 只有在**声明**了 subject_kind=opencuda 时才判 FAIL：
    #   · official_copy（M0 自检模式）→ 被测侧**就是**官方副本 → 绝不判 FAIL；
    #   · auto（未声明）→ 无法区分「自检模式」与「产物放错」→ 不判 FAIL，
    #     但必须把事实记进 JSON 并打印提示（差分必然全绿，不代表实现正确）。
    #
    # ⚠️ 这一步**故意放在隔离副本准备之前**：隔离副本要拷 cuBLASLt（541 MB，
    #    两份）→ 「放错」这种一眼可判的情况不该先付那 40 s 与 1 GB 磁盘。
    subject_kind = getattr(args, "subject_kind", "auto") or "auto"
    if subject_kind not in SUBJECT_KIND_CHOICES:
        print(f"[probe] 未知的 subject-kind：{subject_kind}", file=sys.stderr)
        return 2
    identity = _subject_identity(args.baseline_lib, args.baseline_lt_lib,
                                 args.subject_lib, args.subject_lt_lib)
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
        base_cb = _segment_dir(args.work_dir, "base", "oc_cb_base")
        base_lt = _segment_dir(args.work_dir, "base", "oc_lt_base")
        subj_cb = _segment_dir(args.work_dir, "subj", "oc_cb_subj")
        subj_lt = _segment_dir(args.work_dir, "subj", "oc_lt_subj")

        # 故障注入「shared-soname」：被测侧副本沿用**基线侧**的 soname →
        # glibc 按 soname 去重 → 被测段其实还是基线段 → 差分永远全绿（假绿）。
        cb_soname_subj = "oc_cb_base" if fault == "shared-soname" else "oc_cb_subj"
        lt_soname_subj = "oc_lt_base" if fault == "shared-soname" else "oc_lt_subj"

        iso["segments"]["baseline"] = _prepare_isolated_pair(
            args.baseline_lib, args.baseline_lt_lib, base_cb, base_lt,
            "oc_cb_base", "oc_lt_base")
        # 故障注入「leaked-original-lt」：被测侧副本的 DT_NEEDED **不改名** →
        # 加载器按原名找库 → 把**官方原件**拉进进程 → 两份 Lt 实现。
        iso["segments"]["subject"] = _prepare_isolated_pair(
            args.subject_lib, args.subject_lt_lib, subj_cb, subj_lt,
            cb_soname_subj, lt_soname_subj,
            patch_needed=(fault != "leaked-original-lt"))
    except elf_soname.ElfError as exc:
        print(f"[probe] 隔离失败：{exc}", file=sys.stderr)
        iso["error"] = str(exc)
        iso["mode"] = "failed"
        _write_json(os.path.join(args.out_dir, "isolation.json"), iso)
        return 5

    if fault == "leaked-original-lt":
        # 把官方原件 Lt 以**官方名字**放进被测侧的隔离目录：
        # 被测副本的 RUNPATH 是 $ORIGIN → 加载器会在这里找到它并加载
        # → 进程里出现官方原件 → 隔离检查必须判 FAIL。
        leak_link = os.path.join(os.path.dirname(subj_cb), "libcublasLt.so.13")
        try:
            if os.path.lexists(leak_link):
                os.remove(leak_link)
            os.symlink(args.baseline_lt_lib, leak_link)
            iso["leak_link"] = leak_link
        except OSError as exc:
            print(f"[probe] 故障注入失败（放官方原件链接）：{exc}", file=sys.stderr)
            return 5

    # 「官方原件」的锚点 = **基线侧源库**（基线侧本来就是官方原件）。
    base_info = iso["segments"]["baseline"]
    official_sonames = [
        base_info["cublas"].get("old_soname"),
        base_info["cublasLt"].get("old_soname"),
    ]
    official_sonames = [s for s in official_sonames if s]
    official_files = [args.baseline_lib, args.baseline_lt_lib]
    iso["official_sonames"] = official_sonames
    iso["official_files"] = official_files

    try:
        baseline_doc = run_probe(base_cb, base_lt, catalogue, args.isolation_mode,
                                 official_sonames, official_files)
        subject_doc = run_probe(subj_cb, subj_lt, catalogue, args.isolation_mode,
                                official_sonames, official_files)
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
    b_ltdl = ((baseline_doc.get("library_under_test") or {}).get("lt") or {}).get("dladdr_fname")
    s_ltdl = ((subject_doc.get("library_under_test") or {}).get("lt") or {}).get("dladdr_fname")
    # 两侧的执行对象必须互异 —— 用 **inode** 判（硬链接也算同一个文件）。
    distinct = bool(b_dl and s_dl) and not _same_inode(b_dl, s_dl)
    lt_distinct = bool(b_ltdl and s_ltdl) and not _same_inode(b_ltdl, s_ltdl)
    # 被测侧与基线侧**不得指向同一个源文件**：
    # 同一份代码被跑两遍 → 差分必然全绿 → 假绿。
    # （M0 自检模式下被测侧是官方库的**副本**，inode 不同 → 不触发。）
    same_source = (_same_inode(args.baseline_lib, args.subject_lib)
                   or _same_inode(args.baseline_lt_lib, args.subject_lt_lib))
    iso["baseline_dladdr_fname"] = b_dl
    iso["subject_dladdr_fname"] = s_dl
    iso["baseline_lt_dladdr_fname"] = b_ltdl
    iso["subject_lt_dladdr_fname"] = s_ltdl
    iso["baseline_dladdr_inode"] = _file_identity(b_dl)
    iso["subject_dladdr_inode"] = _file_identity(s_dl)
    iso["distinct_objects"] = distinct
    iso["distinct_lt_objects"] = lt_distinct
    iso["subject_shares_source_with_baseline"] = same_source

    _write_json(os.path.join(args.out_dir, "baseline.json"), baseline_doc)
    _write_json(os.path.join(args.out_dir, "subject.json"), subject_doc)
    _write_json(os.path.join(args.out_dir, "isolation.json"), iso)

    if not distinct or not lt_distinct:
        print("", file=sys.stderr)
        print("╔══════════════════════════════════════════════════════════════╗", file=sys.stderr)
        print("║  P0：两段加载到的是同一个共享对象 —— 差分结果无效（假阴性）    ║", file=sys.stderr)
        print("╚══════════════════════════════════════════════════════════════╝", file=sys.stderr)
        print(f"[probe] baseline={b_dl} / subject={s_dl}", file=sys.stderr)
        print(f"[probe] baselineLt={b_ltdl} / subjectLt={s_ltdl}", file=sys.stderr)
        return 5

    if same_source:
        print("", file=sys.stderr)
        print("!! P0：被测侧与基线侧指向同一个文件 —— 差分必然全绿（假绿）", file=sys.stderr)
        print(f"[probe] baseline={args.baseline_lib} / subject={args.subject_lib}", file=sys.stderr)
        print(f"[probe] baselineLt={args.baseline_lt_lib} / subject={args.subject_lt_lib}",
              file=sys.stderr)
        return 5

    for doc, tag in ((baseline_doc, "baseline"), (subject_doc, "subject")):
        for w in doc.get("warnings", []):
            print(f"[probe][{tag}][warn] {w}", file=sys.stderr)

    print(f"[probe] 两段同一进程完成（对象互异已确认）：{b_dl} / {s_dl}")
    return 0


# ── heuristics 基线资产 ───────────────────────────────────────────────────
def cmd_baseline(args: argparse.Namespace) -> int:
    """生成官方侧的 heuristics 基线资产（可入库的 JSON）。"""
    with open(args.cases, "r", encoding="utf-8") as fh:
        catalogue = json.load(fh)

    seg = Segment(args.lib, args.lt_lib, "warn")
    cfg_by_id = {c["id"]: c for c in catalogue.get("configs", [])}
    runner = Runner(seg, cfg_by_id)
    seg.ensure_handle()

    import datetime
    entries: List[Dict[str, Any]] = []
    for cfg in catalogue.get("configs", []):
        h = runner.heuristic(cfg)
        g = runner.gemm(cfg)
        lay = resolve_layout(cfg)
        entry: Dict[str, Any] = {
            "config_id": cfg["id"],
            "title": cfg.get("title", cfg["id"]),
            "purpose": cfg.get("purpose", ""),
            "shape": {"m": int(cfg["m"]), "n": int(cfg["n"]), "k": int(cfg["k"])},
            "dtype": cfg.get("dtype", "fp32"),
            "compute_type": cfg.get("compute_type", "compute_32f"),
            "layout": cfg.get("layout", "row"),
            "trans_a": cfg.get("trans_a", "n"),
            "trans_b": cfg.get("trans_b", "n"),
            "max_workspace_bytes": int(cfg.get("max_workspace_bytes", 32 << 20)),
            "requested_algo_count": int(cfg.get("requested_algo_count", 8)),
            "matrices": {
                "A": lay["a"], "B": lay["b"], "C": lay["c"], "D": lay["d"],
            },
            "heuristic": {
                "rc": h["rc"],
                "returned_count": len(h["results"]),
                "results": [
                    {
                        "index": r["index"],
                        "algoId": r["config"]["id"],
                        "tile_id": r["config"]["tile_id"],
                        "splitk_num": r["config"]["splitk_num"],
                        "reduction_scheme": r["config"]["reduction_scheme"],
                        "cta_swizzling": r["config"]["cta_swizzling"],
                        "custom_option": r["config"]["custom_option"],
                        "stages_id": r["config"]["stages_id"],
                        "inner_shape_id": r["config"]["inner_shape_id"],
                        "cluster_shape_id": r["config"]["cluster_shape_id"],
                        "workspaceSize": r["workspaceSize"],
                        "state": r["state"],
                        "wavesCount": r["wavesCount"],
                        "algo_blob_sha256": r["algo_blob_sha256"],
                        "canon": r["canon"],
                    }
                    for r in h["results"]
                ],
            },
            "pytorch_selected": {
                "note": "PyTorch 实际取 index 0（官方文档：按估计计算时间升序）",
                "index": 0 if h["results"] else None,
                "algoId": h["results"][0]["config"]["id"] if h["results"] else None,
                "workspaceSize": h["results"][0]["workspaceSize"] if h["results"] else None,
                "wavesCount": h["results"][0]["wavesCount"] if h["results"] else None,
            },
        }
        if g.get("output") is not None:
            st = runner._stat(g["values"])
            entry["matmul"] = {
                "rc": g["matmul_rc"],
                "output_sha256": hashlib.sha256(g["output"]).hexdigest(),
                "output_bytes": len(g["output"]),
                "sum": st["sum"],
                "mean": st["mean"],
                "max_abs": st["max_abs"],
                "l2": st["l2"],
                "rerun_identical": bool(g.get("rerun_identical")),
            }
        else:
            entry["matmul"] = {"rc": g["matmul_rc"], "output_sha256": None}
        entries.append(entry)

    doc = {
        "schema": "opencuda/cublas-lt-heuristics-baseline/v1",
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "generator": "tests/differential/lib/probe_cublas.py baseline",
        "reference": "official",
        # ⚠️ **只记文件名与版本，不记绝对路径**（2026-12-01 PM 修正）
        #
        # 绝对路径是【机器相关】的：换一个 venv、换一台机器，路径就变 →
        # 「重生成基线并逐字节比对」会因为**路径**而失败，而不是因为
        # heuristics 数据变了 —— 排查时会被带偏（PM 实测：归一化路径后
        # 15 个配置的 heuristics 数据逐字节一致，只有路径那两行不同）。
        #
        # 路径本身仍有诊断价值 → 放进 environment 段，并明确标注它
        # **不参与数据比对**。
        # ⚠️ **不记绝对路径**（2026-12-01 PM 修正）
        #
        # 路径是**机器相关**的：换一个 venv、换一台机器就变 →
        # 「重生成基线并逐字节比对」会因为**路径**而失败，而 heuristics 数据
        # 其实没变（PM 实测：归一化路径后 15 个配置的 heuristics 数据逐字节一致，
        # 只有路径那两行不同）→ 排查时会被带偏。
        #
        # 改记 **ELF build-id**（构建的指纹）：
        #   · 与机器无关 → 资产可跨机器/跨 venv 复用；
        #   · 比路径更能识别「哪一份构建」→ 两份构建一旦不同，build-id 就不同。
        "library": {
            "cublas": os.path.basename(os.path.realpath(args.lib)),
            "cublasLt": os.path.basename(os.path.realpath(args.lt_lib)),
            "cublas_build_id": _elf_build_id(os.path.realpath(args.lib)),
            "cublasLt_build_id": _elf_build_id(os.path.realpath(args.lt_lib)),
            "cublasLt_version": int(seg.lt.cublasLtGetVersion()()),
            "cublasLt_cudart_version": int(seg.lt.cublasLtGetCudartVersion()()),
        },
        "device": _device_info(seg),
        "selection_policy": {
            "official_doc": "heuristicResultsArray —— Output algorithms and associated runtime "
                            "characteristics, ordered in increasing estimated compute time",
            "pytorch_behavior": "PyTorch 取 index 0",
            "max_workspace_bytes_note": "MAX_WORKSPACE_BYTES 会过滤掉需要更大 workspace 的 split-k 算法，"
                                        "直接改变结果列表 → 基线必须记录该值",
        },
        "configs": entries,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"[probe] heuristics 基线已生成：{args.out}（{len(entries)} 个配置）")
    return 0


def _elf_build_id(path: str) -> Optional[str]:
    """读 ELF 的 GNU build-id（.note.gnu.build-id）。

    为什么用它而不用绝对路径：
      · 路径是**机器相关**的 → 换一个 venv、换一台机器就变 →
        「重生成基线并比对」会因为路径而失败，而数据其实没变；
      · build-id 是**构建的指纹** → 与机器无关，且比路径更能识别「哪一份构建」。
        实测本机 pip 与 apt 两份 libcublasLt 逐字节相同 → build-id 也相同 →
        资产与用哪个 venv 无关；而一旦两份构建不同，build-id 立刻不同 → 能发现。
    """
    # ⚠️ **只捕获运行期失败，不捕获编程错误**（2026-12-01 PM 修正）
    #    早先用 `except Exception` → 一次 NameError（import 缺失 + 函数定义在使用之后）
    #    被静默吞掉 → build_id 悄悄变成 null → 资产看起来正常、其实少了一层校验。
    #    这已经是今天第三次「静默失败」→ 裸 except 一律收窄。
    try:
        out = subprocess.run(["readelf", "-n", path], capture_output=True,
                             text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"Build ID:\s*([0-9a-f]+)", out)
    return m.group(1) if m else None


def _device_info(seg: Segment) -> Dict[str, Any]:
    dev = ctypes.c_int(0)
    seg.driver.cuDeviceGet(ctypes.byref(dev), 0)
    name = ctypes.create_string_buffer(256)
    try:
        seg.driver.lib.cuDeviceGetName.restype = ctypes.c_int
        seg.driver.lib.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        # ⚠️ 官方签名：cuDeviceGetName(char *name, int len, CUdevice device) —— 三个参数
        seg.driver.lib.cuDeviceGetName(name, 256, dev.value)
    except Exception:  # pragma: no cover - 仅诊断
        pass
    major = ctypes.c_int(0)
    minor = ctypes.c_int(0)
    try:
        seg.driver.lib.cuDeviceGetAttribute.restype = ctypes.c_int
        seg.driver.lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                                        ctypes.c_int]
        seg.driver.lib.cuDeviceGetAttribute(ctypes.byref(major), 75, dev.value)
        seg.driver.lib.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev.value)
    except Exception:  # pragma: no cover - 仅诊断
        pass
    return {
        "name": name.value.decode("utf-8", "replace") if name.value else None,
        "compute_capability": f"{major.value}.{minor.value}" if major.value else None,
        "device": dev.value,
    }


# ── 入口 ─────────────────────────────────────────────────────────────────
def _write_json(path: str, doc: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="cuBLAS / cuBLASLt 差分探针")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe", help="单段运行")
    p.add_argument("--lib", required=True, help="被测 libcublas.so.13 的绝对路径")
    p.add_argument("--lt-lib", required=True, help="被测 libcublasLt.so.13 的绝对路径")
    p.add_argument("--cases", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--isolation-mode", default="strict", choices=["strict", "warn", "off"])
    p.set_defaults(func=_cmd_probe)

    p = sub.add_parser("two-segment", help="同一进程内跑「官方基线」与「被测」两段")
    p.add_argument("--baseline-lib", required=True)
    p.add_argument("--baseline-lt-lib", required=True)
    p.add_argument("--subject-lib", required=True)
    p.add_argument("--subject-lt-lib", required=True)
    p.add_argument("--cases", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--isolation-mode", default="strict", choices=["strict", "warn", "off"])
    p.add_argument(
        "--fault-inject", default="none", choices=list(FAULT_INJECT_CHOICES),
        help="反证用故障注入：故意破坏隔离机制，验证检查仍会判 FAIL（生产路径用 none）")
    p.add_argument(
        "--subject-kind", default="auto", choices=list(SUBJECT_KIND_CHOICES),
        help="被测侧身份：opencuda（本实现产物）/ official_copy（M0 自检模式）"
             "/ auto（未声明）。只有 opencuda 才会因「被测侧其实就是官方代码」判 FAIL")
    p.set_defaults(func=cmd_two_segment)

    p = sub.add_parser("baseline", help="生成官方侧 heuristics 基线资产")
    p.add_argument("--lib", required=True)
    p.add_argument("--lt-lib", required=True)
    p.add_argument("--cases", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_baseline)
    return ap


def _cmd_probe(args: argparse.Namespace) -> int:
    with open(args.cases, "r", encoding="utf-8") as fh:
        catalogue = json.load(fh)
    try:
        doc = run_probe(args.lib, args.lt_lib, catalogue, args.isolation_mode)
    except (ProbeError, MissingSymbol) as exc:
        print(f"[probe] 致命错误：{exc}", file=sys.stderr)
        return 2
    _write_json(args.out, doc)
    for w in doc.get("warnings", []):
        print(f"[probe][warn] {w}", file=sys.stderr)
    print(f"[probe] {args.lib} -> {args.out}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
