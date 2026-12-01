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
    """一侧（官方基线 / 被测）的全部状态。"""

    def __init__(self, cublas_path: str, lt_path: str, isolation_mode: str) -> None:
        self.cublas_path = cublas_path
        self.lt_path = lt_path
        self.isolation_mode = isolation_mode
        self.warnings: List[str] = []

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
        dep_addr = _symbol_addr(self.cublas.lib, "cublasLtMatmul")
        dep_owner = _dladdr_fname(dep_addr) if dep_addr else None
        info["_dep_cublas_to_lt"] = {
            "owner": dep_owner,
            "owned_by_lt_under_test": _same_file(dep_owner, lt_real),
        }
        return info

    def isolation_problems(self) -> List[str]:
        """返回隔离问题清单（空 = 隔离完好）。"""
        problems: List[str] = []
        for name, rec in self.ownership.items():
            if name.startswith("_"):
                continue
            if not rec["owned_by_under_test"]:
                problems.append(
                    f"符号 {name} 实际归属 {rec['owner']!r}，不是本侧加载的文件"
                    "（被测段其实跑的是别的东西 → 差分会假绿）")
        dep = self.ownership.get("_dep_cublas_to_lt", {})
        if not dep.get("owned_by_lt_under_test"):
            problems.append(
                "cuBLAS → cuBLASLt 的跨库绑定指向 "
                f"{dep.get('owner')!r}，不是本侧的 cuBLASLt 副本"
                "（DT_NEEDED 未跟着改名 → 进程里存在两份 Lt 实现）")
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
    """隔离与符号归属检查（防假绿的核心检查项）。"""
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
                   1 if own.get("_dep_cublas_to_lt", {}).get("owned_by_lt_under_test") else 0))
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


CASE_IMPLS = {
    "iso.symbol_ownership": _case_isolation,
    "iso.lt_version": _case_lt_version,
    "heur.mlpf32": _case_heuristic,
    "gemm.mm": _case_gemm,
    "gemm.cpu_ref": _case_gemm_cpu_ref,
    "cublas.handle": _case_cublas_handle,
    "cublas.sgemm": _case_cublas_sgemm,
    "edge.layout_zero_rows": _case_err_layout_zero_rows,
    "edge.layout_bad_ld": _case_err_layout_bad_ld,
    "edge.desc_bad_compute_type": _case_err_desc_bad_compute_type,
    "edge.heuristic_shape_mismatch": _case_err_heuristic_shape_mismatch,
    "edge.destroy_null": _case_err_destroy_null,
    "err.desc_set_attr_bad_size": _case_err_desc_set_attr_bad_size,
    "err.pref_set_attr_bad_size": _case_err_pref_set_attr_bad_size,
    "err.layout_set_attr_bad_size": _case_err_layout_set_attr_bad_size,
    "err.matmul_null_handle": _case_err_matmul_null_handle,
}


# ── 探针运行 ─────────────────────────────────────────────────────────────
def run_probe(cublas_path: str, lt_path: str, catalogue: Dict[str, Any],
              isolation_mode: str = "strict") -> Dict[str, Any]:
    """加载库并执行目录里的全部用例，返回结果文档。"""
    seg = Segment(cublas_path, lt_path, isolation_mode)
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

    return {
        "schema": "opencuda/differential-probe/v1",
        "library_under_test": seg.identity(),
        "catalogue_version": catalogue.get("version"),
        "warnings": seg.warnings,
        "cases": cases_out,
    }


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
                           cb_soname: str, lt_soname: str) -> Dict[str, Any]:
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
    """
    lt_info = elf_soname.patch_copy(lt_src, lt_dst, lt_soname)
    lt_info["dynstr_occurrences_of_soname"] = _dynstr_occurrences(
        lt_src, lt_info["old_soname"] or "")
    needed_map: Dict[str, str] = {}
    if lt_info["old_soname"]:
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


def cmd_two_segment(args: argparse.Namespace) -> int:
    with open(args.cases, "r", encoding="utf-8") as fh:
        catalogue = json.load(fh)

    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    iso: Dict[str, Any] = {"mode": "two-segment", "segments": {}}
    try:
        base_cb = _segment_dir(args.work_dir, "base", "oc_cb_base")
        base_lt = _segment_dir(args.work_dir, "base", "oc_lt_base")
        subj_cb = _segment_dir(args.work_dir, "subj", "oc_cb_subj")
        subj_lt = _segment_dir(args.work_dir, "subj", "oc_lt_subj")
        iso["segments"]["baseline"] = _prepare_isolated_pair(
            args.baseline_lib, args.baseline_lt_lib, base_cb, base_lt,
            "oc_cb_base", "oc_lt_base")
        iso["segments"]["subject"] = _prepare_isolated_pair(
            args.subject_lib, args.subject_lt_lib, subj_cb, subj_lt,
            "oc_cb_subj", "oc_lt_subj")
    except elf_soname.ElfError as exc:
        print(f"[probe] 隔离失败：{exc}", file=sys.stderr)
        iso["error"] = str(exc)
        iso["mode"] = "failed"
        _write_json(os.path.join(args.out_dir, "isolation.json"), iso)
        return 5

    try:
        baseline_doc = run_probe(base_cb, base_lt, catalogue, args.isolation_mode)
        subject_doc = run_probe(subj_cb, subj_lt, catalogue, args.isolation_mode)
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
    distinct = bool(b_dl and s_dl and os.path.realpath(b_dl) != os.path.realpath(s_dl))
    lt_distinct = bool(b_ltdl and s_ltdl and os.path.realpath(b_ltdl) != os.path.realpath(s_ltdl))
    iso["baseline_dladdr_fname"] = b_dl
    iso["subject_dladdr_fname"] = s_dl
    iso["baseline_lt_dladdr_fname"] = b_ltdl
    iso["subject_lt_dladdr_fname"] = s_ltdl
    iso["distinct_objects"] = distinct
    iso["distinct_lt_objects"] = lt_distinct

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
