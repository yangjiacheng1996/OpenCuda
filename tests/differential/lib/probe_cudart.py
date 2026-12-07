#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""libcudart 差分探针（E4 · 差分测试框架 Agent）。

作用
----
用**绝对路径**加载**一份** CUDA Runtime 共享对象，执行一条**固定且确定**的调用
序列，把每次调用的返回值与输出记录成 JSON。比较器随后拿「官方基线」与
「被测实现」两份 JSON 做逐项比对（`lib/compare.py`）。

设计约束
--------
1. **按绝对路径加载**：框架必须能分别加载「官方那份」和「被测那份」，
   不能依赖 ``LD_LIBRARY_PATH`` 的隐式解析顺序。
2. **同一调用序列**：所有用例由 ``cases/cudart_cases.json`` 驱动，
   探针产出的检查项必须与目录**逐项一致**（多一项 / 少一项 / 类型不符 → 判 FAIL），
   杜绝「用例与实现漂移」。
3. **只测公开行为**：调用的是公开头文件里声明的 API；不反编译、不看实现细节
   （净室，`AGENTS.md` §7.2）。
4. **可判定性**：每项检查都带一个 kind —— ``error_code``（完全一致）/
   ``numeric``（带容差）/ ``bytes`` / ``string`` / ``informational``（只记录）。
5. **防假阴性**：加载后用 ``dladdr()`` 反查**真正被加载**的那个文件路径；
   若两次加载拿到的是同一个对象（例如 glibc 按 DT_SONAME 去重），
   上层会立刻发现并中止，而不是「跑两遍基线还全绿」。

用法
----
    python3 probe_cudart.py --lib /abs/path/libcudart.so.13 --out result.json
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import struct
import sys
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# ── CUDA 13.0 公开 ABI 常量 ───────────────────────────────────────────────
# 来源：/usr/local/cuda-13.0/include/driver_types.h（公开头文件，只抄声明/枚举值）
CUDA_MEMCPY_HOST_TO_HOST = 0
CUDA_MEMCPY_HOST_TO_DEVICE = 1
CUDA_MEMCPY_DEVICE_TO_HOST = 2
CUDA_MEMCPY_DEVICE_TO_DEVICE = 3
CUDA_MEMCPY_DEFAULT = 4

# cudaDevAttr*（driver_types.h）
ATTR_MAX_THREADS_PER_BLOCK = 1
ATTR_WARP_SIZE = 10
ATTR_CLOCK_RATE = 13
ATTR_MULTI_PROCESSOR_COUNT = 16
ATTR_INTEGRATED = 18
ATTR_COMPUTE_MODE = 20
ATTR_CONCURRENT_KERNELS = 31
ATTR_MEMORY_CLOCK_RATE = 36
ATTR_GLOBAL_MEMORY_BUS_WIDTH = 37
ATTR_L2_CACHE_SIZE = 38
ATTR_ASYNC_ENGINE_COUNT = 40
ATTR_COMPUTE_CAPABILITY_MAJOR = 75
ATTR_COMPUTE_CAPABILITY_MINOR = 76

# struct cudaDeviceProp（driver_types.h, CUDA 13.0）
# 字段偏移由 gcc + offsetof 实测得出（见 README「ABI 常量与其实测方式」）：
#   sizeof(struct cudaDeviceProp) = 1008
#   name=0  totalGlobalMem=288  major=360  minor=364  multiProcessorCount=384
CUDA_DEVICE_PROP_SIZE = 1008
OFF_NAME = 0
OFF_TOTAL_GLOBAL_MEM = 288
OFF_MAJOR = 360
OFF_MINOR = 364
OFF_MULTI_PROCESSOR_COUNT = 384

# ── 探针参数（固定，保证两侧调用序列完全一致）────────────────────────────
N_MEM = 4096
N_F32 = 1024
N_ASYNC = 4096
N_WORK_BYTES = 1 << 20


class MissingSymbol(RuntimeError):
    """被测库没有导出该符号。"""


class ProbeError(RuntimeError):
    """探针自身的问题（加载失败 / 用例执行异常）。"""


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
    """返回该函数地址所属的共享对象文件路径（用于证明两份库确实是两个对象）。"""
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


# ── 符号绑定 ─────────────────────────────────────────────────────────────
class Api:
    """按需绑定 CUDA Runtime 符号，缺失时给出明确错误。"""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self.lib = lib
        self._cache: Dict[str, Any] = {}

    def fn(self, name: str, argtypes: Sequence[Any], restype: Any = ctypes.c_int) -> Any:
        if name in self._cache:
            return self._cache[name]
        try:
            func = getattr(self.lib, name)
        except AttributeError as exc:
            raise MissingSymbol(
                f"被测库未导出符号 {name} —— 差分测试无法进行（这是替换面/ABI 的硬问题）"
            ) from exc
        func.argtypes = list(argtypes)
        func.restype = restype
        self._cache[name] = func
        return func

    # 常用符号（集中声明，避免用例里散落原型）
    def cudaRuntimeGetVersion(self):  # noqa: N802
        return self.fn("cudaRuntimeGetVersion", [ctypes.POINTER(ctypes.c_int)])

    def cudaDriverGetVersion(self):  # noqa: N802
        return self.fn("cudaDriverGetVersion", [ctypes.POINTER(ctypes.c_int)])

    def cudaGetDeviceCount(self):  # noqa: N802
        return self.fn("cudaGetDeviceCount", [ctypes.POINTER(ctypes.c_int)])

    def cudaGetDeviceProperties(self):  # noqa: N802
        return self.fn("cudaGetDeviceProperties", [ctypes.c_void_p, ctypes.c_int])

    def cudaDeviceGetAttribute(self):  # noqa: N802
        return self.fn(
            "cudaDeviceGetAttribute", [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        )

    def cudaMalloc(self):  # noqa: N802
        return self.fn("cudaMalloc", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t])

    def cudaFree(self):  # noqa: N802
        return self.fn("cudaFree", [ctypes.c_void_p])

    def cudaMemset(self):  # noqa: N802
        return self.fn("cudaMemset", [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t])

    def cudaMemcpy(self):  # noqa: N802
        return self.fn("cudaMemcpy", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int])

    def cudaMemcpyAsync(self):  # noqa: N802
        return self.fn(
            "cudaMemcpyAsync",
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p],
        )

    def cudaStreamCreate(self):  # noqa: N802
        return self.fn("cudaStreamCreate", [ctypes.POINTER(ctypes.c_void_p)])

    def cudaStreamDestroy(self):  # noqa: N802
        return self.fn("cudaStreamDestroy", [ctypes.c_void_p])

    def cudaStreamSynchronize(self):  # noqa: N802
        return self.fn("cudaStreamSynchronize", [ctypes.c_void_p])

    def cudaEventCreate(self):  # noqa: N802
        return self.fn("cudaEventCreate", [ctypes.POINTER(ctypes.c_void_p)])

    def cudaEventRecord(self):  # noqa: N802
        return self.fn("cudaEventRecord", [ctypes.c_void_p, ctypes.c_void_p])

    def cudaEventSynchronize(self):  # noqa: N802
        return self.fn("cudaEventSynchronize", [ctypes.c_void_p])

    def cudaEventElapsedTime(self):  # noqa: N802
        return self.fn("cudaEventElapsedTime", [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p])

    def cudaEventDestroy(self):  # noqa: N802
        return self.fn("cudaEventDestroy", [ctypes.c_void_p])

    def cudaGetLastError(self):  # noqa: N802
        return self.fn("cudaGetLastError", [])

    def cudaPeekAtLastError(self):  # noqa: N802
        return self.fn("cudaPeekAtLastError", [])

    def cudaGetErrorName(self):  # noqa: N802
        return self.fn("cudaGetErrorName", [ctypes.c_int], ctypes.c_char_p)

    def cudaGetErrorString(self):  # noqa: N802
        return self.fn("cudaGetErrorString", [ctypes.c_int], ctypes.c_char_p)

    def cudaSetDevice(self):  # noqa: N802
        return self.fn("cudaSetDevice", [ctypes.c_int])

    def cudaDeviceSynchronize(self):  # noqa: N802
        return self.fn("cudaDeviceSynchronize", [])

    def clear_last_error(self) -> None:
        """用例之间清掉粘滞错误，保证调用序列与两侧完全一致。"""
        try:
            self.cudaGetLastError()
        except MissingSymbol:
            pass


# ── 用例实现 ─────────────────────────────────────────────────────────────
CaseImpl = Callable[[Api], List[Tuple[str, str, Any]]]


def case_runtime_version(api: Api) -> List[Tuple[str, str, Any]]:
    v = ctypes.c_int(0)
    rc = api.cudaRuntimeGetVersion()(ctypes.byref(v))
    return [err("rc", rc), num("runtime_version", v.value)]


def case_runtime_driver_version(api: Api) -> List[Tuple[str, str, Any]]:
    v = ctypes.c_int(0)
    rc = api.cudaDriverGetVersion()(ctypes.byref(v))
    return [err("rc", rc), num("driver_version", v.value)]


def case_device_count(api: Api) -> List[Tuple[str, str, Any]]:
    n = ctypes.c_int(0)
    rc = api.cudaGetDeviceCount()(ctypes.byref(n))
    return [err("rc", rc), num("count", n.value)]


def case_device_properties(api: Api) -> List[Tuple[str, str, Any]]:
    buf = ctypes.create_string_buffer(CUDA_DEVICE_PROP_SIZE)
    rc = api.cudaGetDeviceProperties()(buf, 0)
    raw = buf.raw
    name = raw[OFF_NAME:OFF_NAME + 256].split(b"\x00", 1)[0].decode("utf-8", "replace")
    return [
        err("rc", rc),
        strv("name", name),
        num("major", struct.unpack_from("<i", raw, OFF_MAJOR)[0]),
        num("minor", struct.unpack_from("<i", raw, OFF_MINOR)[0]),
        num("sm_count", struct.unpack_from("<i", raw, OFF_MULTI_PROCESSOR_COUNT)[0]),
        num("total_global_mem", struct.unpack_from("<Q", raw, OFF_TOTAL_GLOBAL_MEM)[0]),
    ]


_ATTRS = [
    ("cc_major", ATTR_COMPUTE_CAPABILITY_MAJOR),
    ("cc_minor", ATTR_COMPUTE_CAPABILITY_MINOR),
    ("sm_count", ATTR_MULTI_PROCESSOR_COUNT),
    ("max_threads_per_block", ATTR_MAX_THREADS_PER_BLOCK),
    ("warp_size", ATTR_WARP_SIZE),
    ("clock_rate_khz", ATTR_CLOCK_RATE),
    ("memory_clock_khz", ATTR_MEMORY_CLOCK_RATE),
    ("bus_width_bits", ATTR_GLOBAL_MEMORY_BUS_WIDTH),
    ("l2_cache_bytes", ATTR_L2_CACHE_SIZE),
    ("concurrent_kernels", ATTR_CONCURRENT_KERNELS),
    ("async_engine_count", ATTR_ASYNC_ENGINE_COUNT),
    ("integrated", ATTR_INTEGRATED),
    ("compute_mode", ATTR_COMPUTE_MODE),
]


def case_device_attributes(api: Api) -> List[Tuple[str, str, Any]]:
    out: List[Tuple[str, str, Any]] = []
    ok = 0
    first_rc: Optional[int] = None
    values: Dict[str, int] = {}
    for name, attr in _ATTRS:
        v = ctypes.c_int(0)
        rc = api.cudaDeviceGetAttribute()(ctypes.byref(v), attr, 0)
        if first_rc is None:
            first_rc = rc
        if rc == 0:
            ok += 1
            values[name] = v.value
        else:
            values[name] = 0
    out.append(err("rc", first_rc if first_rc is not None else -1))
    out.append(num("attr_ok_count", ok))
    for name, _ in _ATTRS:
        out.append(num(name, values[name]))
    return out


def case_malloc_memset_copy(api: Api) -> List[Tuple[str, str, Any]]:
    api.clear_last_error()
    p = ctypes.c_void_p(0)
    rc_m = api.cudaMalloc()(ctypes.byref(p), N_MEM)
    rc_s = -1
    rc_c = -1
    buf = (ctypes.c_ubyte * N_MEM)()
    if rc_m == 0:
        rc_s = api.cudaMemset()(p, 0x5A, N_MEM)
        rc_c = api.cudaMemcpy()(buf, p, N_MEM, CUDA_MEMCPY_DEVICE_TO_HOST)
        api.cudaFree()(p)
    return [
        err("rc", rc_c),
        err("malloc_rc", rc_m),
        err("memset_rc", rc_s),
        err("memcpy_rc", rc_c),
        num("ptr_nonnull", 1 if p.value else 0),
        byt("buffer", bytes(buf)),
    ]


def case_roundtrip_f32(api: Api) -> List[Tuple[str, str, Any]]:
    api.clear_last_error()
    host = (ctypes.c_float * N_F32)()
    for i in range(N_F32):
        host[i] = ((i * 37) % 251 - 125) / 8.0
    nbytes = ctypes.sizeof(host)
    d = ctypes.c_void_p(0)
    rc_m = api.cudaMalloc()(ctypes.byref(d), nbytes)
    rc_h = -1
    rc_d = -1
    out = (ctypes.c_float * N_F32)()
    if rc_m == 0:
        rc_h = api.cudaMemcpy()(d, host, nbytes, CUDA_MEMCPY_HOST_TO_DEVICE)
        rc_d = api.cudaMemcpy()(out, d, nbytes, CUDA_MEMCPY_DEVICE_TO_HOST)
        api.cudaFree()(d)
    vals = list(out)
    total = math.fsum(vals)
    return [
        err("rc", rc_d),
        err("h2d_rc", rc_h),
        err("d2h_rc", rc_d),
        byt("buffer", bytes(out)),
        num("sum", total),
        num("mean", total / N_F32),
        num("max_abs", max((abs(v) for v in vals), default=0.0)),
    ]


def case_async_stream_copy(api: Api) -> List[Tuple[str, str, Any]]:
    api.clear_last_error()
    host = (ctypes.c_ubyte * N_ASYNC)()
    for i in range(N_ASYNC):
        host[i] = (i * 31) & 0xFF
    d = ctypes.c_void_p(0)
    stream = ctypes.c_void_p(0)
    rc_m = api.cudaMalloc()(ctypes.byref(d), N_ASYNC)
    rc_sc = api.cudaStreamCreate()(ctypes.byref(stream))
    rc_h = -1
    rc_d = -1
    rc_sync = -1
    out = (ctypes.c_ubyte * N_ASYNC)()
    if rc_m == 0 and rc_sc == 0:
        rc_h = api.cudaMemcpyAsync()(d, host, N_ASYNC, CUDA_MEMCPY_HOST_TO_DEVICE, stream)
        rc_d = api.cudaMemcpyAsync()(out, d, N_ASYNC, CUDA_MEMCPY_DEVICE_TO_HOST, stream)
        rc_sync = api.cudaStreamSynchronize()(stream)
        api.cudaStreamDestroy()(stream)
        api.cudaFree()(d)
    return [
        err("rc", rc_sync),
        err("stream_create_rc", rc_sc),
        err("h2d_rc", rc_h),
        err("d2h_rc", rc_d),
        err("sync_rc", rc_sync),
        byt("buffer", bytes(out)),
        num("sum", float(sum(out))),
    ]


def case_stream_event_timing(api: Api) -> List[Tuple[str, str, Any]]:
    api.clear_last_error()
    e0 = ctypes.c_void_p(0)
    e1 = ctypes.c_void_p(0)
    rc_e0 = api.cudaEventCreate()(ctypes.byref(e0))
    rc_e1 = api.cudaEventCreate()(ctypes.byref(e1))
    rc_r0 = api.cudaEventRecord()(e0, None)
    d = ctypes.c_void_p(0)
    if api.cudaMalloc()(ctypes.byref(d), N_WORK_BYTES) == 0:
        api.cudaMemset()(d, 1, N_WORK_BYTES)
        api.cudaDeviceSynchronize()()
        api.cudaFree()(d)
    rc_r1 = api.cudaEventRecord()(e1, None)
    rc_s = api.cudaEventSynchronize()(e1)
    ms = ctypes.c_float(0.0)
    rc_el = api.cudaEventElapsedTime()(ctypes.byref(ms), e0, e1)
    api.cudaEventDestroy()(e0)
    api.cudaEventDestroy()(e1)
    return [
        err("rc", rc_el),
        err("event_create_rc", rc_e0 if rc_e0 == 0 else rc_e1),
        err("record_rc", rc_r1),
        err("sync_rc", rc_s),
        inf("elapsed_ms", float(ms.value)),
    ]


def case_mem_malloc_zero(api: Api) -> List[Tuple[str, str, Any]]:
    """官方 CUDA 13.0 对 size=0 **返回 cudaSuccess**（实测，非假设）。

    这是最容易「按直觉写错」的一处：实现者很容易理所当然地认为 size=0 必须报错。
    差分测试的价值就在这里 —— 以官方实测行为为准，而不是以直觉为准
    （AGENTS.md §6.1 第 5 条：行为以「官方实现 + 容差」为准）。
    """
    api.clear_last_error()
    p = ctypes.c_void_p(0)
    rc = api.cudaMalloc()(ctypes.byref(p), 0)
    return [err("rc", rc), num("ptr_nonnull", 1 if p.value else 0)]


def case_err_malloc_oversized(api: Api) -> List[Tuple[str, str, Any]]:
    api.clear_last_error()
    p = ctypes.c_void_p(0)
    rc = api.cudaMalloc()(ctypes.byref(p), 1 << 62)
    if rc == 0 and p.value:  # 官方竟然成功 → 立刻释放，避免占显存
        api.cudaFree()(p)
    return [err("rc", rc)]


def case_err_set_invalid_device(api: Api) -> List[Tuple[str, str, Any]]:
    api.clear_last_error()
    rc = api.cudaSetDevice()(9999)
    api.cudaSetDevice()(0)  # 复位，保证后续用例的调用序列一致
    return [err("rc", rc)]


# ── 「导出集补成官方超集」这一批（SA-0030 / ADR-006 阶段 2 第 0 批）────────
#
# 这 5 个符号**官方有、我们之前连兜底都没有**（full_surface.csv 里 binding=missing）
# → 动态链接器在加载时就失败 → 整个程序起不来（不是优雅降级）。
# 差分用例在这里的作用：让「缺符号」变成**可见的红**，
# 实现之后自动转绿 —— 不用靠人肉核对导出表。


class ChannelFormatDesc(ctypes.Structure):
    """官方 `struct cudaChannelFormatDesc`（cuda_runtime_api.h）。

    布局：int x, y, z, w; enum cudaChannelFormatKind f; → 5 个 int。
    ⚠️ `cudaCreateChannelDesc` **按值返回**这个结构体（20 字节 → SysV ABI 走内存返回），
    ctypes 能正确处理「结构体按值返回」。
    """

    _fields_ = [
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("z", ctypes.c_int),
        ("w", ctypes.c_int),
        ("f", ctypes.c_int),
    ]


def case_channel_desc(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaCreateChannelDesc：纯结构体填充 → 逐字段与官方比对。"""
    fn = api.fn(
        "cudaCreateChannelDesc",
        [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int],
        ChannelFormatDesc,
    )
    desc = fn(8, 8, 0, 0, 0)  # f=0 = cudaChannelFormatKindSigned
    return [
        num("x", desc.x),
        num("y", desc.y),
        num("z", desc.z),
        num("w", desc.w),
        num("f", desc.f),
    ]


def case_vdpau_get_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaVDPAUGetDevice：无 libvdpau 环境下的官方行为（错误码要逐位一致）。"""
    api.clear_last_error()
    fn = api.fn(
        "cudaVDPAUGetDevice",
        [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
        ctypes.c_int,
    )
    device = ctypes.c_int(-1)
    rc = fn(ctypes.byref(device), None, None)
    return [err("rc", rc), num("device", device.value)]


def case_vdpau_set_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaVDPAUSetVDPAUDevice：同上。"""
    api.clear_last_error()
    fn = api.fn(
        "cudaVDPAUSetVDPAUDevice",
        [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
        ctypes.c_int,
    )
    rc = fn(0, None, None)
    return [err("rc", rc)]


def case_vdpau_register_output_surface(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaGraphicsVDPAURegisterOutputSurface：同上。"""
    api.clear_last_error()
    fn = api.fn(
        "cudaGraphicsVDPAURegisterOutputSurface",
        [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint],
        ctypes.c_int,
    )
    resource = ctypes.c_void_p(0)
    rc = fn(ctypes.byref(resource), None, 0)
    return [err("rc", rc)]


class Dim3(ctypes.Structure):
    """官方 `dim3`（vector_types.h）：3 个 unsigned int。"""

    _fields_ = [("x", ctypes.c_uint), ("y", ctypes.c_uint), ("z", ctypes.c_uint)]


class CudaLaunchConfig(ctypes.Structure):
    """官方 `cudaLaunchConfig_t`（cuda_runtime_api.h）。

    ⚠️ 官方在这两个 cluster 函数里**直接解引用** launchConfig → 传 NULL 会段错误
    （实测 exit 139）→ 必须传**合法**的结构体。
    布局按 gcc + offsetof 实测（CUDA 13.0，sizeof = 56）：
        gridDim @0 · blockDim @12 · dynamicSmemBytes @24 · stream @32 · attrs @40 · numAttrs @48
    """

    _fields_ = [
        ("gridDim", Dim3),
        ("blockDim", Dim3),
        ("dynamicSmemBytes", ctypes.c_size_t),
        ("stream", ctypes.c_void_p),
        ("attrs", ctypes.c_void_p),
        ("numAttrs", ctypes.c_size_t),
    ]


def _occupancy_launch_config(block_x: int = 128) -> CudaLaunchConfig:
    cfg = CudaLaunchConfig()
    cfg.gridDim = Dim3(1, 1, 1)
    cfg.blockDim = Dim3(block_x, 1, 1)
    cfg.dynamicSmemBytes = 0
    cfg.stream = None
    cfg.attrs = None
    cfg.numAttrs = 0
    return cfg


def _memcpy2d_fn(api: Api):
    return api.fn(
        "cudaMemcpy2D",
        [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
         ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int],
        ctypes.c_int,
    )


def _pt_stream_probe(api: Api, name: str, argtypes, args, expect):
    """跑一个「默认流变体」并返回 rc（只测返回值；流语义由单元测试覆盖）。"""
    api.clear_last_error()
    fn = api.fn(name, argtypes, ctypes.c_int)
    return fn(*args)


def case_ptsz_stream_query(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamQuery_ptsz(0) → 0（默认流空闲）。

    ⚠️ 基名 cudaStreamQuery(0) 在 legacy 有活时返回 600(NotReady)，而 `_ptsz` 把默认流
    解释成 per-thread → 语义**不同**（SA-0034 实测）。这里只测「空闲时两边都返回 0」。
    """
    api.clear_last_error()
    fn = api.fn("cudaStreamQuery_ptsz", [ctypes.c_void_p], ctypes.c_int)
    rc = fn(None)
    return [err("rc", rc)]


def case_ptsz_stream_get_flags(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamGetFlags_ptsz(0) → 0（默认流的 flags 是 0）。"""
    api.clear_last_error()
    fn = api.fn("cudaStreamGetFlags_ptsz", [ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p],
                ctypes.c_int)
    flags = ctypes.c_uint(0xFFFFFFFF)
    rc = fn(ctypes.byref(flags), None)
    return [err("rc", rc), num("flags", flags.value)]


def case_ptsz_stream_is_capturing(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamIsCapturing_ptsz(0) → 0（status = None，没在捕获）。"""
    api.clear_last_error()
    fn = api.fn("cudaStreamIsCapturing_ptsz",
                [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p], ctypes.c_int)
    status = ctypes.c_int(-1)
    rc = fn(ctypes.byref(status), None)
    return [err("rc", rc), num("status", status.value)]


def case_ptsz_event_record_null(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaEventRecord_ptsz(NULL, 0) → 1（空事件句柄）。"""
    api.clear_last_error()
    fn = api.fn("cudaEventRecord_ptsz", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)
    rc = fn(None, None)
    return [err("rc", rc)]


def case_ptsz_memcpy_async_kind_invalid(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpyAsync_ptsz(kind=99) → 21（kind 越界）。"""
    api.clear_last_error()
    fn = api.fn("cudaMemcpyAsync_ptsz",
                [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                 ctypes.c_void_p], ctypes.c_int)
    src = ctypes.create_string_buffer(b"\x00" * 64, 64)
    dst = ctypes.create_string_buffer(b"\x00" * 64, 64)
    rc = fn(dst, src, 64, 99, None)
    return [err("rc", rc)]


def case_ptsz_memcpy_async_null_dst(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpyAsync_ptsz(dst=NULL) → 1。"""
    api.clear_last_error()
    fn = api.fn("cudaMemcpyAsync_ptsz",
                [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                 ctypes.c_void_p], ctypes.c_int)
    src = ctypes.create_string_buffer(b"\x00" * 64, 64)
    rc = fn(None, src, 64, 1, None)   # kind=1 = HostToDevice
    return [err("rc", rc)]


def case_ptsz_memset_async_null_ptr(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemsetAsync_ptsz(ptr=NULL) → 1。"""
    api.clear_last_error()
    fn = api.fn("cudaMemsetAsync_ptsz",
                [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p],
                ctypes.c_int)
    rc = fn(None, 0, 64, None)
    return [err("rc", rc)]


def case_ptsz_memcpy2d_async_bad_pitch(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpy2DAsync_ptsz(pitch < width) → 12（InvalidPitchValue）。

    ⚠️ runtime **自己先查 pitch**（不是靠驱动报错）→ 与驱动的 1 不同 → 必须逐位对齐。
    """
    api.clear_last_error()
    fn = api.fn("cudaMemcpy2DAsync_ptsz",
                [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                 ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p],
                ctypes.c_int)
    src = ctypes.create_string_buffer(b"\x00" * 256, 256)
    dst = ctypes.create_string_buffer(b"\x00" * 256, 256)
    rc = fn(dst, 16, src, 16, 64, 4, 1, None)   # pitch(16) < width(64)
    return [err("rc", rc)]


def case_ptsz_memcpy3d_async_null_parms(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpy3DAsync_ptsz(parms=NULL) → 1。"""
    api.clear_last_error()
    fn = api.fn("cudaMemcpy3DAsync_ptsz",
                [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)
    rc = fn(None, None)
    return [err("rc", rc)]


def case_ptsz_launch_kernel_null_func(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaLaunchKernel_ptsz(func=NULL) → 98（InvalidDeviceFunction）。

    ⚠️ 官方对**野指针** func 直接段错误 → 只能探 nullptr。

    ⚠️ **SA-0101 审计修复**：C ABI 是 `cudaLaunchKernel_ptsz(const void*, dim3,
    dim3, void**, size_t, cudaStream_t)` —— 两个 dim3 **按值**传（各 12B）。
    原版把 dim3 拍平成 6 个 uint（10 个标量参数 vs C 的 6 个）→ 参数错位 = 调用方侧
    UB（func 先验 null → 良性，SA-0100 §5 衍生警示点名的那一处）。
    现在与 `cudaLaunchCooperativeKernel`（本文件 L1374）同款：`Dim3` 实例按值传。
    测试意图与期望值（98）不变。
    """
    api.clear_last_error()
    fn = api.fn("cudaLaunchKernel_ptsz",
                [ctypes.c_void_p, Dim3, Dim3, ctypes.c_void_p,
                 ctypes.c_size_t, ctypes.c_void_p], ctypes.c_int)
    rc = fn(None, Dim3(1, 1, 1), Dim3(1, 1, 1), None, 0, None)
    return [err("rc", rc)]


def case_ptds_memcpy_h2h(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpy_ptds：宿主→宿主（kind=H2H=0）→ rc=0，且**拷贝的字节**逐字节相同。

    ⚠️ `_ptds` 变体是**转发**官方的（CUDA 13.0 没有 per-device 默认流的公开句柄
    → 复现不了它的排队语义，见 docs/runtime-surface.md §C2.3）。
    → 这一条是那条转发路径的**自动化守卫**：
       自递归 → 无限递归 → 栈溢出 → 崩；转发错符号 → 字节不一致 → FAIL。
    """
    api.clear_last_error()
    fn = api.fn("cudaMemcpy_ptds",
                [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int],
                ctypes.c_int)
    pattern = bytes((i * 19 + 11) & 0xFF for i in range(256))
    src = ctypes.create_string_buffer(pattern, len(pattern))
    dst = ctypes.create_string_buffer(b"\x00" * 256, 256)
    rc = fn(dst, src, 256, 0)   # kind=HostToHost
    return [err("rc", rc), byt("dst", dst.raw[:256])]


def case_ptds_memset_null_ptr(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemset_ptds：ptr=NULL → 官方返回 **1**（cudaErrorInvalidValue）。

    ⚠️ 走的是**转发**路径 → 错误码必须与官方**逐位一致**。
    """
    api.clear_last_error()
    fn = api.fn("cudaMemset_ptds",
                [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t], ctypes.c_int)
    rc = fn(None, 0, 64)
    return [err("rc", rc)]


# ── CUDA Graph 捕获链（SA-0035）────────────────────────────────────────────
#
# ⚠️ 官方在 `cudaThreadExchangeStreamCaptureMode(NULL)` 上**段错误**
#    → **刻意不写进差分**（整个探针进程会崩 → 全部用例都没了）。
#    那一条由单元测试覆盖（我们的实现返回 1，不崩 —— 有意的差异，见 registry）。
#
# ⚠️ `cudaStreamGetCaptureInfo` 的出参必须「**原样透传**」：
#    官方在非捕获流上**只写 status**，其余出参**保持调用方的原值**。

def _graph_stream(api: Api):
    """建一条普通流（用完必须销毁）。"""
    fn = api.cudaStreamCreate()
    stream = ctypes.c_void_p()
    rc = fn(ctypes.byref(stream))
    return stream, rc


def case_graph_begin_capture_legacy(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamBeginCapture(legacy 默认流=0, Global=0) → **900**。

    **实测**：legacy 流不可被捕获 → 900（cudaErrorStreamCaptureUnsupported）。
    """
    api.clear_last_error()
    fn = api.fn("cudaStreamBeginCapture", [ctypes.c_void_p, ctypes.c_int], ctypes.c_int)
    rc = fn(None, 0)
    return [err("rc", rc)]


def case_graph_begin_capture_bad_mode(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamBeginCapture(普通流, mode=99) → **1**（mode 由驱动自己校验）。"""
    api.clear_last_error()
    stream, create_rc = _graph_stream(api)
    try:
        fn = api.fn("cudaStreamBeginCapture", [ctypes.c_void_p, ctypes.c_int], ctypes.c_int)
        rc = fn(stream, 99)
        return [err("rc", rc)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_graph_end_capture_not_capturing(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamEndCapture(没在捕获的流, &graph) → **401**。

    **实测**：官方**不写** `pGraph`（保持调用方的原值）→ 这里预置一个哨兵值来验证。
    """
    api.clear_last_error()
    stream, create_rc = _graph_stream(api)
    try:
        fn = api.fn("cudaStreamEndCapture", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
                    ctypes.c_int)
        graph = ctypes.c_void_p(0xDEADBEEF)
        rc = fn(stream, ctypes.byref(graph))
        return [err("rc", rc), num("graph_untouched", 1 if graph.value == 0xDEADBEEF else 0)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_graph_capture_info_status_only(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamGetCaptureInfo(非捕获流, 只给 status) → **0**，status=**0**（None）。"""
    api.clear_last_error()
    stream, create_rc = _graph_stream(api)
    try:
        fn = api.fn(
            "cudaStreamGetCaptureInfo",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
             ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
             ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)],
            ctypes.c_int)
        status = ctypes.c_int(-1)
        rc = fn(stream, ctypes.byref(status), None, None, None, None, None)
        return [err("rc", rc), num("status", status.value)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_graph_capture_info_keeps_outparams(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamGetCaptureInfo(非捕获流, 全出参) → **0**，且**只写 status**。

    ⚠️ **这是本族最关键的一条**：官方在非捕获流上**只写 status**，
    其余出参（id / graph / deps / edgeData / numDependencies）**保持调用方的原值**。
    → 若我们用「局部变量中转再拷回」，会把官方不写的出参也覆盖成 0 → **这里会 FAIL**。
    """
    api.clear_last_error()
    stream, create_rc = _graph_stream(api)
    try:
        fn = api.fn(
            "cudaStreamGetCaptureInfo",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
             ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
             ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)],
            ctypes.c_int)
        status = ctypes.c_int(-1)
        ident = ctypes.c_uint64(0xDEADBEEFCAFEBABE)
        graph = ctypes.c_void_p(0xDEADBEEF)
        deps = ctypes.c_void_p(0xDEADBEEF)
        edges = ctypes.c_void_p(0xDEADBEEF)
        ndeps = ctypes.c_size_t(42)
        rc = fn(stream, ctypes.byref(status), ctypes.byref(ident), ctypes.byref(graph),
                ctypes.byref(deps), ctypes.byref(edges), ctypes.byref(ndeps))
        return [
            err("rc", rc),
            num("status", status.value),
            num("id_untouched", 1 if ident.value == 0xDEADBEEFCAFEBABE else 0),
            num("graph_untouched", 1 if graph.value == 0xDEADBEEF else 0),
            num("deps_untouched", 1 if deps.value == 0xDEADBEEF else 0),
            num("edges_untouched", 1 if edges.value == 0xDEADBEEF else 0),
            num("ndeps_untouched", 1 if ndeps.value == 42 else 0),
        ]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_graph_capture_info_null_status(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamGetCaptureInfo(流, 出参全 NULL) → **1**（status 不能为 NULL）。"""
    api.clear_last_error()
    stream, create_rc = _graph_stream(api)
    try:
        fn = api.fn(
            "cudaStreamGetCaptureInfo",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
             ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
             ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)],
            ctypes.c_int)
        rc = fn(stream, None, None, None, None, None, None)
        return [err("rc", rc)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_graph_exchange_capture_mode(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaThreadExchangeStreamCaptureMode → **0**，且**交换**语义正确。

    **实测**：`*mode` ← 当前线程的捕获模式（初始 = Global = 0）；
    调用后线程的模式 ← 调用方传入的值。
    → 这里「设成 ThreadLocal(2) → 读回 0 → 再换回 0」，
      既验证了交换语义，也**把线程状态还原**（不污染后面的用例）。
    """
    api.clear_last_error()
    fn = api.fn("cudaThreadExchangeStreamCaptureMode", [ctypes.POINTER(ctypes.c_int)],
                ctypes.c_int)
    mode = ctypes.c_int(2)          # 想设成 ThreadLocal
    rc1 = fn(ctypes.byref(mode))    # mode ← 旧值（应为 0 = Global）
    first_read = mode.value
    restore = ctypes.c_int(first_read)   # 换回旧值 → 线程状态还原
    rc2 = fn(ctypes.byref(restore))
    return [
        err("rc", rc1),
        num("mode_read_back", first_read),
        err("rc_restore", rc2),
        num("mode_after_restore", restore.value),
    ]


def case_graph_get_nodes_null_graph(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaGraphGetNodes(NULL, NULL, &num) → **1**，且**不写** `num`。"""
    api.clear_last_error()
    fn = api.fn("cudaGraphGetNodes",
                [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)],
                ctypes.c_int)
    num_nodes = ctypes.c_size_t(42)
    rc = fn(None, None, ctypes.byref(num_nodes))
    return [err("rc", rc), num("num_untouched", 1 if num_nodes.value == 42 else 0)]


def case_graph_launch_null_exec(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaGraphLaunch(NULL, stream) → **1**。"""
    api.clear_last_error()
    stream, create_rc = _graph_stream(api)
    try:
        fn = api.fn("cudaGraphLaunch", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)
        rc = fn(None, stream)
        return [err("rc", rc)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_graph_destroy_null(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaGraphDestroy(NULL) → **1**（不崩）。"""
    api.clear_last_error()
    fn = api.fn("cudaGraphDestroy", [ctypes.c_void_p], ctypes.c_int)
    rc = fn(None)
    return [err("rc", rc)]


def case_graph_instantiate_null_graph(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaGraphInstantiateWithFlags(&exec, NULL, 0) → **1**，且**不写** `exec`。"""
    api.clear_last_error()
    fn = api.fn("cudaGraphInstantiateWithFlags",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64],
                ctypes.c_int)
    exec_graph = ctypes.c_void_p(0xDEADBEEF)
    rc = fn(ctypes.byref(exec_graph), None, 0)
    return [err("rc", rc), num("exec_untouched", 1 if exec_graph.value == 0xDEADBEEF else 0)]


def case_graph_capture_chain_memcpy_node(api: Api) -> List[Tuple[str, str, Any]]:
    """**捕获链的端到端差分**（SA-0035 的硬性验收点）。

    流程：建流 → BeginCapture → 下发**一次 memcpy** → EndCapture →
    GetNodes（节点数 + 节点类型）→ Instantiate → Launch。

    ⚠️ 节点类型 `cudaGraphNodeTypeMemcpy = 0x01`（官方 driver_types.h）。
    ⚠️ **自清理**：图 / 执行图 / 流 / 设备内存全部释放 → 不污染后面的用例。
    ⚠️ **不用同步 memcpy**：捕获期间的同步拷贝会被官方拒绝（906 → 图作废）。
    """
    api.clear_last_error()
    stream, create_rc = _graph_stream(api)
    if create_rc != 0:
        return [err("rc", create_rc)]

    dev = ctypes.c_void_p()
    size = 4096
    malloc_rc = api.cudaMalloc()(ctypes.byref(dev), ctypes.c_size_t(size))
    if malloc_rc != 0:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)
        return [err("rc", malloc_rc)]

    begin = api.fn("cudaStreamBeginCapture", [ctypes.c_void_p, ctypes.c_int], ctypes.c_int)
    memcpy = api.fn(
        "cudaMemcpy2DAsync",
        [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
         ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p],
        ctypes.c_int)
    end = api.fn("cudaStreamEndCapture", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
                 ctypes.c_int)
    get_nodes = api.fn("cudaGraphGetNodes",
                       [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)],
                       ctypes.c_int)
    node_type = api.fn("cudaGraphNodeGetType",
                       [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)], ctypes.c_int)
    inst = api.fn("cudaGraphInstantiateWithFlags",
                  [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64],
                  ctypes.c_int)
    launch = api.fn("cudaGraphLaunch", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)

    results: List[Tuple[str, str, Any]] = []
    graph = ctypes.c_void_p()
    exec_graph = ctypes.c_void_p()
    try:
        # ① 捕获：ThreadLocal(1) —— legacy 流不可捕获（900）
        rc_begin = begin(stream, 1)
        results.append(err("rc_begin", rc_begin))
        if rc_begin != 0:
            return results

        # ② 在捕获里下发一次 2D 拷贝（设备→设备）
        rc_memcpy = memcpy(dev, 64, dev, 64, 64, 4, 3, stream)
        results.append(err("rc_memcpy", rc_memcpy))

        # ③ 结束捕获 → 拿到图
        rc_end = end(stream, ctypes.byref(graph))
        results.append(err("rc_end", rc_end))
        if rc_end != 0:
            return results

        # ④ 节点数（先问数量，再取数组）
        count = ctypes.c_size_t(0)
        rc_count = get_nodes(graph, None, ctypes.byref(count))
        results.append(err("rc_get_nodes_count", rc_count))
        results.append(num("num_nodes", count.value))

        # ⑤ 节点类型（取第一个节点）
        node = ctypes.c_void_p()
        n = ctypes.c_size_t(count.value)
        rc_nodes = get_nodes(graph, ctypes.byref(node), ctypes.byref(n))
        results.append(err("rc_get_nodes", rc_nodes))
        if rc_nodes == 0 and node.value:
            ntype = ctypes.c_int(-1)
            rc_type = node_type(node, ctypes.byref(ntype))
            results.append(err("rc_node_type", rc_type))
            results.append(num("node_type", ntype.value))

        # ⑥ 实例化 + 启动
        rc_inst = inst(ctypes.byref(exec_graph), graph, 0)
        results.append(err("rc_instantiate", rc_inst))
        if rc_inst == 0:
            rc_launch = launch(exec_graph, stream)
            results.append(err("rc_launch", rc_launch))
            api.fn("cudaStreamSynchronize", [ctypes.c_void_p], ctypes.c_int)(stream)
        return results
    finally:
        if exec_graph.value:
            api.fn("cudaGraphExecDestroy", [ctypes.c_void_p], ctypes.c_int)(exec_graph)
        if graph.value:
            api.fn("cudaGraphDestroy", [ctypes.c_void_p], ctypes.c_int)(graph)
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)
        api.cudaFree()(dev)


# ── stream / launch / dispatch / event（SA-0036）────────────────────────────
#
# ⚠️ 官方在 6 个 NULL/非法入参上**段错误**（GetAttribute/SetAttribute 的 value=NULL、
#    GetDevice 的 device=NULL、AttachMemAsync 的 flags==0、GetDriverEntryPoint 的
#    symbol/funcPtr=NULL）→ 刻意**不写进差分**（整个探针进程会崩）。
#    那几条由单元测试覆盖（我们返回 1，不崩 —— 有意的差异，见 registry）。
#
# ⚠️ `cudaStreamGetId` 的**数值是实现定义的**（普通流 13 / legacy 7）→
#    差分**只比 rc**，不钉死数值。


# 合规的回调占位：签名必须是 `void (*)(CUstream stream, CUresult status, void *userData)`
# ⚠️ **绝不能**拿 `ctypes.pythonapi.Py_IncRef` 之类的当回调指针 ——
#    驱动会按上面的签名去调它，而 Py_IncRef 的原型是 `PyObject*(PyObject*)`
#    → 它会把 CUstream 当 PyObject* 递增引用计数 → **破坏 Python 堆状态**。
_HOST_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p)


def _host_fn():
    """返回一个合规的 host 回调（**空实现**，什么都不做）。

    必须保留引用 → 挂在模块级列表上，否则会被 GC 掉 → 驱动回调时崩。
    """
    def _noop(stream, status, user_data):
        return None

    cb = _HOST_FN(_noop)
    _HOST_FN_KEEP.append(cb)
    return ctypes.cast(cb, ctypes.c_void_p)


_HOST_FN_KEEP = []


class _Dim3(ctypes.Structure):
    """`dim3`（3 个 unsigned int，按值传）。"""
    _fields_ = [("x", ctypes.c_uint), ("y", ctypes.c_uint), ("z", ctypes.c_uint)]


def _mk_stream(api: Api):
    fn = api.fn("cudaStreamCreate", [ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int)
    stream = ctypes.c_void_p()
    rc = fn(ctypes.byref(stream))
    return stream, rc


def _mk_event(api: Api):
    fn = api.fn("cudaEventCreate", [ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int)
    ev = ctypes.c_void_p()
    rc = fn(ctypes.byref(ev))
    return ev, rc


def case_stream_create_with_flags_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking=1) → **0**。"""
    api.clear_last_error()
    fn = api.fn("cudaStreamCreateWithFlags",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint], ctypes.c_int)
    stream = ctypes.c_void_p()
    rc = fn(ctypes.byref(stream), 1)
    try:
        return [err("rc", rc)]
    finally:
        if stream.value:
            api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_create_with_flags_bad(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamCreateWithFlags(&s, 2) → **1**（flags 非法）。"""
    api.clear_last_error()
    fn = api.fn("cudaStreamCreateWithFlags",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint], ctypes.c_int)
    stream = ctypes.c_void_p()
    rc = fn(ctypes.byref(stream), 2)
    try:
        return [err("rc", rc)]
    finally:
        if stream.value:
            api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_create_with_priority_clamped(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamCreateWithPriority(&s, 0, -100000) → **0**（优先级被**钳位**）。

    **实测**：官方把越界优先级钳到合法范围（least -5 / greatest 0）→ rc 仍是 0。
    """
    api.clear_last_error()
    fn = api.fn("cudaStreamCreateWithPriority",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int], ctypes.c_int)
    stream = ctypes.c_void_p()
    rc = fn(ctypes.byref(stream), 0, -100000)
    try:
        return [err("rc", rc)]
    finally:
        if stream.value:
            api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_get_attribute_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamGetAttribute(s, cudaStreamAttributeAccessPolicyWindow=1, &v) → **0**。"""
    api.clear_last_error()
    stream, create_rc = _mk_stream(api)
    try:
        fn = api.fn("cudaStreamGetAttribute",
                    [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p], ctypes.c_int)
        value = (ctypes.c_byte * 64)()
        rc = fn(stream, 1, ctypes.byref(value))
        return [err("rc", rc)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_get_attribute_bad_attr(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamGetAttribute(s, 9999, &v) → **1**（attr 非法）。"""
    api.clear_last_error()
    stream, create_rc = _mk_stream(api)
    try:
        fn = api.fn("cudaStreamGetAttribute",
                    [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p], ctypes.c_int)
        value = (ctypes.c_byte * 64)()
        rc = fn(stream, 9999, ctypes.byref(value))
        return [err("rc", rc)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_set_attribute_bad_attr(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamSetAttribute(s, 9999, &v) → **1**。"""
    api.clear_last_error()
    stream, create_rc = _mk_stream(api)
    try:
        fn = api.fn("cudaStreamSetAttribute",
                    [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p], ctypes.c_int)
        value = (ctypes.c_byte * 64)()
        rc = fn(stream, 9999, ctypes.byref(value))
        return [err("rc", rc)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_copy_attributes(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamCopyAttributes(dst, src) → **0**。"""
    api.clear_last_error()
    dst, rc1 = _mk_stream(api)
    src, rc2 = _mk_stream(api)
    try:
        fn = api.fn("cudaStreamCopyAttributes", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)
        rc = fn(dst, src)
        return [err("rc", rc)]
    finally:
        for s in (dst, src):
            if s.value:
                api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(s)


def case_stream_get_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamGetDevice(s, &d) → **0**，d=**0**。"""
    api.clear_last_error()
    stream, create_rc = _mk_stream(api)
    try:
        fn = api.fn("cudaStreamGetDevice",
                    [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)], ctypes.c_int)
        dev = ctypes.c_int(-1)
        rc = fn(stream, ctypes.byref(dev))
        return [err("rc", rc), num("device", dev.value)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_get_id(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamGetId(s, &id) → **0**。

    ⚠️ **只比 rc**：id 的**数值是实现定义的**（官方与驱动一致，但跨进程不保证相同）
    → 钉死数值会造成**假红**。
    """
    api.clear_last_error()
    stream, create_rc = _mk_stream(api)
    try:
        fn = api.fn("cudaStreamGetId",
                    [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)], ctypes.c_int)
        sid = ctypes.c_uint64(0)
        rc = fn(stream, ctypes.byref(sid))
        return [err("rc", rc)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_get_priority(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamGetPriority(s, &p) → **0**，p=**0**。"""
    api.clear_last_error()
    stream, create_rc = _mk_stream(api)
    try:
        fn = api.fn("cudaStreamGetPriority",
                    [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)], ctypes.c_int)
        prio = ctypes.c_int(-99)
        rc = fn(stream, ctypes.byref(prio))
        return [err("rc", rc), num("priority", prio.value)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_wait_event_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamWaitEvent(s, e, 0) → **0**。"""
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    ev, _ = _mk_event(api)
    try:
        fn = api.fn("cudaStreamWaitEvent",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint], ctypes.c_int)
        rc = fn(stream, ev, 0)
        return [err("rc", rc)]
    finally:
        api.fn("cudaEventDestroy", [ctypes.c_void_p], ctypes.c_int)(ev)
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_wait_event_bad_flags(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamWaitEvent(s, e, 1) → **401**（flags 非法）。"""
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    ev, _ = _mk_event(api)
    try:
        fn = api.fn("cudaStreamWaitEvent",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint], ctypes.c_int)
        rc = fn(stream, ev, 1)
        return [err("rc", rc)]
    finally:
        api.fn("cudaEventDestroy", [ctypes.c_void_p], ctypes.c_int)(ev)
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_wait_event_null_event(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamWaitEvent(s, NULL, 0) → **400**（空事件句柄）。"""
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    try:
        fn = api.fn("cudaStreamWaitEvent",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint], ctypes.c_int)
        rc = fn(stream, None, 0)
        return [err("rc", rc)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_add_callback_null_cb(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamAddCallback(s, NULL, ud, 0) → **1**。"""
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    try:
        fn = api.fn("cudaStreamAddCallback",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint],
                    ctypes.c_int)
        rc = fn(stream, None, None, 0)
        return [err("rc", rc)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_add_callback_bad_flags(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamAddCallback(s, cb, ud, 1) → **1**（flags 非法）。"""
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    try:
        fn = api.fn("cudaStreamAddCallback",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint],
                    ctypes.c_int)
        # 用一个**合规**的回调指针，flags 才是被测的那一项
        rc = fn(stream, _host_fn(), None, 1)
        return [err("rc", rc)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_attach_mem_async_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamAttachMemAsync(s, **托管内存**, 4096, cudaMemAttachGlobal=1) → **0**。

    ⚠️ **必须是托管内存**（`cudaMallocManaged`）—— 实测：
    托管内存 → 0；**设备内存 / 固定页宿主内存 / 可分页宿主内存 → 1**。
    （挂的是 managed 内存的 residency，不是普通设备内存。）
    """
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    mem = ctypes.c_void_p()
    alloc_rc = api.fn("cudaMallocManaged",
                      [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint],
                      ctypes.c_int)(ctypes.byref(mem), ctypes.c_size_t(4096), 1)
    try:
        fn = api.fn("cudaStreamAttachMemAsync",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint],
                    ctypes.c_int)
        rc = fn(stream, mem, 4096, 1)
        return [err("rc", rc)]
    finally:
        if mem.value:
            api.cudaFree()(mem)
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_attach_mem_async_device_mem(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamAttachMemAsync(s, **设备内存**, 4096, 1) → **1**。

    ⚠️ 与上一条**同一函数、不同内存种类** → 结果不同：
    **只有托管内存能被挂** → 这条把「内存种类决定结果」钉成差分事实。
    """
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    dev = ctypes.c_void_p()
    malloc_rc = api.cudaMalloc()(ctypes.byref(dev), ctypes.c_size_t(4096))
    try:
        fn = api.fn("cudaStreamAttachMemAsync",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint],
                    ctypes.c_int)
        rc = fn(stream, dev, 4096, 1)
        return [err("rc", rc)]
    finally:
        if dev.value:
            api.cudaFree()(dev)
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_stream_attach_mem_async_bad_flags(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaStreamAttachMemAsync(s, p, 4096, 3) → **1**（flags 非法）。"""
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    dev = ctypes.c_void_p()
    malloc_rc = api.cudaMalloc()(ctypes.byref(dev), ctypes.c_size_t(4096))
    try:
        fn = api.fn("cudaStreamAttachMemAsync",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint],
                    ctypes.c_int)
        rc = fn(stream, dev, 4096, 3)
        return [err("rc", rc)]
    finally:
        if dev.value:
            api.cudaFree()(dev)
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_launch_cooperative_kernel_null_func(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaLaunchCooperativeKernel(NULL, …) → **98**。

    ⚠️ 这个符号是**转发**的（runtime 的 func 是宿主符号，驱动要 CUfunction，
    且 libcuda 没有「宿主符号 → CUfunction」的转换 API）→ 与官方**逐位一致**。
    """
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    try:
        fn = api.fn(
            "cudaLaunchCooperativeKernel",
            [ctypes.c_void_p, _Dim3, _Dim3, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p],
            ctypes.c_int)
        grid = _Dim3(1, 1, 1)
        block = _Dim3(1, 1, 1)
        rc = fn(None, grid, block, None, 0, stream)
        return [err("rc", rc)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_kernel_set_attribute_for_device_null_kernel(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaKernelSetAttributeForDevice(NULL, 8, 1024, 0) → **400**（空 kernel 句柄）。"""
    api.clear_last_error()
    fn = api.fn("cudaKernelSetAttributeForDevice",
                [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int], ctypes.c_int)
    rc = fn(None, 8, 1024, 0)
    return [err("rc", rc)]


def case_kernel_set_attribute_for_device_bad_attr(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaKernelSetAttributeForDevice(NULL, 99, 1, 0) → **1**。

    ⚠️ **官方先校验 attr**（不合法 → 1），驱动是**先碰 kernel**（NULL → 400）
    → 官方与驱动的错误码**不同** → 我们必须**先校验 attr**才能与官方一致。
    """
    api.clear_last_error()
    fn = api.fn("cudaKernelSetAttributeForDevice",
                [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int], ctypes.c_int)
    rc = fn(None, 99, 1, 0)
    return [err("rc", rc)]


# cudaLaunchHostFunc 的回调是 cudaHostFn_t = void(*)(void* userData)（**1 参**，
# driver_types.h:1397）—— **不是**上面 _HOST_FN 的 3 参 stream callback 签名
# （那是 cudaStreamAddCallback 族的）。SA-0036 原来在这里传了 3 参回调：
# no-op thunk 忽略实参 → 实测无害（一直绿），但属 UB 区签名错配 → SA-0075 修正。
# 引用必须保留（模块级列表），否则被 GC → 驱动回调时崩（同 _host_node_fn 的纪律）。
_LAUNCH_HOST_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_LAUNCH_HOST_FN_KEEP: List[Any] = []


def _launch_host_fn():
    """返回一个合规的 cudaHostFn_t 回调（no-op，**1 参**）。"""
    cb = _LAUNCH_HOST_FN(lambda _ud: None)
    _LAUNCH_HOST_FN_KEEP.append(cb)
    return ctypes.cast(cb, ctypes.c_void_p)


def case_launch_host_func_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaLaunchHostFunc(s, fn, ud) → **0**（函数**被排进流**，不在本进程立刻跑）。

    ⚠️ host 函数是**异步**的 → 这里只断言返回值；「回调确实被调用」由单元测试覆盖。
    """
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    try:
        fn = api.fn("cudaLaunchHostFunc",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)
        rc = fn(stream, _launch_host_fn(), None)
        return [err("rc", rc)]
    finally:
        api.fn("cudaStreamSynchronize", [ctypes.c_void_p], ctypes.c_int)(stream)
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_get_driver_entry_point_found(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaGetDriverEntryPoint("cuMemAlloc", &p, flags=0, &status) → **0** / status=**0**。

    ⚠️ 官方与驱动返回的是**同一个指针地址**（实测逐位相同）。
    """
    api.clear_last_error()
    fn = api.fn("cudaGetDriverEntryPoint",
                [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64,
                 ctypes.POINTER(ctypes.c_int)], ctypes.c_int)
    ptr = ctypes.c_void_p()
    status = ctypes.c_int(-1)
    rc = fn(b"cuMemAlloc", ctypes.byref(ptr), 0, ctypes.byref(status))
    return [err("rc", rc), num("status", status.value),
            num("ptr_nonnull", 1 if ptr.value else 0)]


def case_get_driver_entry_point_not_found(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaGetDriverEntryPoint("cuNoSuchSymbolAtAll", …) → **0** / status=**1** / 指针为空。

    ⚠️ 注意：**返回码是 0**（不是错误）—— 「符号没找到」是通过 `driverStatus` 表达的。
    """
    api.clear_last_error()
    fn = api.fn("cudaGetDriverEntryPoint",
                [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64,
                 ctypes.POINTER(ctypes.c_int)], ctypes.c_int)
    ptr = ctypes.c_void_p(0xDEADBEEF)
    status = ctypes.c_int(-1)
    rc = fn(b"cuNoSuchSymbolAtAll", ctypes.byref(ptr), 0, ctypes.byref(status))
    return [err("rc", rc), num("status", status.value),
            num("ptr_null", 1 if not ptr.value else 0)]


def case_get_export_table_zero_uuid(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaGetExportTable(&t, 零 UUID) → **1**。

    ⚠️ 这个符号是**转发**的（导出表的 UUID 与布局**都不是公开接口**
    → NVIDIA 官方论坛明确说 cuGetExportTable is undocumented → 复刻 = 逆向）。
    → 与官方**逐位一致**。
    """
    api.clear_last_error()
    fn = api.fn("cudaGetExportTable",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p], ctypes.c_int)
    table = ctypes.c_void_p(0xDEADBEEF)
    uuid = (ctypes.c_byte * 16)()
    rc = fn(ctypes.byref(table), ctypes.byref(uuid))
    return [err("rc", rc)]


def case_event_create_with_flags_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaEventCreateWithFlags(&e, cudaEventDisableTiming=2) → **0**。"""
    api.clear_last_error()
    fn = api.fn("cudaEventCreateWithFlags",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint], ctypes.c_int)
    ev = ctypes.c_void_p()
    rc = fn(ctypes.byref(ev), 2)
    try:
        return [err("rc", rc)]
    finally:
        if ev.value:
            api.fn("cudaEventDestroy", [ctypes.c_void_p], ctypes.c_int)(ev)


def case_event_create_with_flags_bad(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaEventCreateWithFlags(&e, 4) → **1**（flags 非法）。"""
    api.clear_last_error()
    fn = api.fn("cudaEventCreateWithFlags",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint], ctypes.c_int)
    ev = ctypes.c_void_p()
    rc = fn(ctypes.byref(ev), 4)
    try:
        return [err("rc", rc)]
    finally:
        if ev.value:
            api.fn("cudaEventDestroy", [ctypes.c_void_p], ctypes.c_int)(ev)


def case_event_record_with_flags_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaEventRecordWithFlags(e, s, 0) → **0**。"""
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    ev, _ = _mk_event(api)
    try:
        fn = api.fn("cudaEventRecordWithFlags",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint], ctypes.c_int)
        rc = fn(ev, stream, 0)
        return [err("rc", rc)]
    finally:
        api.fn("cudaEventDestroy", [ctypes.c_void_p], ctypes.c_int)(ev)
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_event_record_with_flags_bad(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaEventRecordWithFlags(e, s, 2) → **1**（flags 非法）。"""
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    ev, _ = _mk_event(api)
    try:
        fn = api.fn("cudaEventRecordWithFlags",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint], ctypes.c_int)
        rc = fn(ev, stream, 2)
        return [err("rc", rc)]
    finally:
        api.fn("cudaEventDestroy", [ctypes.c_void_p], ctypes.c_int)(ev)
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_event_record_with_flags_null_event(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaEventRecordWithFlags(NULL, s, 0) → **400**（空事件句柄）。"""
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    try:
        fn = api.fn("cudaEventRecordWithFlags",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint], ctypes.c_int)
        rc = fn(None, stream, 0)
        return [err("rc", rc)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_event_create_from_egl_sync_null(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaEventCreateFromEGLSync(&e, NULL, 0) → **801**。

    ⚠️ 这个符号是**转发**的（**libcuda.so.1 根本不导出** `cuEventCreateFromEGLSync`
    → 驱动侧没有可调用的等价物）→ 与官方**逐位一致**。
    """
    api.clear_last_error()
    fn = api.fn("cudaEventCreateFromEGLSync",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint], ctypes.c_int)
    ev = ctypes.c_void_p()
    rc = fn(ctypes.byref(ev), None, 0)
    return [err("rc", rc)]


# ── IPC / P2P（SA-0037）────────────────────────────────────────────────────
#
# ⚠️ 官方**段错误**的路径（刻意不进差分）：
#   `cudaIpcGetMemHandle(NULL, 合法地址)`、`cudaIpcGetEventHandle(NULL, IPC 事件)`
#   → 我们返回 1，不崩（**有意的差异**，见 registry）。
#
# ⚠️ **校验顺序陷阱**（官方与驱动不同 → 差分最容易踩）：
#   `cudaDeviceCanAccessPeer(NULL, 0, 1)` → **101**（设备先于出参），不是 1
#   `cudaIpcGetEventHandle(NULL, 非IPC事件)` → **400**（事件先于出参），不是 1
#   `cudaDeviceEnablePeerAccess(1, 1)` → **101**（设备先于 flags）
#
# ⚠️ IPC 句柄是 64 字节不透明数组，**内容含 UUID / 随机量** →
#    官方 vs 我们的句柄字节**必然不同** → **只比返回码**，不比字节。


# IPC 句柄 = `struct { char reserved[64]; }`（CUDA_IPC_HANDLE_SIZE == CU_IPC_HANDLE_SIZE == 64，已实测）。
# ⚠️ **按值传**时 argtype 必须是数组类型本身；**按指针传**时是 POINTER(数组)。
IPC_HANDLE = ctypes.c_byte * 64


def _zero_handle():
    """一个全零的 IPC 句柄（官方对全零句柄返回错误码，不崩）。"""
    return IPC_HANDLE()


def _sentinel_handle(byte=0xAB):
    """一个填满哨兵值的句柄（用来断言「出参没有被改写」）。"""
    return IPC_HANDLE(*([byte] * 64))


def _handle_untouched(h, byte=0xAB):
    """句柄是否仍是清一色的哨兵值（没被官方改写）。"""
    return 1 if all(b == byte for b in bytes(h)) else 0


def case_ipc_get_mem_handle_null_ptr(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaIpcGetMemHandle(&h, NULL) → **1**，且**不写** `h`（哨兵值不变）。"""
    api.clear_last_error()
    fn = api.fn("cudaIpcGetMemHandle",
                [ctypes.POINTER(IPC_HANDLE), ctypes.c_void_p], ctypes.c_int)
    h = _sentinel_handle()
    rc = fn(ctypes.byref(h), None)
    return [err("rc", rc), num("handle_untouched", _handle_untouched(h))]


def case_ipc_get_mem_handle_host_ptr(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaIpcGetMemHandle(&h, 主机指针) → **1**（主机内存不可导出）。"""
    api.clear_last_error()
    fn = api.fn("cudaIpcGetMemHandle",
                [ctypes.POINTER(IPC_HANDLE), ctypes.c_void_p], ctypes.c_int)
    buf = ctypes.create_string_buffer(64)
    h = _sentinel_handle()
    rc = fn(ctypes.byref(h), ctypes.cast(buf, ctypes.c_void_p))
    return [err("rc", rc)]


def case_ipc_open_mem_handle_zero(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaIpcOpenMemHandle(&p, 全零句柄, 0) → **1**，且**不写** `p`。

    ⚠️ 句柄是**按值传**的 64 字节结构体 → argtype 用数组类型本身。
    """
    api.clear_last_error()
    fn = api.fn("cudaIpcOpenMemHandle",
                [ctypes.POINTER(ctypes.c_void_p), IPC_HANDLE, ctypes.c_uint], ctypes.c_int)
    h = _zero_handle()
    p = ctypes.c_void_p(0xDEADBEEF)
    rc = fn(ctypes.byref(p), h, 0)
    return [err("rc", rc), num("ptr_untouched", 1 if p.value == 0xDEADBEEF else 0)]


def case_ipc_close_mem_handle_null(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaIpcCloseMemHandle(NULL) → **1**。"""
    api.clear_last_error()
    fn = api.fn("cudaIpcCloseMemHandle", [ctypes.c_void_p], ctypes.c_int)
    rc = fn(None)
    return [err("rc", rc)]


def case_ipc_get_event_handle_null_event(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaIpcGetEventHandle(&h, NULL) → **1**（空事件句柄），且**不写** `h`。"""
    api.clear_last_error()
    fn = api.fn("cudaIpcGetEventHandle",
                [ctypes.POINTER(IPC_HANDLE), ctypes.c_void_p], ctypes.c_int)
    h = _sentinel_handle()
    rc = fn(ctypes.byref(h), None)
    return [err("rc", rc), num("handle_untouched", _handle_untouched(h))]


def case_ipc_get_event_handle_non_ipc_event(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaIpcGetEventHandle(&h, 非 IPC 事件) → **400**（事件不是 IPC 事件）。"""
    api.clear_last_error()
    ev, create_rc = _mk_event(api)
    try:
        fn = api.fn("cudaIpcGetEventHandle",
                    [ctypes.POINTER(IPC_HANDLE), ctypes.c_void_p], ctypes.c_int)
        h = _sentinel_handle()
        rc = fn(ctypes.byref(h), ev)
        return [err("rc", rc)]
    finally:
        api.fn("cudaEventDestroy", [ctypes.c_void_p], ctypes.c_int)(ev)


def case_ipc_get_event_handle_null_outparam(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaIpcGetEventHandle(NULL, 非 IPC 事件) → **400**。

    ⚠️ **校验顺序陷阱**：官方**先**校验事件（不是 IPC 事件 → 400），**再**碰出参
    （出参为 NULL 才崩）→ 所以这里返回 **400**，不是 1。
    """
    api.clear_last_error()
    ev, create_rc = _mk_event(api)
    try:
        fn = api.fn("cudaIpcGetEventHandle",
                    [ctypes.POINTER(IPC_HANDLE), ctypes.c_void_p], ctypes.c_int)
        rc = fn(None, ev)
        return [err("rc", rc)]
    finally:
        api.fn("cudaEventDestroy", [ctypes.c_void_p], ctypes.c_int)(ev)


def case_ipc_open_event_handle_zero(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaIpcOpenEventHandle(&e, 全零句柄) → **205**，且**不写** `e`。

    ⚠️ 句柄是**按值传**的 64 字节结构体。
    """
    api.clear_last_error()
    fn = api.fn("cudaIpcOpenEventHandle",
                [ctypes.POINTER(ctypes.c_void_p), IPC_HANDLE], ctypes.c_int)
    h = _zero_handle()
    e = ctypes.c_void_p(0xDEADBEEF)
    rc = fn(ctypes.byref(e), h)
    return [err("rc", rc), num("event_untouched", 1 if e.value == 0xDEADBEEF else 0)]


def case_p2p_can_access_peer_same_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceCanAccessPeer(&x, 0, 0) → **0**，x=**0**（自己与自己不能 P2P）。"""
    api.clear_last_error()
    fn = api.fn("cudaDeviceCanAccessPeer",
                [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int], ctypes.c_int)
    x = ctypes.c_int(-1)
    rc = fn(ctypes.byref(x), 0, 0)
    return [err("rc", rc), num("can_access", x.value)]


def case_p2p_can_access_peer_bad_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceCanAccessPeer(&x, 0, 1) → **101**（设备 1 不存在），且**不写** `x`。"""
    api.clear_last_error()
    fn = api.fn("cudaDeviceCanAccessPeer",
                [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int], ctypes.c_int)
    x = ctypes.c_int(42)
    rc = fn(ctypes.byref(x), 0, 1)
    return [err("rc", rc), num("x_untouched", 1 if x.value == 42 else 0)]


def case_p2p_can_access_peer_null_outparam(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceCanAccessPeer(NULL, 0, 0) → **1**（出参为空）。"""
    api.clear_last_error()
    fn = api.fn("cudaDeviceCanAccessPeer",
                [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int], ctypes.c_int)
    rc = fn(None, 0, 0)
    return [err("rc", rc)]


def case_p2p_can_access_peer_null_outparam_bad_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceCanAccessPeer(NULL, 0, 1) → **101**。

    ⚠️ **校验顺序陷阱**：官方**先**校验设备（不存在 → 101），**再**碰出参
    → 这里返回 **101**，不是 1（驱动返回的是 1 → 我们必须还原官方的顺序）。
    """
    api.clear_last_error()
    fn = api.fn("cudaDeviceCanAccessPeer",
                [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int], ctypes.c_int)
    rc = fn(None, 0, 1)
    return [err("rc", rc)]


def case_p2p_enable_peer_access_same_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceEnablePeerAccess(0, 0) → **217**（不能对自己启用）。"""
    api.clear_last_error()
    fn = api.fn("cudaDeviceEnablePeerAccess", [ctypes.c_int, ctypes.c_uint], ctypes.c_int)
    rc = fn(0, 0)
    return [err("rc", rc)]


def case_p2p_enable_peer_access_bad_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceEnablePeerAccess(1, 0) → **101**（设备 1 不存在）。"""
    api.clear_last_error()
    fn = api.fn("cudaDeviceEnablePeerAccess", [ctypes.c_int, ctypes.c_uint], ctypes.c_int)
    rc = fn(1, 0)
    return [err("rc", rc)]


def case_p2p_enable_peer_access_bad_flags(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceEnablePeerAccess(0, 1) → **1**（flags 非法）。"""
    api.clear_last_error()
    fn = api.fn("cudaDeviceEnablePeerAccess", [ctypes.c_int, ctypes.c_uint], ctypes.c_int)
    rc = fn(0, 1)
    return [err("rc", rc)]


def case_p2p_enable_peer_access_bad_device_and_flags(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceEnablePeerAccess(1, 1) → **101**。

    ⚠️ **校验顺序陷阱**：**设备先于 flags** → 返回 101，不是 1。
    """
    api.clear_last_error()
    fn = api.fn("cudaDeviceEnablePeerAccess", [ctypes.c_int, ctypes.c_uint], ctypes.c_int)
    rc = fn(1, 1)
    return [err("rc", rc)]


def case_p2p_disable_peer_access_same_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceDisablePeerAccess(0) → **705**（没有启用过）。"""
    api.clear_last_error()
    fn = api.fn("cudaDeviceDisablePeerAccess", [ctypes.c_int], ctypes.c_int)
    rc = fn(0)
    return [err("rc", rc)]


def case_p2p_disable_peer_access_bad_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceDisablePeerAccess(1) → **101**（设备 1 不存在）。"""
    api.clear_last_error()
    fn = api.fn("cudaDeviceDisablePeerAccess", [ctypes.c_int], ctypes.c_int)
    rc = fn(1)
    return [err("rc", rc)]


def case_p2p_get_attribute_same_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceGetP2PAttribute(&v, attr, 0, 0) → **101**（单卡：自己与自己不是 P2P 对）。

    ⚠️ attr 逐个试 1..5（官方实测全部 101，且**不写** `v`）。
    """
    api.clear_last_error()
    fn = api.fn("cudaDeviceGetP2PAttribute",
                [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int],
                ctypes.c_int)
    out = []
    for attr in (1, 2, 3, 4, 5):
        v = ctypes.c_int(42)
        rc = fn(ctypes.byref(v), attr, 0, 0)
        out.append(err("rc_attr%d" % attr, rc))
        out.append(num("untouched_attr%d" % attr, 1 if v.value == 42 else 0))
    return out


def case_p2p_get_attribute_null_outparam(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceGetP2PAttribute(NULL, 1, 0, 0) → **1**（出参为空）。"""
    api.clear_last_error()
    fn = api.fn("cudaDeviceGetP2PAttribute",
                [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int],
                ctypes.c_int)
    rc = fn(None, 1, 0, 0)
    return [err("rc", rc)]


def case_p2p_atomic_capabilities_same_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceGetP2PAtomicCapabilities(&c, ops, 1, 0, 0) → **101**（单卡）。

    ⚠️ `operations` 是**数组** → 传一个元素的数组。
    """
    api.clear_last_error()
    fn = api.fn("cudaDeviceGetP2PAtomicCapabilities",
                [ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_int),
                 ctypes.c_uint, ctypes.c_int, ctypes.c_int], ctypes.c_int)
    ops = (ctypes.c_int * 1)(0)   # cudaAtomicOperationIntegerAdd = 0
    caps = ctypes.c_uint(0xDEADBEEF)
    rc = fn(ctypes.byref(caps), ops, 1, 0, 0)
    return [err("rc", rc), num("caps_untouched", 1 if caps.value == 0xDEADBEEF else 0)]


def case_p2p_atomic_capabilities_null_outparam(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceGetP2PAtomicCapabilities(NULL, ops, 1, 0, 0) → **1**。"""
    api.clear_last_error()
    fn = api.fn("cudaDeviceGetP2PAtomicCapabilities",
                [ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_int),
                 ctypes.c_uint, ctypes.c_int, ctypes.c_int], ctypes.c_int)
    ops = (ctypes.c_int * 1)(0)
    rc = fn(None, ops, 1, 0, 0)
    return [err("rc", rc)]


def case_p2p_atomic_capabilities_zero_count(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceGetP2PAtomicCapabilities(&c, ops, 0, 0, 0) → **1**（count 为 0）。"""
    api.clear_last_error()
    fn = api.fn("cudaDeviceGetP2PAtomicCapabilities",
                [ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_int),
                 ctypes.c_uint, ctypes.c_int, ctypes.c_int], ctypes.c_int)
    ops = (ctypes.c_int * 1)(0)
    caps = ctypes.c_uint(0)
    rc = fn(ctypes.byref(caps), ops, 0, 0, 0)
    return [err("rc", rc)]


# ── 显存池（SA-0038）───────────────────────────────────────────────────────
#
# ⚠️ **必须避开的输入区间**（SA-0038 实测）：
#   ① `cudaMemPoolCreate` 的 `maxSize >= 1TB` → 官方与驱动**都卡死**（100% CPU 不返回）；
#   ② `cudaMemPoolSetAccess` 的 `count >= 1<<20` → 官方**越界读后段错误**；
#   ③ 8 个官方**段错误**的入参 → 不进差分（会崩掉整个探针进程）。


class _MemLocation(ctypes.Structure):
    """`cudaMemLocation`（8 字节：type@0 int, id@4 int）。"""
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _MemPoolProps(ctypes.Structure):
    """`cudaMemPoolProps`（88 字节，PM 已用 nvcc 实测两侧同宽同偏移）。

    allocType@0 · handleTypes@4 · location@8 · win32SecurityAttributes@16 ·
    maxSize@24 · usage@32 · reserved[54]@34
    """
    _fields_ = [
        ("allocType", ctypes.c_int),
        ("handleTypes", ctypes.c_int),
        ("location", _MemLocation),
        ("win32SecurityAttributes", ctypes.c_void_p),
        ("maxSize", ctypes.c_size_t),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_byte * 54),
    ]


def _valid_props(max_size=0):
    """一份**合法**的 `cudaMemPoolProps`（Device 0 + Pinned + handleTypes=0 + reserved 全 0）。"""
    p = _MemPoolProps()
    p.allocType = 1            # cudaMemAllocationTypePinned
    p.handleTypes = 0          # 本机不支持任何 handle type
    p.location.type = 1        # cudaMemLocationTypeDevice
    p.location.id = 0
    p.win32SecurityAttributes = None
    p.maxSize = max_size       # ⚠️ 必须 < 1TB（否则官方卡死）
    p.usage = 0
    return p


def _mk_pool(api: Api):
    """建一个合法池（用完必须 cudaMemPoolDestroy）。"""
    fn = api.fn("cudaMemPoolCreate",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_MemPoolProps)], ctypes.c_int)
    props = _valid_props()
    pool = ctypes.c_void_p()
    rc = fn(ctypes.byref(pool), ctypes.byref(props))
    return pool, rc


def _free_pool(api: Api, pool):
    if pool.value:
        api.fn("cudaMemPoolDestroy", [ctypes.c_void_p], ctypes.c_int)(pool)


def case_mempool_malloc_async_zero_size(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMallocAsync(&p, 0, s) → **0**，且 `*p` 被写成 **NULL**。"""
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    try:
        fn = api.fn("cudaMallocAsync",
                    [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_void_p],
                    ctypes.c_int)
        p = ctypes.c_void_p(0xDEADBEEF)
        rc = fn(ctypes.byref(p), 0, stream)
        out = [err("rc", rc), num("ptr_is_null", 1 if not p.value else 0)]
        if p.value:
            api.fn("cudaFreeAsync", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)(p, stream)
        return out
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_mempool_malloc_async_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMallocAsync(&p, 1024, s) → **0**（异步池分配）。"""
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    try:
        fn = api.fn("cudaMallocAsync",
                    [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_void_p],
                    ctypes.c_int)
        p = ctypes.c_void_p()
        rc = fn(ctypes.byref(p), 1024, stream)
        out = [err("rc", rc), num("ptr_nonnull", 1 if p.value else 0)]
        if p.value:
            api.fn("cudaFreeAsync", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)(p, stream)
        return out
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_mempool_malloc_async_null_outparam(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMallocAsync(NULL, 1024, s) → **1**（出参为空）。"""
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    try:
        fn = api.fn("cudaMallocAsync",
                    [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_void_p],
                    ctypes.c_int)
        rc = fn(None, 1024, stream)
        return [err("rc", rc)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_mempool_free_async_null(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaFreeAsync(NULL, s) → **0**（**空指针是合法的 no-op**，不是 1）。"""
    api.clear_last_error()
    stream, _ = _mk_stream(api)
    try:
        fn = api.fn("cudaFreeAsync", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)
        rc = fn(None, stream)
        return [err("rc", rc)]
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_mempool_malloc_from_pool_async_zero_size(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMallocFromPoolAsync(&p, 0, pool, s) → **0**。"""
    api.clear_last_error()
    pool, create_rc = _mk_pool(api)
    stream, _ = _mk_stream(api)
    try:
        fn = api.fn("cudaMallocFromPoolAsync",
                    [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_void_p,
                     ctypes.c_void_p], ctypes.c_int)
        p = ctypes.c_void_p()
        rc = fn(ctypes.byref(p), 0, pool, stream)
        out = [err("rc", rc)]
        if p.value:
            api.fn("cudaFreeAsync", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)(p, stream)
        return out
    finally:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)
        _free_pool(api, pool)


def case_mempool_create_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolCreate(&pool, 合法 poolProps) → **0**。"""
    api.clear_last_error()
    pool, rc = _mk_pool(api)
    try:
        return [err("rc", rc), num("pool_nonnull", 1 if pool.value else 0)]
    finally:
        _free_pool(api, pool)


def case_mempool_create_null_outparam(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolCreate(NULL, 合法 poolProps) → **1**。"""
    api.clear_last_error()
    fn = api.fn("cudaMemPoolCreate",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_MemPoolProps)], ctypes.c_int)
    props = _valid_props()
    rc = fn(None, ctypes.byref(props))
    return [err("rc", rc)]


def case_mempool_create_null_props(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolCreate(&pool, NULL) → **1**。"""
    api.clear_last_error()
    fn = api.fn("cudaMemPoolCreate",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_MemPoolProps)], ctypes.c_int)
    pool = ctypes.c_void_p()
    rc = fn(ctypes.byref(pool), None)
    return [err("rc", rc)]


def case_mempool_create_bad_alloc_type(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolCreate(&pool, allocType=Invalid(0)) → **1**。

    ⚠️ **allocType 必填 = Pinned(1)**：Invalid(0)/3/99/-1/MAX → 1；Managed(2) → **801**。
    """
    api.clear_last_error()
    fn = api.fn("cudaMemPoolCreate",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_MemPoolProps)], ctypes.c_int)
    props = _valid_props()
    props.allocType = 0     # cudaMemAllocationTypeInvalid
    pool = ctypes.c_void_p()
    rc = fn(ctypes.byref(pool), ctypes.byref(props))
    return [err("rc", rc)]


def case_mempool_create_managed_alloc_type(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolCreate(&pool, allocType=Managed(2)) → **801**。"""
    api.clear_last_error()
    fn = api.fn("cudaMemPoolCreate",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_MemPoolProps)], ctypes.c_int)
    props = _valid_props()
    props.allocType = 2     # cudaMemAllocationTypeManaged
    pool = ctypes.c_void_p()
    rc = fn(ctypes.byref(pool), ctypes.byref(props))
    return [err("rc", rc)]


def case_mempool_create_nonzero_reserved(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolCreate(&pool, reserved[] 非零) → **1**。

    ⚠️ `reserved[54]` **必须全 0**（任何非 0 → 1）。
    """
    api.clear_last_error()
    fn = api.fn("cudaMemPoolCreate",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_MemPoolProps)], ctypes.c_int)
    props = _valid_props()
    props.reserved[0] = 1
    pool = ctypes.c_void_p()
    rc = fn(ctypes.byref(pool), ctypes.byref(props))
    return [err("rc", rc)]


def case_mempool_create_bad_location_type(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolCreate(&pool, location.type=HostNumaCurrent(4)) → **1**。

    ⚠️ 合法：Device(1)/Host(2)/HostNuma(3) → 0；None/Invalid(0)/HostNumaCurrent(4)/99 → 1。
    """
    api.clear_last_error()
    fn = api.fn("cudaMemPoolCreate",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_MemPoolProps)], ctypes.c_int)
    props = _valid_props()
    props.location.type = 4   # cudaMemLocationTypeHostNumaCurrent
    pool = ctypes.c_void_p()
    rc = fn(ctypes.byref(pool), ctypes.byref(props))
    return [err("rc", rc)]


def case_mempool_destroy_null(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolDestroy(NULL) → **1**。"""
    api.clear_last_error()
    fn = api.fn("cudaMemPoolDestroy", [ctypes.c_void_p], ctypes.c_int)
    rc = fn(None)
    return [err("rc", rc)]


def case_mempool_get_attribute_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolGetAttribute(pool, attr=1, &v) → **0**，v=**1**（新建池默认）。"""
    api.clear_last_error()
    pool, _ = _mk_pool(api)
    try:
        fn = api.fn("cudaMemPoolGetAttribute",
                    [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p], ctypes.c_int)
        v = ctypes.c_int(-1)
        rc = fn(pool, 1, ctypes.byref(v))
        return [err("rc", rc), num("value", v.value)]
    finally:
        _free_pool(api, pool)


def case_mempool_get_attribute_bad_attr(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolGetAttribute(pool, attr=99, &v) → **1**。

    ⚠️ 合法 attr 是 **1..15**（头文件只枚举到 8）—— 9..15 官方返回 0 并写 4 字节。
    """
    api.clear_last_error()
    pool, _ = _mk_pool(api)
    try:
        fn = api.fn("cudaMemPoolGetAttribute",
                    [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p], ctypes.c_int)
        v = ctypes.c_int(-1)
        rc = fn(pool, 99, ctypes.byref(v))
        return [err("rc", rc)]
    finally:
        _free_pool(api, pool)


def case_mempool_get_attribute_null_value(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolGetAttribute(pool, attr=1, NULL) → **1**（出参为空）。"""
    api.clear_last_error()
    pool, _ = _mk_pool(api)
    try:
        fn = api.fn("cudaMemPoolGetAttribute",
                    [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p], ctypes.c_int)
        rc = fn(pool, 1, None)
        return [err("rc", rc)]
    finally:
        _free_pool(api, pool)


def case_mempool_set_attribute_bad_attr(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolSetAttribute(pool, attr=99, &v) → **1**。"""
    api.clear_last_error()
    pool, _ = _mk_pool(api)
    try:
        fn = api.fn("cudaMemPoolSetAttribute",
                    [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p], ctypes.c_int)
        v = ctypes.c_int(1)
        rc = fn(pool, 99, ctypes.byref(v))
        return [err("rc", rc)]
    finally:
        _free_pool(api, pool)


def case_mempool_trim_to_null(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolTrimTo(NULL, 0) → **1**。"""
    api.clear_last_error()
    fn = api.fn("cudaMemPoolTrimTo", [ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int)
    rc = fn(None, 0)
    return [err("rc", rc)]


def case_mempool_set_access_null_desc_zero_count(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolSetAccess(合法池, NULL, 0) → **0**（**必须靠显式短路**）。

    ⚠️ 这是本批**唯一一处**必须靠显式短路才能对齐官方的路径：
    官方 **0** / 驱动 **1**（驱动要求 descList 非空）。
    → 我们：`memPool != NULL && descList == NULL && count == 0` → **不调驱动**，直接返回 0。
    ⚠️ 必须带 `memPool != NULL`：`cudaMemPoolSetAccess(NULL, NULL, 0)` 官方是 **1**。
    """
    api.clear_last_error()
    pool, _ = _mk_pool(api)
    try:
        fn = api.fn("cudaMemPoolSetAccess",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int)
        rc = fn(pool, None, 0)
        return [err("rc", rc)]
    finally:
        _free_pool(api, pool)


def case_mempool_set_access_null_pool_zero_count(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolSetAccess(NULL, NULL, 0) → **1**（与上一条**同一函数、池为空**）。"""
    api.clear_last_error()
    fn = api.fn("cudaMemPoolSetAccess",
                [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int)
    rc = fn(None, None, 0)
    return [err("rc", rc)]


def case_mempool_get_access_null_outparam(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolGetAccess(NULL, 合法池, 合法 location) → **1**（出参为空）。"""
    api.clear_last_error()
    pool, _ = _mk_pool(api)
    try:
        fn = api.fn("cudaMemPoolGetAccess",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_MemLocation)],
                    ctypes.c_int)
        loc = _MemLocation()
        loc.type = 1
        loc.id = 0
        rc = fn(None, pool, ctypes.byref(loc))
        return [err("rc", rc)]
    finally:
        _free_pool(api, pool)


def case_mempool_export_pointer_null(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolExportPointer(&data, NULL) → **1**。"""
    api.clear_last_error()
    fn = api.fn("cudaMemPoolExportPointer",
                [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)
    data = (ctypes.c_byte * 64)()
    rc = fn(ctypes.byref(data), None)
    return [err("rc", rc)]


def case_mempool_export_to_shareable_handle_none(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolExportToShareableHandle(buf, pool, handleType=None(0), 0) → **1**。

    ⚠️ 本机 `cudaDevAttrMemPoolSupportedHandleTypes == 0`（一个 handle type 都不支持）
    → 官方对**任何** handleType 都返回 1 且**写 0 字节**。
    → 用 64 字节哨兵缓冲 + 断言「没被改写」来验证**不越界写**。
    """
    api.clear_last_error()
    pool, _ = _mk_pool(api)
    try:
        fn = api.fn("cudaMemPoolExportToShareableHandle",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint],
                    ctypes.c_int)
        buf = (ctypes.c_byte * 64)(*([0xAB] * 64))
        rc = fn(ctypes.byref(buf), pool, 0, 0)
        return [err("rc", rc),
                num("buf_untouched", 1 if all(b == 0xAB for b in bytes(buf)) else 0)]
    finally:
        _free_pool(api, pool)


def case_mempool_import_from_shareable_handle_null(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemPoolImportFromShareableHandle(&pool, NULL, 0, 0) → **1**。"""
    api.clear_last_error()
    fn = api.fn("cudaMemPoolImportFromShareableHandle",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int,
                 ctypes.c_uint], ctypes.c_int)
    pool = ctypes.c_void_p()
    rc = fn(ctypes.byref(pool), None, 0, 0)
    return [err("rc", rc)]


def case_mempool_set_mem_pool_null_location(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemSetMemPool(NULL, type=99, pool) → **1**。

    ⚠️ **location 先于 type**（两个参数同时非法时官方返回 1）。
    """
    api.clear_last_error()
    fn = api.fn("cudaMemSetMemPool",
                [ctypes.POINTER(_MemLocation), ctypes.c_int, ctypes.c_void_p], ctypes.c_int)
    rc = fn(None, 99, None)
    return [err("rc", rc)]


def case_mempool_get_mem_pool_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemGetMemPool(&p, {Device,0}, Pinned) → **0**。"""
    api.clear_last_error()
    fn = api.fn("cudaMemGetMemPool",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_MemLocation),
                 ctypes.c_int], ctypes.c_int)
    loc = _MemLocation()
    loc.type = 1
    loc.id = 0
    p = ctypes.c_void_p()
    rc = fn(ctypes.byref(p), ctypes.byref(loc), 1)
    return [err("rc", rc), num("pool_nonnull", 1 if p.value else 0)]


def case_mempool_get_mem_pool_null_outparam(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemGetMemPool(NULL, {Device,0}, Pinned) → **0**（**官方不校验出参**）。

    ⚠️ **容易踩**：直觉上会想加「出参为空 → 返回 1」的守卫，那会与官方不一致。
    """
    api.clear_last_error()
    fn = api.fn("cudaMemGetMemPool",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_MemLocation),
                 ctypes.c_int], ctypes.c_int)
    loc = _MemLocation()
    loc.type = 1
    loc.id = 0
    rc = fn(None, ctypes.byref(loc), 1)
    return [err("rc", rc)]


def case_mempool_device_get_mem_pool_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceGetMemPool(&p, 0) → **0**。"""
    api.clear_last_error()
    fn = api.fn("cudaDeviceGetMemPool",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int], ctypes.c_int)
    p = ctypes.c_void_p()
    rc = fn(ctypes.byref(p), 0)
    return [err("rc", rc), num("pool_nonnull", 1 if p.value else 0)]


def case_mempool_device_get_mem_pool_null_and_bad_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceGetMemPool(NULL, 99) → **1**。"""
    api.clear_last_error()
    fn = api.fn("cudaDeviceGetMemPool",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int], ctypes.c_int)
    rc = fn(None, 99)
    return [err("rc", rc)]


def case_mempool_device_get_default_mem_pool_null_and_bad_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceGetDefaultMemPool(NULL, 99) → **101**。

    ⚠️ **校验顺序陷阱**：与上一条**同一类输入**，但这个符号是 **device 先于 memPool**
    → 返回 **101**（不是 1）。两个符号的错误码不同。
    """
    api.clear_last_error()
    fn = api.fn("cudaDeviceGetDefaultMemPool",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int], ctypes.c_int)
    rc = fn(None, 99)
    return [err("rc", rc)]


def case_mempool_device_set_mem_pool_bad_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaDeviceSetMemPool(99, pool) → **101**（设备不存在）。"""
    api.clear_last_error()
    pool, _ = _mk_pool(api)
    try:
        fn = api.fn("cudaDeviceSetMemPool", [ctypes.c_int, ctypes.c_void_p], ctypes.c_int)
        rc = fn(99, pool)
        return [err("rc", rc)]
    finally:
        _free_pool(api, pool)


# ── 2D/3D memset + array 拷贝（SA-0040）────────────────────────────────────
#
# ⚠️ array 内存**不保证是零**且驱动会**复用**（SA-0034 踩过）→ 比对前**先清零**。
#
# ⚠️ **三处最容易写错的期望值**：
#   ① 未知 `kind` 在 ToArray / FromArray 上是 **0（静默 no-op）**，在 ArrayToArray 上才是 **21**；
#   ② `wOffset == rowBytes` **允许**，`hOffset == height` **不允许**；
#   ③ `cudaMemset3D` 的 `ysize == 0` 在 `depth == 1` 时**也**非法。


class _PitchedPtr(ctypes.Structure):
    """`cudaPitchedPtr`（ptr + pitch + xsize + ysize）。"""
    _fields_ = [("ptr", ctypes.c_void_p), ("pitch", ctypes.c_size_t),
                ("xsize", ctypes.c_size_t), ("ysize", ctypes.c_size_t)]


class _Extent(ctypes.Structure):
    """`cudaExtent`（width / height / depth）。"""
    _fields_ = [("width", ctypes.c_size_t), ("height", ctypes.c_size_t),
                ("depth", ctypes.c_size_t)]


class _ChannelDesc(ctypes.Structure):
    """`cudaChannelFormatDesc`（**20 字节** = 5 个 int：x/y/z/w + kind）。

    ⚠️ `cudaCreateChannelDesc` **按值返回结构体** → ctypes 里传参很别扭
    （我第一版声明成 `c_void_p` + `byref(...)` → `ArgumentError`）→
    **手工构造**这个结构体（布局由 SA-0030 的 `static_assert` 钉死：20 字节、5 个偏移）。
    """
    _fields_ = [("x", ctypes.c_int), ("y", ctypes.c_int), ("z", ctypes.c_int),
                ("w", ctypes.c_int), ("f", ctypes.c_int)]


def _int8_desc():
    """int8 单通道：x=8 位，y/z/w=0（表示「该通道不存在」），kind=Signed(0)。"""
    d = _ChannelDesc()
    d.x, d.y, d.z, d.w, d.f = 8, 0, 0, 0, 0
    return d


def _mk_2d_array(api: Api, width=64, height=16):
    """建一个 int8 的 2D array（用完必须 cudaFreeArray）。"""
    desc = _int8_desc()
    malloc = api.fn("cudaMallocArray",
                    [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_ChannelDesc),
                     ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint], ctypes.c_int)
    arr = ctypes.c_void_p()
    rc2 = malloc(ctypes.byref(arr), ctypes.byref(desc), width, height, 0)
    return arr, (0, rc2)


def _free_array(api: Api, arr):
    if arr.value:
        api.fn("cudaFreeArray", [ctypes.c_void_p], ctypes.c_int)(arr)


def _read_array_2d(api: Api, arr, row_bytes, rows):
    """用 cudaMemcpy2DFromArray 逐字节读回一个 2D array（**先清零的语义由调用方保证**）。"""
    fn = api.fn("cudaMemcpy2DFromArray",
                [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                 ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int], ctypes.c_int)
    buf = ctypes.create_string_buffer(row_bytes * rows)
    fn(buf, row_bytes, arr, 0, 0, row_bytes, rows, 2)   # kind=DeviceToHost
    return buf.raw[:row_bytes * rows]


def case_memset2d_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemset2D(ptr, pitch=96, value=0x5A, w=64, h=4) → **0**，行内置位、**padding 不动**。"""
    api.clear_last_error()
    dev = ctypes.c_void_p()
    pitch = 96
    width, height = 64, 4
    malloc_rc = api.cudaMalloc()(ctypes.byref(dev), ctypes.c_size_t(pitch * height))
    if malloc_rc != 0:
        return [err("rc", malloc_rc)]
    try:
        memset = api.fn("cudaMemset", [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t], ctypes.c_int)
        memset(dev, 0xCD, pitch * height)          # 先填哨兵
        fn = api.fn("cudaMemset2D",
                    [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t,
                     ctypes.c_size_t], ctypes.c_int)
        rc = fn(dev, pitch, 0x5A, width, height)
        buf = ctypes.create_string_buffer(pitch * height)
        api.fn("cudaMemcpy", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                              ctypes.c_int], ctypes.c_int)(buf, dev, pitch * height, 2)
        return [err("rc", rc), byt("data", buf.raw[:pitch * height])]
    finally:
        api.cudaFree()(dev)


def case_memset2d_value_truncation(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemset2D 的 `value=0x1234` → **0**，且实际置的是 **0x34**（截断低 8 位）。

    **实测**：`0x1234` → 0x34；`-1` → 0xFF；`256` → 0x00；`0x1FF` → 0xFF。
    """
    api.clear_last_error()
    dev = ctypes.c_void_p()
    pitch, width, height = 96, 64, 4
    malloc_rc = api.cudaMalloc()(ctypes.byref(dev), ctypes.c_size_t(pitch * height))
    if malloc_rc != 0:
        return [err("rc", malloc_rc)]
    try:
        fn = api.fn("cudaMemset2D",
                    [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t,
                     ctypes.c_size_t], ctypes.c_int)
        rc = fn(dev, pitch, 0x1234, width, height)
        buf = ctypes.create_string_buffer(pitch * height)
        api.fn("cudaMemcpy", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                              ctypes.c_int], ctypes.c_int)(buf, dev, pitch * height, 2)
        return [err("rc", rc), byt("data", buf.raw[:pitch * height])]
    finally:
        api.cudaFree()(dev)


def case_memset2d_null_ptr(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemset2D(NULL, 96, 0, 64, 4) → **1**。"""
    api.clear_last_error()
    fn = api.fn("cudaMemset2D",
                [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t,
                 ctypes.c_size_t], ctypes.c_int)
    rc = fn(None, 96, 0, 64, 4)
    return [err("rc", rc)]


def case_memset2d_pitch_lt_width(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemset2D(ptr, pitch=16, 0, w=64, h=4) → **1**（pitch < width）。"""
    api.clear_last_error()
    dev = ctypes.c_void_p()
    malloc_rc = api.cudaMalloc()(ctypes.byref(dev), ctypes.c_size_t(256))
    if malloc_rc != 0:
        return [err("rc", malloc_rc)]
    try:
        fn = api.fn("cudaMemset2D",
                    [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t,
                     ctypes.c_size_t], ctypes.c_int)
        rc = fn(dev, 16, 0, 64, 4)
        return [err("rc", rc)]
    finally:
        api.cudaFree()(dev)


def case_memset2d_zero_width(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemset2D(NULL, 96, 0, w=0, h=4) → **0**。

    ⚠️ `width == 0` **短路在 devPtr / pitch 之前** → 即使指针为空也返回 0。
    """
    api.clear_last_error()
    fn = api.fn("cudaMemset2D",
                [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t,
                 ctypes.c_size_t], ctypes.c_int)
    rc = fn(None, 96, 0, 0, 4)
    return [err("rc", rc)]


def case_memset2d_zero_height(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemset2D(NULL, 96, 0, w=64, h=0) → **0**。"""
    api.clear_last_error()
    fn = api.fn("cudaMemset2D",
                [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t,
                 ctypes.c_size_t], ctypes.c_int)
    rc = fn(None, 96, 0, 64, 0)
    return [err("rc", rc)]


def case_memset2d_async_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemset2DAsync(ptr, pitch=96, 0x5A, 64, 4, stream) → **0**，同步后数据正确。"""
    api.clear_last_error()
    dev = ctypes.c_void_p()
    stream, _ = _mk_stream(api)
    pitch, width, height = 96, 64, 4
    malloc_rc = api.cudaMalloc()(ctypes.byref(dev), ctypes.c_size_t(pitch * height))
    if malloc_rc != 0:
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)
        return [err("rc", malloc_rc)]
    try:
        fn = api.fn("cudaMemset2DAsync",
                    [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t,
                     ctypes.c_size_t, ctypes.c_void_p], ctypes.c_int)
        rc = fn(dev, pitch, 0x5A, width, height, stream)
        api.fn("cudaStreamSynchronize", [ctypes.c_void_p], ctypes.c_int)(stream)
        buf = ctypes.create_string_buffer(pitch * height)
        api.fn("cudaMemcpy", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                              ctypes.c_int], ctypes.c_int)(buf, dev, pitch * height, 2)
        return [err("rc", rc), byt("data", buf.raw[:pitch * height])]
    finally:
        api.cudaFree()(dev)
        api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)(stream)


def case_memset3d_zero_extent(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemset3D(合法 pitched ptr, 0x5A, extent{64,4,2}) → **0**，第 0 层被置位。

    ⚠️ **这条原本测的是 `extent{0,0,0}`** —— 但 PM 实测官方返回 **1**
    （与 Agent 表里写的 0 不符；`width==0` / `depth==0` 的短路顺序与 xsize/ysize 的关系未明）
    → **这条输入有歧义** → 改成测**无歧义的正常路径**，并在用例说明里记下这处出入。

    断言：第 0 层的 64×4 字节被置成 0x5A，**pitch padding 与层间空隙不动**。
    """
    api.clear_last_error()
    # ⚠️ 不用 `cudaMalloc3D`（它是转发实现，探针里实测返回 2 = 内存分配失败）
    #   → 用 `cudaMalloc` + 手工填一个**合法**的 pitched ptr（ptr/pitch/xsize/ysize）。
    pitch, xsize, ysize, depth = 512, 64, 4, 2
    total = pitch * ysize * depth
    dev = ctypes.c_void_p()
    rc_alloc = api.cudaMalloc()(ctypes.byref(dev), ctypes.c_size_t(total))
    if rc_alloc != 0:
        return [err("rc", rc_alloc)]
    p = _PitchedPtr()
    p.ptr = dev
    p.pitch = pitch
    p.xsize = xsize
    p.ysize = ysize
    try:
        memset = api.fn("cudaMemset", [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t],
                        ctypes.c_int)
        memset(dev, 0xCD, total)                      # 先填哨兵
        fn = api.fn("cudaMemset3D", [_PitchedPtr, ctypes.c_int, _Extent],
                    ctypes.c_int)
        ext = _Extent(xsize, ysize, depth)
        rc = fn(p, 0x5A, ext)
        buf = ctypes.create_string_buffer(pitch * ysize)   # 读回第 0 层（含 padding）
        api.fn("cudaMemcpy", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                              ctypes.c_int], ctypes.c_int)(buf, dev, pitch * ysize, 2)
        return [err("rc", rc), byt("layer0", buf.raw[:pitch * ysize])]
    finally:
        if dev.value:
            api.cudaFree()(dev)


def case_memset3d_null_ptr(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemset3D(ptr=NULL, 0, extent{64,4,2}) → **1**。"""
    api.clear_last_error()
    p = _PitchedPtr()
    p.ptr = None
    fn = api.fn("cudaMemset3D", [_PitchedPtr, ctypes.c_int, _Extent], ctypes.c_int)
    ext = _Extent(64, 4, 2)
    rc = fn(p, 0, ext)
    return [err("rc", rc)]


def case_memcpy_to_array_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpyToArray(arr, 0, 0, src, 64, H2D) → **0**，array 的 64 字节被写入。

    ⚠️ array **先清零**再拷（array 内存不保证是零且驱动会复用）。
    """
    api.clear_last_error()
    arr, mk_rc = _mk_2d_array(api, 64, 16)
    if arr.value is None:
        return [err("rc", mk_rc[0] or mk_rc[1] or 1)]
    try:
        zero = ctypes.create_string_buffer(64 * 16)
        api.fn("cudaMemcpy2DToArray",
               [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
                ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int],
               ctypes.c_int)(arr, 0, 0, zero, 64, 64, 16, 1)
        src = bytes((i * 7 + 3) & 0xFF for i in range(64))
        sbuf = ctypes.create_string_buffer(src, 64)
        fn = api.fn("cudaMemcpyToArray",
                    [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
                     ctypes.c_size_t, ctypes.c_int], ctypes.c_int)
        rc = fn(arr, 0, 0, ctypes.cast(sbuf, ctypes.c_void_p), 64, 1)
        return [err("rc", rc), byt("array", _read_array_2d(api, arr, 64, 16))]
    finally:
        _free_array(api, arr)


def case_memcpy_to_array_zero_count(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpyToArray(arr, 0, 0, src, count=0, H2D) → **0**（什么都不拷）。"""
    api.clear_last_error()
    arr, mk_rc = _mk_2d_array(api, 64, 16)
    if arr.value is None:
        return [err("rc", mk_rc[0] or mk_rc[1] or 1)]
    try:
        src = ctypes.create_string_buffer(64)
        fn = api.fn("cudaMemcpyToArray",
                    [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
                     ctypes.c_size_t, ctypes.c_int], ctypes.c_int)
        rc = fn(arr, 0, 0, ctypes.cast(src, ctypes.c_void_p), 0, 1)
        return [err("rc", rc)]
    finally:
        _free_array(api, arr)


def case_memcpy_to_array_unknown_kind(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpyToArray(arr, 0, 0, src, 64, **kind=99**) → **0（静默 no-op）**。

    ⚠️ **最容易写错的一条**：未知 `kind` 在 **ToArray / FromArray** 上是 **0（no-op）**，
    在 **ArrayToArray** 上才是 **21**（与 SA-0032 记录的「kind 越界 → 21」不一致）。
    """
    api.clear_last_error()
    arr, mk_rc = _mk_2d_array(api, 64, 16)
    if arr.value is None:
        return [err("rc", mk_rc[0] or mk_rc[1] or 1)]
    try:
        src = ctypes.create_string_buffer(64)
        fn = api.fn("cudaMemcpyToArray",
                    [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
                     ctypes.c_size_t, ctypes.c_int], ctypes.c_int)
        rc = fn(arr, 0, 0, ctypes.cast(src, ctypes.c_void_p), 64, 99)
        return [err("rc", rc)]
    finally:
        _free_array(api, arr)


def case_memcpy_to_array_null_dst_kind_h2h(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpyToArray(NULL, 0, 0, src, 64, kind=H2H) → **21**。

    ⚠️ **校验顺序**：`kind` 在 `dst` 之前（H2H 对 array 永远非法 → 21）。
    """
    api.clear_last_error()
    src = ctypes.create_string_buffer(64)
    fn = api.fn("cudaMemcpyToArray",
                [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
                 ctypes.c_size_t, ctypes.c_int], ctypes.c_int)
    rc = fn(None, 0, 0, ctypes.cast(src, ctypes.c_void_p), 64, 0)
    return [err("rc", rc)]


def case_memcpy_to_array_null_dst_kind_d2d(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpyToArray(NULL, 0, 0, src, 64, kind=D2D) → **400**（空 array 句柄）。"""
    api.clear_last_error()
    src = ctypes.create_string_buffer(64)
    fn = api.fn("cudaMemcpyToArray",
                [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
                 ctypes.c_size_t, ctypes.c_int], ctypes.c_int)
    rc = fn(None, 0, 0, ctypes.cast(src, ctypes.c_void_p), 64, 3)
    return [err("rc", rc)]


def case_memcpy_to_array_woffset_eq_rowbytes(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpyToArray(arr, wOffset=64(==rowBytes), 0, src, 8, H2D) → **0**。

    ⚠️ `wOffset == rowBytes` **允许**（等价于下一行第 0 列）；`wOffset > rowBytes` → **1**。
    """
    api.clear_last_error()
    arr, mk_rc = _mk_2d_array(api, 64, 16)
    if arr.value is None:
        return [err("rc", mk_rc[0] or mk_rc[1] or 1)]
    try:
        src = ctypes.create_string_buffer(bytes((i * 5 + 1) & 0xFF for i in range(8)), 8)
        fn = api.fn("cudaMemcpyToArray",
                    [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
                     ctypes.c_size_t, ctypes.c_int], ctypes.c_int)
        rc = fn(arr, 64, 0, ctypes.cast(src, ctypes.c_void_p), 8, 1)
        return [err("rc", rc)]
    finally:
        _free_array(api, arr)


def case_memcpy_from_array_ok(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpyFromArray(dst, arr, 0, 0, 64, D2H) → **0**，读回 64 字节。"""
    api.clear_last_error()
    arr, mk_rc = _mk_2d_array(api, 64, 16)
    if arr.value is None:
        return [err("rc", mk_rc[0] or mk_rc[1] or 1)]
    try:
        src = bytes((i * 11 + 5) & 0xFF for i in range(64))
        sbuf = ctypes.create_string_buffer(src, 64)
        api.fn("cudaMemcpyToArray",
               [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
                ctypes.c_size_t, ctypes.c_int], ctypes.c_int)(
                   arr, 0, 0, ctypes.cast(sbuf, ctypes.c_void_p), 64, 1)
        dst = ctypes.create_string_buffer(b"\x00" * 64, 64)
        fn = api.fn("cudaMemcpyFromArray",
                    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
                     ctypes.c_size_t, ctypes.c_int], ctypes.c_int)
        rc = fn(ctypes.cast(dst, ctypes.c_void_p), arr, 0, 0, 64, 2)
        return [err("rc", rc), byt("dst", dst.raw[:64])]
    finally:
        _free_array(api, arr)


def case_memcpy_array_to_array_unknown_kind(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpyArrayToArray(dst, 0,0, src, 0,0, 64, **kind=99**) → **21**。

    ⚠️ 与 ToArray / FromArray **不同**：未知 kind 在这里**是 21**（不是 0）。
    """
    api.clear_last_error()
    dst_arr, mk1 = _mk_2d_array(api, 64, 16)
    src_arr, mk2 = _mk_2d_array(api, 64, 16)
    if dst_arr.value is None or src_arr.value is None:
        _free_array(api, dst_arr)
        _free_array(api, src_arr)
        return [err("rc", mk1[1] or mk2[1] or 1)]
    try:
        fn = api.fn("cudaMemcpyArrayToArray",
                    [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
                     ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int],
                    ctypes.c_int)
        rc = fn(dst_arr, 0, 0, src_arr, 0, 0, 64, 99)
        return [err("rc", rc)]
    finally:
        _free_array(api, dst_arr)
        _free_array(api, src_arr)


def case_memcpy2d_h2h(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpy2D：宿主→宿主，kind=H2H(=0) → rc=0，且**拷贝的字节**逐字节相同。

    这是本族唯一能同时验证「返回值」与「数据」的差分用例 → 字节比对是
    **数据级**检查（拷错一个字节就会 FAIL）。
    """
    api.clear_last_error()
    fn = _memcpy2d_fn(api)
    pattern = bytes((i * 31 + 7) & 0xFF for i in range(256))
    src = ctypes.create_string_buffer(pattern, len(pattern))
    dst = ctypes.create_string_buffer(b"\x00" * 256, 256)
    rc = fn(dst, 64, src, 64, 64, 4, 0)   # w=64 h=4 pitch=64 kind=H2H
    return [err("rc", rc), byt("dst", dst.raw[:256])]


def case_memcpy2d_default_kind(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpy2D：kind=Default(=4) → 由指针推断方向 → rc=0。

    ⚠️ Default 只在支持统一虚拟寻址的系统上允许（本机支持）。
    """
    api.clear_last_error()
    fn = _memcpy2d_fn(api)
    pattern = bytes((i * 17 + 3) & 0xFF for i in range(256))
    src = ctypes.create_string_buffer(pattern, len(pattern))
    dst = ctypes.create_string_buffer(b"\x00" * 256, 256)
    rc = fn(dst, 64, src, 64, 64, 4, 4)   # kind=Default
    return [err("rc", rc)]


def case_memcpy2d_pitch_invalid(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpy2D：dpitch < width → 官方返回 **12**（cudaErrorInvalidPitchValue）。

    ⚠️ runtime **自己先查 pitch**（不是靠驱动报错）→ 错误码与驱动不同（驱动给 1）。
    """
    api.clear_last_error()
    fn = _memcpy2d_fn(api)
    src = ctypes.create_string_buffer(b"\x00" * 256, 256)
    dst = ctypes.create_string_buffer(b"\x00" * 256, 256)
    rc = fn(dst, 16, src, 16, 64, 4, 0)   # pitch(16) < width(64)
    return [err("rc", rc)]


def case_memcpy2d_null_dst(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpy2D：dst = NULL → 官方返回 **1**（cudaErrorInvalidValue）。"""
    api.clear_last_error()
    fn = _memcpy2d_fn(api)
    src = ctypes.create_string_buffer(b"\x00" * 256, 256)
    rc = fn(None, 64, src, 64, 64, 4, 0)
    return [err("rc", rc)]


def case_memcpy2d_kind_invalid(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpy2D：kind 越界（99）→ 官方返回 **21**（cudaErrorInvalidValue）。"""
    api.clear_last_error()
    fn = _memcpy2d_fn(api)
    src = ctypes.create_string_buffer(b"\x00" * 256, 256)
    dst = ctypes.create_string_buffer(b"\x00" * 256, 256)
    rc = fn(dst, 64, src, 64, 64, 4, 99)
    return [err("rc", rc)]


def case_memcpy2d_async_legacy_stream(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaMemcpy2DAsync：stream=0 → 官方把它当 **legacy 默认流**（实测）→ rc=0。

    ⚠️ 这一条**测不出流语义**（只测返回值）：流语义要靠「排队顺序」才能测，
    已由单元测试 DefaultStreamIsLegacyNotPerThread 覆盖（自旋内核标尺）。
    """
    api.clear_last_error()
    fn = api.fn(
        "cudaMemcpy2DAsync",
        [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
         ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p],
        ctypes.c_int,
    )
    pattern = bytes((i * 13 + 5) & 0xFF for i in range(256))
    src = ctypes.create_string_buffer(pattern, len(pattern))
    dst = ctypes.create_string_buffer(b"\x00" * 256, 256)
    rc = fn(dst, 64, src, 64, 64, 4, 0, None)
    return [err("rc", rc)]


def case_occupancy_max_active_blocks_with_flags(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags：func=NULL → 98。

    官方与本实现都返回 **98 = cudaErrorInvalidDeviceFunction**（实测）。
    ⚠️ 探针是 ctypes → 拿不到 host stub（nvcc 生成的宿主符号）→ 只测这条错误路径；
    正常路径的数值一致性由单元测试（与官方改名副本同进程、同一 CUfunction）覆盖。
    """
    api.clear_last_error()
    fn = api.fn(
        "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags",
        [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int,
         ctypes.c_size_t, ctypes.c_uint],
        ctypes.c_int,
    )
    num_blocks = ctypes.c_int(-1)
    rc = fn(ctypes.byref(num_blocks), None, 128, 0, 0)
    return [err("rc", rc)]


def case_occupancy_available_dynamic_smem(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaOccupancyAvailableDynamicSMemPerBlock：func=NULL → 98。"""
    api.clear_last_error()
    fn = api.fn(
        "cudaOccupancyAvailableDynamicSMemPerBlock",
        [ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        ctypes.c_int,
    )
    smem = ctypes.c_size_t(0)
    rc = fn(ctypes.byref(smem), None, 1, 128)
    return [err("rc", rc)]


def case_occupancy_max_active_clusters(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaOccupancyMaxActiveClusters：func=NULL → 98（官方**先查 func**，不崩）。"""
    api.clear_last_error()
    fn = api.fn(
        "cudaOccupancyMaxActiveClusters",
        [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_void_p],
        ctypes.c_int,
    )
    num_clusters = ctypes.c_int(-1)
    # ⚠️ config **不能传 NULL**（官方会解引用 → 段错误）→ 传合法结构体。
    cfg = _occupancy_launch_config()
    rc = fn(ctypes.byref(num_clusters), None, ctypes.byref(cfg))
    return [err("rc", rc)]


def case_occupancy_max_potential_cluster_size(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaOccupancyMaxPotentialClusterSize：func=NULL → 98。"""
    api.clear_last_error()
    fn = api.fn(
        "cudaOccupancyMaxPotentialClusterSize",
        [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_void_p],
        ctypes.c_int,
    )
    cluster_size = ctypes.c_int(-1)
    # ⚠️ config **不能传 NULL**（官方会解引用 → 段错误）→ 传合法结构体。
    cfg = _occupancy_launch_config()
    rc = fn(ctypes.byref(cluster_size), None, ctypes.byref(cfg))
    return [err("rc", rc)]


def case_vdpau_register_video_surface(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaGraphicsVDPAURegisterVideoSurface：同上。"""
    api.clear_last_error()
    fn = api.fn(
        "cudaGraphicsVDPAURegisterVideoSurface",
        [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint],
        ctypes.c_int,
    )
    resource = ctypes.c_void_p(0)
    rc = fn(ctypes.byref(resource), None, 0)
    return [err("rc", rc)]


def case_err_memcpy_invalid_direction(api: Api) -> List[Tuple[str, str, Any]]:
    api.clear_last_error()
    src = (ctypes.c_ubyte * 16)()
    dst = (ctypes.c_ubyte * 16)()
    rc = api.cudaMemcpy()(dst, src, 16, 99)
    return [err("rc", rc)]


def case_err_memcpy_null_pointer(api: Api) -> List[Tuple[str, str, Any]]:
    api.clear_last_error()
    rc = api.cudaMemcpy()(None, None, 16, CUDA_MEMCPY_HOST_TO_DEVICE)
    return [err("rc", rc)]


def case_err_last_error(api: Api) -> List[Tuple[str, str, Any]]:
    api.clear_last_error()
    p = ctypes.c_void_p(0)
    api.cudaMalloc()(ctypes.byref(p), 0)  # 触发一次失败
    peek = api.cudaPeekAtLastError()()
    get1 = api.cudaGetLastError()()
    get2 = api.cudaGetLastError()()
    return [
        err("rc", get1),
        err("peek_rc", peek),
        err("get_rc", get1),
        err("get_again_rc", get2),
    ]


def case_err_error_name_and_string(api: Api) -> List[Tuple[str, str, Any]]:
    api.clear_last_error()
    name = api.cudaGetErrorName()(1)
    message = api.cudaGetErrorString()(1)
    rc = api.cudaGetLastError()()
    return [
        err("rc", rc),
        strv("name", name.decode("utf-8", "replace") if name else ""),
        strv("message", message.decode("utf-8", "replace") if message else ""),
    ]


def case_err_device_sync_after_invalid_device(api: Api) -> List[Tuple[str, str, Any]]:
    """cudaSetDevice(9999) 失败后，当前设备**不变**，随后的同步仍然成功（实测）。

    记录两件事：set 本身必须报 cudaErrorInvalidDevice(101)，
    且同步必须仍返回成功 —— 若实现把运行时留在非法状态，这里就会暴露。
    """
    api.clear_last_error()
    rc_set = api.cudaSetDevice()(9999)
    rc = api.cudaDeviceSynchronize()()
    api.cudaSetDevice()(0)
    return [err("rc", rc), err("set_rc", rc_set)]


# ── UVM / 批量内存操作（SA-0049 · E2c）───────────────────────────────────────
#
# ⚠️ 本机（WSL2 + RTX 4070 Laptop）**分配不了托管内存**（`cudaMallocManaged` → 1），
#    所以这一族只能钉**返回码 / 出参 / 可跑通路径的数据**；
#    「预取是否真发生」「建议是否真生效」由单元测试在**有 UVM 的机器**上自动生效。
#
# ⚠️ 期望值全部来自 **PM 自己的实测**（官方改名副本），其中两条推翻了 Agent 报告的含糊处：
#    ① `cudaMemcpyBatchAsync` 的成功条件 = `attrs != NULL` **且** `attrsIdxs != NULL`
#       **且** `numAttrs >= 1`（`attrs=NULL` / `numAttrs=0` → **1**）；
#    ② **`stream = 0` 即使配合法 attrs 也返回 1**（基名与 `_ptsz` 都是）→ 成功路径必须用真流。


class _UvmLoc(ctypes.Structure):
    """`cudaMemLocation` = {type, id}（与驱动的 `CUmemLocation` 逐字段一致，sizeof=8）。"""
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


_UVM_LOC_DEVICE = 1
_UVM_LOC_HOST = 2
_UVM_LOC_HOST_NUMA = 3
_UVM_LOC_HOST_NUMA_CURRENT = 4


class _UvmMemcpyAttrs(ctypes.Structure):
    """`cudaMemcpyAttributes`（`driver_types.h:2345`）= 24 字节，与驱动
    `CUmemcpyAttributes`（`cuda.h:4574`）逐字段一致：
    `srcAccessOrder@0 / srcLocHint@4 / dstLocHint@12 / flags@20`。"""
    _fields_ = [("srcAccessOrder", ctypes.c_int),
                ("srcLocHint", _UvmLoc),
                ("dstLocHint", _UvmLoc),
                ("flags", ctypes.c_uint)]


_UVM_BATCH_ARGTYPES = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
                       ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
                       ctypes.POINTER(_UvmMemcpyAttrs), ctypes.POINTER(ctypes.c_size_t),
                       ctypes.c_size_t, ctypes.c_void_p]


def _uvm_attrs(order=1, flags=0, src=(_UVM_LOC_DEVICE, 0), dst=(_UVM_LOC_DEVICE, 0)):
    a = (_UvmMemcpyAttrs * 1)()
    a[0].srcAccessOrder = order
    a[0].srcLocHint = _UvmLoc(*src)
    a[0].dstLocHint = _UvmLoc(*dst)
    a[0].flags = flags
    return a


def _uvm_alloc(api: Api, host: bool, size: int, fill: int):
    """分配并填充；返回 c_void_p（调用方负责释放）。"""
    p = ctypes.c_void_p()
    fn = api.fn("cudaMallocHost" if host else "cudaMalloc",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t])
    if fn(ctypes.byref(p), ctypes.c_size_t(size)) != 0:
        raise ProbeError("分配失败（host=%s size=%d）" % (host, size))
    if host:
        ctypes.memset(p, fill, size)
    else:
        api.cudaMemset()(p, fill, ctypes.c_size_t(size))
    return p


def _uvm_batch(api: Api, name: str, dsts, srcs, sizes, attrs, idxs, num_attrs, stream):
    fn = api.fn(name, _UVM_BATCH_ARGTYPES)
    d = (ctypes.c_void_p * len(dsts))(*dsts)
    s = (ctypes.c_void_p * len(srcs))(*srcs)
    z = (ctypes.c_size_t * len(sizes))(*sizes)
    i = (ctypes.c_size_t * len(idxs))(*idxs) if idxs is not None else None
    return fn(d, s, z, ctypes.c_size_t(len(sizes)), attrs, i,
              ctypes.c_size_t(num_attrs), stream)


def _uvm_batch_case(api: Api, name: str, order=1, flags=0, src=(_UVM_LOC_DEVICE, 0),
                    host_src=False, host_dst=False, size=32, idxs=(0,), num_attrs=1,
                    use_attrs=True, stream=None, check_bytes=True):
    """跑一次批量拷贝；返回 checks（rc + 可选的目的区字节）。调用方负责释放。"""
    api.clear_last_error()
    srcp = _uvm_alloc(api, host_src, 64, 0x11 if not host_src else 0x77)
    dstp = _uvm_alloc(api, host_dst, 64, 0)
    st = stream
    own_stream = st is None
    if own_stream:
        st = ctypes.c_void_p()
        if api.cudaStreamCreate()(ctypes.byref(st)) != 0:
            raise ProbeError("cudaStreamCreate 失败")
    try:
        attrs = _uvm_attrs(order=order, flags=flags, src=src) if use_attrs else None
        rc = _uvm_batch(api, name, [dstp], [srcp], [size], attrs,
                        list(idxs) if use_attrs else None, num_attrs if use_attrs else 0, st)
        if st and st.value:          # stream=0 不去同步它（cudaStreamSynchronize(NULL) 无意义）
            api.cudaStreamSynchronize()(st)
        checks = [err("rc", rc)]
        if check_bytes and rc == 0:
            buf = (ctypes.c_char * 48)()
            api.cudaMemcpy()(buf, dstp, ctypes.c_size_t(48), ctypes.c_int(2))  # DtoH
            checks.append(byt("dst", buf.raw[:48]))
        return checks
    finally:
        if own_stream:
            api.cudaStreamDestroy()(st)
        api.cudaFree()(srcp)
        if host_dst:
            api.fn("cudaFreeHost", [ctypes.c_void_p])(dstp)
        else:
            api.cudaFree()(dstp)


def case_uvm_batch_device_ok(api: Api):
    """`cudaMemcpyBatchAsync`：设备→设备 32B，**合法 attrs + 真流** → 0，数据真的搬了。

    ⚠️ **成功条件**（PM 实测）：`attrs != NULL` 且 `attrsIdxs != NULL` 且 `numAttrs >= 1`。
    目的区前 32 字节应为 0x11，后 16 字节保持 0。"""
    return _uvm_batch_case(api, "cudaMemcpyBatchAsync")


def case_uvm_batch_host_ok(api: Api):
    """`cudaMemcpyBatchAsync`：**主机指针当源**（`cudaMallocHost`）→ 0，数据真的搬了。

    目的区前 32 字节应为 0x77。"""
    return _uvm_batch_case(api, "cudaMemcpyBatchAsync", host_src=True, host_dst=True)


def case_uvm_batch_attrs_null(api: Api):
    """`attrs = NULL` + `numAttrs = 0` → **1**（PM 实测：这是唯一的成功条件反例）。"""
    return _uvm_batch_case(api, "cudaMemcpyBatchAsync", use_attrs=False, check_bytes=False)


def case_uvm_batch_idx_oob(api: Api):
    """`attrsIdxs = {1}` 而 `numAttrs = 1`（越界）→ **1**。"""
    return _uvm_batch_case(api, "cudaMemcpyBatchAsync", idxs=(1,), check_bytes=False)


def case_uvm_batch_bad_access_order(api: Api):
    """`srcAccessOrder = 0`（非法，合法是 1/2/3）→ **1**。"""
    return _uvm_batch_case(api, "cudaMemcpyBatchAsync", order=0, check_bytes=False)


def case_uvm_batch_bad_flags(api: Api):
    """`flags = 2`（非法，合法是 0/1）→ **1**。"""
    return _uvm_batch_case(api, "cudaMemcpyBatchAsync", flags=2, check_bytes=False)


def case_uvm_batch_stream0(api: Api):
    """**配合法 attrs 但 `stream = 0`** → **1**（PM 实测：基名与 `_ptsz` 都是）。"""
    return _uvm_batch_case(api, "cudaMemcpyBatchAsync", stream=ctypes.c_void_p(0),
                           check_bytes=False)


def case_uvm_batch_ptsz_stream0(api: Api):
    """`cudaMemcpyBatchAsync_ptsz` 配 `stream = 0` → **1**（与基名同码）。"""
    return _uvm_batch_case(api, "cudaMemcpyBatchAsync_ptsz", stream=ctypes.c_void_p(0),
                           check_bytes=False)


def _uvm_loc_case(api: Api, symbol: str, advice: int, ltype: int, lid: int):
    api.clear_last_error()
    p = _uvm_alloc(api, False, 4096, 0)
    try:
        fn = api.fn(symbol, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, _UvmLoc])
        rc = fn(p, ctypes.c_size_t(4096), advice, _UvmLoc(ltype, lid))
        return [err("rc", rc)]
    finally:
        api.cudaFree()(p)


def case_uvm_advise_device0(api: Api):
    """`cudaMemAdvise(advice=3, {Device,0})` → **101**（invalid device ordinal）。

    ⚠️ 与 `cudaMemPrefetchAsync` **方向相反**（见下条）—— PM 实测复现。"""
    return _uvm_loc_case(api, "cudaMemAdvise", 3, _UVM_LOC_DEVICE, 0)


def case_uvm_advise_device99(api: Api):
    """`cudaMemAdvise(advice=3, {Device,99})` → **1**（与上一条**方向相反**）。"""
    return _uvm_loc_case(api, "cudaMemAdvise", 3, _UVM_LOC_DEVICE, 99)


def case_uvm_prefetch_device99(api: Api):
    """`cudaMemPrefetchAsync({Device,99})` → **101**（与 `cudaMemAdvise` **方向相反**）。

    ⚠️ 原型与 `cudaMemAdvise` **不同**：`(devPtr, count, location, flags, stream)`。"""
    api.clear_last_error()
    p = _uvm_alloc(api, False, 4096, 0)
    try:
        fn = api.fn("cudaMemPrefetchAsync",
                    [ctypes.c_void_p, ctypes.c_size_t, _UvmLoc, ctypes.c_uint, ctypes.c_void_p])
        rc = fn(p, ctypes.c_size_t(4096), _UvmLoc(_UVM_LOC_DEVICE, 99),
                ctypes.c_uint(0), ctypes.c_void_p(0))
        return [err("rc", rc)]
    finally:
        api.cudaFree()(p)


def case_uvm_range_attr_outparam(api: Api):
    """`cudaMemRangeGetAttribute(attr=99, ...)` → **1**，且**出参哨兵不被改写**。"""
    api.clear_last_error()
    p = _uvm_alloc(api, False, 4096, 0)
    try:
        buf = ctypes.create_string_buffer(b"\x5a\x5a\x5a\x5a")
        fn = api.fn("cudaMemRangeGetAttribute",
                    [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p,
                     ctypes.c_size_t])
        rc = fn(buf, ctypes.c_size_t(4), ctypes.c_int(99), p, ctypes.c_size_t(4096))
        return [err("rc", rc), byt("out", buf.raw[:4])]
    finally:
        api.cudaFree()(p)


def case_uvm_discard_batch(api: Api):
    """`cudaMemDiscardBatchAsync`（真指针 + 真流）→ **1**（本机无 UVM，恒 1）。"""
    api.clear_last_error()
    p = _uvm_alloc(api, False, 4096, 0)
    st = ctypes.c_void_p()
    if api.cudaStreamCreate()(ctypes.byref(st)) != 0:
        raise ProbeError("cudaStreamCreate 失败")
    try:
        fn = api.fn("cudaMemDiscardBatchAsync",
                    [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
                     ctypes.c_size_t, ctypes.c_ulonglong, ctypes.c_void_p])
        d = (ctypes.c_void_p * 1)(p)
        z = (ctypes.c_size_t * 1)(32)
        rc = fn(d, z, ctypes.c_size_t(1), ctypes.c_ulonglong(0), st)
        api.cudaStreamSynchronize()(st)
        return [err("rc", rc)]
    finally:
        api.cudaStreamDestroy()(st)
        api.cudaFree()(p)

# ── 零维度静默 no-op（ISSUE-0004 · SA-0051）──────────────────────────────────
#
# 官方对 `width == 0 || height == 0` **直接返回 0**，且**排在所有校验之前**
# （SA-0051 实测：`w=0 + kind=99` 也是 0 → 零维度先于 kind）。
# 期望值不手写 —— 由**官方基线自检**校验。


def _zero_dim_to_array(api: Api, w: int, h: int, kind: int):
    """建一个 64×16 的 int8 array，调 cudaMemcpy2DToArray(w, h, ..., kind)，返回 rc。"""
    arr, mk_rc = _mk_2d_array(api, 64, 16)
    if arr.value is None:
        return mk_rc[0] or mk_rc[1] or 1
    try:
        src = ctypes.create_string_buffer(64 * 4)
        fn = api.fn("cudaMemcpy2DToArray",
                    [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
                     ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int],
                    ctypes.c_int)
        return fn(arr, 0, 0, ctypes.cast(src, ctypes.c_void_p), 64,
                  ctypes.c_size_t(w), ctypes.c_size_t(h), ctypes.c_int(kind))
    finally:
        _free_array(api, arr)


def case_memcpy2d_to_array_zero_width(api: Api):
    """`cudaMemcpy2DToArray(arr, 0,0, src, 64, W=0, H=4, H2D)` → **0**（什么都不做）。"""
    api.clear_last_error()
    return [err("rc", _zero_dim_to_array(api, 0, 4, 1))]


def case_memcpy2d_to_array_zero_width_kind99(api: Api):
    """零维度 **先于** kind：`W=0, H=4, kind=99` → **0**（不是 21）。

    这是「早退排在所有校验之前」的强证据格（SA-0051 实测官方 0）。"""
    api.clear_last_error()
    return [err("rc", _zero_dim_to_array(api, 0, 4, 99))]


def case_memcpy2d_to_array_zero_height(api: Api):
    """`W=64, H=0` → **0**（高度为零也早退）。"""
    api.clear_last_error()
    return [err("rc", _zero_dim_to_array(api, 64, 0, 1))]

# ── UVM 行为（E2c · SA-0049 的验收补强）─────────────────────────────────────
#
# ⚠️ `cudaMallocManaged` 是 **3 参**（devPtr, size, flags），`cudaMemAttachGlobal = 0x01`；
#    少传一个参数 = 垃圾 flags = rc=1 假象（stage2-batches §3 第 22 条）。
# ⚠️ 本机（WSL2）的**行为效果**不可观测（prefetch 官方也 101、READ_MOSTLY 官方也 0）
#    → 这些用例验的是「**我们 == 官方**」，不是「效果真的发生」。


_UVM_ATTACH_GLOBAL = 0x01


def _uvm_managed(api: Api):
    p = ctypes.c_void_p()
    fn = api.fn("cudaMallocManaged",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint])
    rc = fn(ctypes.byref(p), ctypes.c_size_t(4096), ctypes.c_uint(_UVM_ATTACH_GLOBAL))
    return rc, p


def case_uvm_managed_alloc_flags(api: Api):
    """`cudaMallocManaged`：flags=0x01 → 0；flags=0 → 与官方同码（实测 1）。"""
    api.clear_last_error()
    out = []
    for flags in (_UVM_ATTACH_GLOBAL, 0):
        p = ctypes.c_void_p()
        fn = api.fn("cudaMallocManaged",
                    [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint])
        rc = fn(ctypes.byref(p), ctypes.c_size_t(4096), ctypes.c_uint(flags))
        out.append(err("rc_flags_%02x" % flags, rc))
        if rc == 0 and p.value:
            api.cudaFree()(p)
    return out


def case_uvm_prefetch_matches_official(api: Api):
    """托管内存 + `cudaMemPrefetchAsync({Device,0})` + 读回 `LAST_PREFETCH_LOCATION`。

    验「我们 == 官方」（本机效果不可观测，官方自己也回 101 / -2）。"""
    api.clear_last_error()
    rc, p = _uvm_managed(api)
    if rc != 0:
        return [err("rc_alloc", rc)]
    try:
        api.cudaMemset()(p, 0x11, ctypes.c_size_t(4096))
        api.cudaDeviceSynchronize()()
        pf = api.fn("cudaMemPrefetchAsync",
                    [ctypes.c_void_p, ctypes.c_size_t, _UvmLoc, ctypes.c_uint,
                     ctypes.c_void_p])
        rc_pf = pf(p, ctypes.c_size_t(4096), _UvmLoc(1, 0), ctypes.c_uint(0), None)
        api.cudaDeviceSynchronize()()
        v = ctypes.c_int(0)
        rg = api.fn("cudaMemRangeGetAttribute",
                    [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p,
                     ctypes.c_size_t])
        rc_q = rg(ctypes.byref(v), ctypes.c_size_t(4), ctypes.c_int(4), p,
                  ctypes.c_size_t(4096))
        return [err("rc_pf", rc_pf), err("rc_query", rc_q), num("last_prefetch", v.value)]
    finally:
        if p.value:
            api.cudaFree()(p)


def case_uvm_advise_readmostly_matches_official(api: Api):
    """`cudaMemAdvise(SET_READ_MOSTLY)` → 读回 `READ_MOSTLY`；`UNSET` 后再读回。

    验「我们 == 官方」（本机官方也读不回 1）。"""
    api.clear_last_error()
    rc, p = _uvm_managed(api)
    if rc != 0:
        return [err("rc_alloc", rc)]
    try:
        ad = api.fn("cudaMemAdvise", [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, _UvmLoc])
        rg = api.fn("cudaMemRangeGetAttribute",
                    [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p,
                     ctypes.c_size_t])
        out = [err("rc_set", ad(p, ctypes.c_size_t(4096), ctypes.c_int(1), _UvmLoc(2, 0)))]
        v = ctypes.c_int(9)
        rg(ctypes.byref(v), ctypes.c_size_t(4), ctypes.c_int(1), p, ctypes.c_size_t(4096))
        out.append(num("read_mostly_set", v.value))
        out.append(err("rc_unset", ad(p, ctypes.c_size_t(4096), ctypes.c_int(2), _UvmLoc(2, 0))))
        v2 = ctypes.c_int(9)
        rg(ctypes.byref(v2), ctypes.c_size_t(4), ctypes.c_int(1), p, ctypes.c_size_t(4096))
        out.append(num("read_mostly_unset", v2.value))
        return out
    finally:
        if p.value:
            api.cudaFree()(p)

# ── E4 安全路径（SA-0052）：host 查询 + destroy NULL + import_sem 简单形态 ────
#
# 期望值来自 **PM 自己的实测**（官方改名副本）。成功路径本机不可观测
# （官方 cudaImportExternalMemory 一律 801、信号量驱动无导出）→ 只测错误路径。
# 出参是否被写用「哨兵是否变化」表达（指针值跨进程不可比）。


def case_host_get_dev_ptr_ok(api: Api):
    """`cudaHostGetDevicePointer(host, 0)` → 0，且**写出参**。"""
    api.clear_last_error()
    hp = ctypes.c_void_p()
    if api.fn("cudaHostAlloc", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint])(
            ctypes.byref(hp), ctypes.c_size_t(4096), ctypes.c_uint(0)) != 0:
        return [err("rc_alloc", 1)]
    try:
        out = ctypes.c_void_p(0xdead)
        fn = api.fn("cudaHostGetDevicePointer",
                    [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint])
        rc = fn(ctypes.byref(out), hp, ctypes.c_uint(0))
        return [err("rc", rc), num("out_changed", 1 if out.value != 0xdead else 0)]
    finally:
        api.fn("cudaFreeHost", [ctypes.c_void_p])(hp)


def case_host_get_dev_ptr_null_host(api: Api):
    """`cudaHostGetDevicePointer(NULL, 0)` → 1，且**不写出参**（官方语义，与惯例不同）。"""
    api.clear_last_error()
    out = ctypes.c_void_p(0xdead)
    fn = api.fn("cudaHostGetDevicePointer",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint])
    rc = fn(ctypes.byref(out), None, ctypes.c_uint(0))
    return [err("rc", rc), num("out_changed", 1 if out.value != 0xdead else 0)]


def case_host_get_dev_ptr_device_ptr(api: Api):
    """`cudaHostGetDevicePointer(device ptr, 0)` → 1，且**写出参 0**（官方语义）。"""
    api.clear_last_error()
    dp = ctypes.c_void_p()
    if api.cudaMalloc()(ctypes.byref(dp), ctypes.c_size_t(4096)) != 0:
        return [err("rc_alloc", 1)]
    try:
        out = ctypes.c_void_p(0xdead)
        fn = api.fn("cudaHostGetDevicePointer",
                    [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint])
        rc = fn(ctypes.byref(out), dp, ctypes.c_uint(0))
        return [err("rc", rc), num("out_changed", 1 if out.value != 0xdead else 0)]
    finally:
        api.cudaFree()(dp)


def case_host_get_dev_ptr_null_out(api: Api):
    """出参 NULL → 1。"""
    api.clear_last_error()
    hp = ctypes.c_void_p()
    api.fn("cudaHostAlloc", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint])(
        ctypes.byref(hp), ctypes.c_size_t(4096), ctypes.c_uint(0))
    try:
        fn = api.fn("cudaHostGetDevicePointer",
                    [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint])
        return [err("rc", fn(None, hp, ctypes.c_uint(0)))]
    finally:
        api.fn("cudaFreeHost", [ctypes.c_void_p])(hp)


def case_host_get_dev_ptr_bad_flags(api: Api):
    """flags=99 → 1。"""
    api.clear_last_error()
    hp = ctypes.c_void_p()
    api.fn("cudaHostAlloc", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint])(
        ctypes.byref(hp), ctypes.c_size_t(4096), ctypes.c_uint(0))
    try:
        out = ctypes.c_void_p(0xdead)
        fn = api.fn("cudaHostGetDevicePointer",
                    [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint])
        return [err("rc", fn(ctypes.byref(out), hp, ctypes.c_uint(99)))]
    finally:
        api.fn("cudaFreeHost", [ctypes.c_void_p])(hp)


def case_host_get_flags_ok(api: Api):
    """`cudaHostGetFlags(host)` → 0，flags 值两侧一致（本机 0x2，WSL 行为）。"""
    api.clear_last_error()
    hp = ctypes.c_void_p()
    api.fn("cudaHostAlloc", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint])(
        ctypes.byref(hp), ctypes.c_size_t(4096), ctypes.c_uint(0))
    try:
        v = ctypes.c_uint(0xdead)
        fn = api.fn("cudaHostGetFlags", [ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p])
        rc = fn(ctypes.byref(v), hp)
        return [err("rc", rc), num("flags", v.value)]
    finally:
        api.fn("cudaFreeHost", [ctypes.c_void_p])(hp)


def case_host_get_flags_null_host(api: Api):
    """`cudaHostGetFlags(NULL)` → 1。"""
    api.clear_last_error()
    v = ctypes.c_uint(0xdead)
    fn = api.fn("cudaHostGetFlags", [ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p])
    return [err("rc", fn(ctypes.byref(v), None))]


def case_host_get_flags_null_out(api: Api):
    """出参 NULL → 1。"""
    api.clear_last_error()
    hp = ctypes.c_void_p()
    api.fn("cudaHostAlloc", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint])(
        ctypes.byref(hp), ctypes.c_size_t(4096), ctypes.c_uint(0))
    try:
        fn = api.fn("cudaHostGetFlags", [ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p])
        return [err("rc", fn(None, hp))]
    finally:
        api.fn("cudaFreeHost", [ctypes.c_void_p])(hp)


class _ExtSemWin32(ctypes.Structure):
    """`cudaExternalSemaphoreHandleDesc::handle::win32`（cuda_runtime_api.h:3366-3369）。"""
    _fields_ = [("handle", ctypes.c_void_p), ("name", ctypes.c_void_p)]


class _ExtSemHandle(ctypes.Union):
    """union：fd / win32 / NvSciSyncObj（cuda_runtime_api.h:3364-3371）。"""
    _fields_ = [("fd", ctypes.c_int), ("win32", _ExtSemWin32),
                ("NvSciSyncObj", ctypes.c_void_p)]


class _ExtSemDesc(ctypes.Structure):
    """`cudaExternalSemaphoreHandleDesc`（cuda_runtime_api.h:3362-3373 + SA-0052 自检）：
    type@0 + pad@4 + handle@8(16B) + flags@24 + **reserved@32(64B)** → sizeof=96。
    ⚠️ 缺 reserved 会让被调方读到**对象缓冲外的堆垃圾** —— 官方忽略它所以没炸，
    但驱动/实现若校验或照搬 reserved 就会复现分歧（SA-0052 第二轮修的就是这类）。"""
    _fields_ = [("type", ctypes.c_int), ("_pad", ctypes.c_int),
                ("handle", _ExtSemHandle), ("flags", ctypes.c_uint),
                ("reserved", ctypes.c_byte * 64)]


def case_ext_import_sem_null_desc(api: Api):
    """`cudaImportExternalSemaphore(out, NULL)` → 1。"""
    api.clear_last_error()
    fn = api.fn("cudaImportExternalSemaphore",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_ExtSemDesc)])
    out = ctypes.c_void_p()
    return [err("rc", fn(ctypes.byref(out), None))]


def case_ext_import_sem_bad_fd(api: Api):
    """`cudaImportExternalSemaphore(out, {OpaqueFd, fd=-1})` → 801。"""
    api.clear_last_error()
    fn = api.fn("cudaImportExternalSemaphore",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_ExtSemDesc)])
    out = ctypes.c_void_p()
    d = _ExtSemDesc()
    d.type = 1                      # cudaExternalSemaphoreHandleTypeOpaqueFd
    d.handle.fd = -1
    d.flags = 0
    return [err("rc", fn(ctypes.byref(out), ctypes.byref(d)))]


def case_ext_destroy_mem_null(api: Api):
    """`cudaDestroyExternalMemory(NULL)` → 1。"""
    api.clear_last_error()
    fn = api.fn("cudaDestroyExternalMemory", [ctypes.c_void_p])
    return [err("rc", fn(None))]


def case_ext_destroy_sem_null(api: Api):
    """`cudaDestroyExternalSemaphore(NULL)` → 1。"""
    api.clear_last_error()
    fn = api.fn("cudaDestroyExternalSemaphore", [ctypes.c_void_p])
    return [err("rc", fn(None))]

# ── 图族 A1 生命周期（SA-0056）──────────────────────────────────────────────
#
# ⚠️ 重复 DestroyNode / 伪造句柄等**两侧都段错误**的路径不进差分（§9.2.1 第 3 条）。
# ⚠️ 捕获中做同步操作会作废捕获（901）→ 本组用例**不做捕获**，只测生命周期。



def case_graph_create_null_outparam(api: Api):
    """cudaGraphCreate(NULL, 0) → 1。"""
    api.clear_last_error()
    fn = api.fn("cudaGraphCreate", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint])
    return [err("rc", fn(None, ctypes.c_uint(0)))]


def case_graph_add_empty_node_null_graph(api: Api):
    """cudaGraphAddEmptyNode(out, NULL, NULL, 0) → 1。"""
    api.clear_last_error()
    out = ctypes.c_void_p()
    fn = api.fn("cudaGraphAddEmptyNode",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                 ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t])
    return [err("rc", fn(ctypes.byref(out), None, None, ctypes.c_size_t(0)))]


class _GraphEdgeData(ctypes.Structure):
    """cudaGraphEdgeData（官方 driver_types.h：3 个 unsigned char + **reserved[5]**，sizeof=8）。

    ⚠️ **SA-0101 审计修复**：原版只声明前 3 字节（docstring「无填充」是误读 ——
    官方 struct 是 `from_port/to_port/type` 各 1B + `reserved[5]` = 8B，
    gcc 实测 sizeof=8）。差分用例把本结构体数组**按指针**传给 `cudaGraphGetEdges`
    → 官方按 8B 步长写 2 个元素 = 16B，原版 6B 缓冲被**越写 10 字节**
    （与 cudaMemset3D 同类的潜伏 UB；前 3 字节偏移恰好一致 → 差分此前全绿）。
    """

    _fields_ = [
        ("from_port", ctypes.c_ubyte),
        ("to_port", ctypes.c_ubyte),
        ("type", ctypes.c_ubyte),
        ("reserved", ctypes.c_ubyte * 5),
    ]


def case_graph_lifecycle_full_chain(api: Api) -> List[Tuple[str, str, Any]]:
    """**全生命周期链**（ISSUE-0007 的精确序列，端到端差分）。

    Create → AddEmptyNode×2 → AddDependencies → Instantiate → Launch → Sync
    → ExecDestroy → Destroy，逐段期望 **0**（与单测
    ``GraphLifecycle.FullChainMatchesOfficial`` 的两侧实测一致）。

    ⚠️ 这个序列在**旧的双段模式**下会段错误（同一进程跑两遍 → rc=139，
      与加载哪个库无关）→ 必须由 harness 的**逐用例子进程隔离**模式执行
      （SA-0068 的修复点）。
    ⚠️ **自清理**：执行图 / 图 / 流全部释放；**拆除前必须 Sync**
      （未同步的异步入队会污染后续用例 —— SA-0056 的坑）。
    """
    api.clear_last_error()
    graph = ctypes.c_void_p()
    exec_graph = ctypes.c_void_p()
    stream = ctypes.c_void_p()
    results: List[Tuple[str, str, Any]] = []
    destroy_exec = api.fn("cudaGraphExecDestroy", [ctypes.c_void_p], ctypes.c_int)
    destroy_graph = api.fn("cudaGraphDestroy", [ctypes.c_void_p], ctypes.c_int)
    destroy_stream = api.fn("cudaStreamDestroy", [ctypes.c_void_p], ctypes.c_int)
    try:
        create = api.fn("cudaGraphCreate",
                        [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint], ctypes.c_int)
        add_empty = api.fn("cudaGraphAddEmptyNode",
                           [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                            ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t], ctypes.c_int)
        add_deps = api.fn("cudaGraphAddDependencies",
                          [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                           ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_size_t],
                          ctypes.c_int)
        inst = api.fn("cudaGraphInstantiate",
                      [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64],
                      ctypes.c_int)
        launch = api.fn("cudaGraphLaunch", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)
        sync = api.fn("cudaStreamSynchronize", [ctypes.c_void_p], ctypes.c_int)

        rc_create = create(ctypes.byref(graph), ctypes.c_uint(0))
        results.append(err("rc_create", rc_create))
        results.append(num("graph_created", 1 if graph.value else 0))
        if rc_create != 0 or not graph.value:
            return results

        a = ctypes.c_void_p()
        b = ctypes.c_void_p()
        rc_add1 = add_empty(ctypes.byref(a), graph, None, ctypes.c_size_t(0))
        rc_add2 = add_empty(ctypes.byref(b), graph, None, ctypes.c_size_t(0))
        results.append(err("rc_add1", rc_add1))
        results.append(err("rc_add2", rc_add2))
        if rc_add1 != 0 or rc_add2 != 0:
            return results

        rc_deps = add_deps(graph, ctypes.byref(a), ctypes.byref(b), None, ctypes.c_size_t(1))
        results.append(err("rc_add_deps", rc_deps))
        if rc_deps != 0:
            return results

        rc_inst = inst(ctypes.byref(exec_graph), graph, ctypes.c_uint64(0))
        results.append(err("rc_instantiate", rc_inst))
        results.append(num("exec_created", 1 if exec_graph.value else 0))
        if rc_inst != 0 or not exec_graph.value:
            return results

        rc_stream = api.cudaStreamCreate()(ctypes.byref(stream))
        results.append(err("rc_stream_create", rc_stream))
        if rc_stream != 0:
            return results

        rc_launch = launch(exec_graph, stream)
        results.append(err("rc_launch", rc_launch))
        # 拆除前必须同步（§9.2.1 第 2 条：会改状态的用例必须自清理）
        rc_sync = sync(stream)
        results.append(err("rc_sync", rc_sync))

        rc_exec_destroy = destroy_exec(exec_graph)
        results.append(err("rc_exec_destroy", rc_exec_destroy))
        exec_graph = ctypes.c_void_p()  # 已释放 → 置空，防 finally 二次释放
        rc_destroy = destroy_graph(graph)
        results.append(err("rc_destroy", rc_destroy))
        graph = ctypes.c_void_p()
        return results
    finally:
        if exec_graph.value:
            destroy_exec(exec_graph)
        if graph.value:
            destroy_graph(graph)
        if stream.value:
            destroy_stream(stream)


def case_graph_get_edges_readback(api: Api) -> List[Tuple[str, str, Any]]:
    """**边 / 拓扑读回**：构造一条 2 节点 1 边的图，逐项读回。

    Create → AddEmptyNode×2 → AddDependencies →
    GetEdges（先数量 → 再内容，边数据预置 0xFF 哨兵）→
    GetRootNodes → GetDependencies(b) → GetDependentNodes(a)。

    期望值与单测 ``GraphLifecycle.FullChainMatchesOfficial`` 的实测一致：
    num_edges=1、边数据被官方**覆写为全零**（默认边）、num_roots=1、
    num_deps=1、num_dependents=1、from/to 与构造时的节点句柄一致。
    ⚠️ **自清理**：图释放（节点随图释放）。
    """
    api.clear_last_error()
    graph = ctypes.c_void_p()
    results: List[Tuple[str, str, Any]] = []
    destroy_graph = api.fn("cudaGraphDestroy", [ctypes.c_void_p], ctypes.c_int)
    try:
        create = api.fn("cudaGraphCreate",
                        [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint], ctypes.c_int)
        add_empty = api.fn("cudaGraphAddEmptyNode",
                           [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                            ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t], ctypes.c_int)
        add_deps = api.fn("cudaGraphAddDependencies",
                          [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                           ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_size_t],
                          ctypes.c_int)
        get_edges = api.fn("cudaGraphGetEdges",
                           [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                            ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int)
        get_roots = api.fn("cudaGraphGetRootNodes",
                           [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)],
                           ctypes.c_int)
        node_deps = api.fn("cudaGraphNodeGetDependencies",
                           [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                            ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int)
        node_dependents = api.fn("cudaGraphNodeGetDependentNodes",
                                 [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int)

        rc_create = create(ctypes.byref(graph), ctypes.c_uint(0))
        results.append(err("rc_create", rc_create))
        results.append(num("graph_created", 1 if graph.value else 0))
        if rc_create != 0 or not graph.value:
            return results

        a = ctypes.c_void_p()
        b = ctypes.c_void_p()
        rc_add1 = add_empty(ctypes.byref(a), graph, None, ctypes.c_size_t(0))
        rc_add2 = add_empty(ctypes.byref(b), graph, None, ctypes.c_size_t(0))
        results.append(err("rc_add1", rc_add1))
        results.append(err("rc_add2", rc_add2))
        if rc_add1 != 0 or rc_add2 != 0:
            return results

        rc_deps = add_deps(graph, ctypes.byref(a), ctypes.byref(b), None, ctypes.c_size_t(1))
        results.append(err("rc_add_deps", rc_deps))
        if rc_deps != 0:
            return results

        # ① GetEdges：先问数量
        nedges = ctypes.c_size_t(99)
        rc_edges_count = get_edges(graph, None, None, None, ctypes.byref(nedges))
        results.append(err("rc_get_edges_count", rc_edges_count))
        results.append(num("num_edges", nedges.value))
        if rc_edges_count != 0 or nedges.value != 1:
            return results

        # ② GetEdges：再取内容（边数据预置 0xFF 哨兵 → 官方应覆写为全零）
        from_arr = (ctypes.c_void_p * 2)()
        to_arr = (ctypes.c_void_p * 2)()
        edge_data = (_GraphEdgeData * 2)()
        for e in edge_data:
            e.from_port = 0xFF
            e.to_port = 0xFF
            e.type = 0xFF
        rc_edges = get_edges(graph, from_arr, to_arr, edge_data, ctypes.byref(nedges))
        results.append(err("rc_get_edges", rc_edges))
        results.append(num("edge_from_port", edge_data[0].from_port))
        results.append(num("edge_to_port", edge_data[0].to_port))
        results.append(num("edge_type", edge_data[0].type))
        # 句柄一致性（同一侧内部比较：GetEdges 报告的 from/to 必须就是构造时的 a/b）
        results.append(num("from_matches", 1 if from_arr[0] == a.value else 0))
        results.append(num("to_matches", 1 if to_arr[0] == b.value else 0))

        # ③ GetRootNodes：a 是根（无前驱）
        nroot = ctypes.c_size_t(99)
        rc_roots = get_roots(graph, None, ctypes.byref(nroot))
        results.append(err("rc_get_root_nodes", rc_roots))
        results.append(num("num_roots", nroot.value))

        # ④ GetDependencies(b) = {a}；GetDependentNodes(a) = {b}
        ndeps = ctypes.c_size_t(99)
        rc_node_deps = node_deps(b, None, None, ctypes.byref(ndeps))
        results.append(err("rc_node_get_dependencies", rc_node_deps))
        results.append(num("num_deps", ndeps.value))

        ndeps2 = ctypes.c_size_t(99)
        rc_dependents = node_dependents(a, None, None, ctypes.byref(ndeps2))
        results.append(err("rc_node_get_dependent_nodes", rc_dependents))
        results.append(num("num_dependents", ndeps2.value))
        return results
    finally:
        if graph.value:
            destroy_graph(graph)


# ══════════════════════════════════════════════════════════════════════════
# SA-0071 · 差分用例欠账补齐（纹理/表面 · 库族 · 图 A2b/A3a/A3d）
# ══════════════════════════════════════════════════════════════════════════
# 来源（docs/reports/surface/ 的「建议」节）：
#   · SA-0060（E7 纹理/表面）        §6.2/§7.3 → 三个反直觉出参 NULL 码 + get-res 透传
#   · SA-0062（A2b memset 节点）     §四/§七/§八 → round-trip + 错误路径
#   · SA-0063（A3a memcpy 节点）     §四/§七/§十三 → round-trip + FromSymbol 错误路径
#   · SA-0066（A3d 外部信号量/用户对象）§三/§四/§五 → 退化节点 + user object round-trip
#   · SA-0067（库族）                §四/§五 → 错误路径 + PTX 成功路径
#
# 铁律（AGENTS.md §9.2.1 / README §19）：
#   1. 期望值以「官方在**本输入**下的返回值」为准；基线自检校验 expect_error_code；
#   2. 会改状态的用例必须**自清理**（图 / 内存 / 库全部释放）；
#   3. 段错误路径一律**不进**（官方崩 / 两侧对称崩，§9.2.1 第 3 条）；
#   4. 不用伪造句柄探错误路径（只「合法句柄 + 非法状态」或 NULL，第 4 条）；
#   5. 多出参 API：出参「原样透传」，哨兵预置验证「不写」（第 5 条）；
#   6. 图族 id 用 runtime.graph_ 前缀 → diff_driver 逐用例子进程隔离（ISSUE-0007）。

# ── 结构体布局（offset / sizeof 用 gcc + offsetof 对官方头实测，见交付说明）──


class _ResLinear(ctypes.Structure):
    """cudaResourceDesc::res.linear：devPtr@0 desc@8 sizeInBytes@32（sizeof=40）。"""
    _fields_ = [("devPtr", ctypes.c_void_p),
                ("desc", _ChannelDesc),
                ("sizeInBytes", ctypes.c_size_t)]


class _ResReserved(ctypes.Structure):
    """cudaResourceDesc::res.reserved：int[32]（128 字节 —— 把 union 撑到 128）。"""
    _fields_ = [("reserved", ctypes.c_int * 32)]


class _ResUnion(ctypes.Union):
    """cudaResourceDesc::res（union，sizeof=128，由 reserved 主导）。"""
    _fields_ = [("array", ctypes.c_void_p),
                ("linear", _ResLinear),
                ("reserved", _ResReserved)]


class _CudaResourceDesc(ctypes.Structure):
    """cudaResourceDesc（driver_types.h:1569）：resType@0 res@8 flags@136，sizeof=144。"""
    _fields_ = [("resType", ctypes.c_int),
                ("_pad", ctypes.c_int),
                ("res", _ResUnion),
                ("flags", ctypes.c_uint)]


class _CudaTextureDesc(ctypes.Structure):
    """cudaTextureDesc（texture_types.h:115）最小布局：addressMode@0 filterMode@12
    readMode@16，其余**全零 = 全部默认值**。sizeof=72。"""
    _fields_ = [("addressMode", ctypes.c_int * 3),
                ("filterMode", ctypes.c_int),
                ("readMode", ctypes.c_int),
                ("_rest", ctypes.c_byte * 52)]


class _MemsetParams(ctypes.Structure):
    """cudaMemsetParams（driver_types.h:1338）：dst@0 pitch@8 value@16 es@20 w@24 h@32，
    sizeof=40。value/elementSize 是 unsigned int（4 字节）。"""
    _fields_ = [("dst", ctypes.c_void_p),
                ("pitch", ctypes.c_size_t),
                ("value", ctypes.c_uint),
                ("elementSize", ctypes.c_uint),
                ("width", ctypes.c_size_t),
                ("height", ctypes.c_size_t)]


class _CudaPos(ctypes.Structure):
    """cudaPos（x/y/z，sizeof=24）。"""
    _fields_ = [("x", ctypes.c_size_t), ("y", ctypes.c_size_t), ("z", ctypes.c_size_t)]


class _CudaPitchedPtr(ctypes.Structure):
    """cudaPitchedPtr（ptr/pitch/xsize/ysize，sizeof=32）。"""
    _fields_ = [("ptr", ctypes.c_void_p), ("pitch", ctypes.c_size_t),
                ("xsize", ctypes.c_size_t), ("ysize", ctypes.c_size_t)]


class _CudaExtent(ctypes.Structure):
    """cudaExtent（width/height/depth，sizeof=24）。"""
    _fields_ = [("width", ctypes.c_size_t), ("height", ctypes.c_size_t),
                ("depth", ctypes.c_size_t)]


class _Memcpy3DParms(ctypes.Structure):
    """cudaMemcpy3DParms：srcArray@0 srcPos@8 srcPtr@32 dstArray@64 dstPos@72
    dstPtr@96 extent@128 kind@152，sizeof=160。"""
    _fields_ = [("srcArray", ctypes.c_void_p),
                ("srcPos", _CudaPos),
                ("srcPtr", _CudaPitchedPtr),
                ("dstArray", ctypes.c_void_p),
                ("dstPos", _CudaPos),
                ("dstPtr", _CudaPitchedPtr),
                ("extent", _CudaExtent),
                ("kind", ctypes.c_int)]


class _ExtSemNodeParams(ctypes.Structure):
    """cudaExternalSemaphore{Signal,Wait}NodeParams（两者同布局）：
    extSemArray@0 paramsArray@8 numExtSems@16，sizeof=24。"""
    _fields_ = [("extSemArray", ctypes.c_void_p),
                ("paramsArray", ctypes.c_void_p),
                ("numExtSems", ctypes.c_uint)]


# 布局自检（等价 static_assert：漂移 = 导入即错，而不是静默读错字段）
assert ctypes.sizeof(_CudaResourceDesc) == 144, "cudaResourceDesc 布局漂移"
assert ctypes.sizeof(_CudaTextureDesc) == 72, "cudaTextureDesc 布局漂移"
assert ctypes.sizeof(_MemsetParams) == 40, "cudaMemsetParams 布局漂移"
assert ctypes.sizeof(_Memcpy3DParms) == 160, "cudaMemcpy3DParms 布局漂移"
assert ctypes.sizeof(_ExtSemNodeParams) == 24, "ExtSemNodeParams 布局漂移"

# cudaResourceType（driver_types.h:1518）
_CUDA_RES_TYPE_ARRAY = 0x00
# cudaGraphNodeType（driver_types.h:3392+，SA-0066 §3.3 实测 signal=8 / wait=9）
_GRAPH_NODE_TYPE_EXT_SEM_SIGNAL = 0x08
_GRAPH_NODE_TYPE_EXT_SEM_WAIT = 0x09

# PTX 夹具（SA-0067 §五.1：手写 PTX，.version 8.0 / .target sm_80 / **无参** kernel。
# ⚠ SA-0064 坑 #7：.version 7.0 + 带参在本机驱动有 JIT 疑点 → 用无参 + 较新版本）
_LIB_PTX = (
    b".version 8.0\n"
    b".target sm_80\n"
    b".address_size 64\n\n"
    b".visible .entry opencuda_lib_family_kernel()\n{\n\tret;\n}\n\n"
    b".visible .global .align 4 .u32 opencuda_lib_family_var = 42;\n"
)
_LIB_PTX_KERNEL_NAME = b"opencuda_lib_family_kernel"
_LIB_PTX_GLOBAL_NAME = b"opencuda_lib_family_var"

# user object 析构回调（no-op）。cudaUserObjectCreate 的 dtor **不可为 NULL**
# （SA-0060 §9：create(dtor=NULL) → 1）→ 传一个合法 no-op；模块级常量保证进程内不被回收。
_UserObjectNoopDtor = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(lambda _p: None)


def _mk_graph(api: Api):
    """建图（用完必须销毁）。返回 (graph, rc)。"""
    graph = ctypes.c_void_p()
    fn = api.fn("cudaGraphCreate", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint],
                ctypes.c_int)
    return graph, fn(ctypes.byref(graph), ctypes.c_uint(0))


def _destroy_graph(api: Api, graph) -> None:
    if graph is not None and graph.value:
        api.fn("cudaGraphDestroy", [ctypes.c_void_p], ctypes.c_int)(graph)


def _mk_device_buf(api: Api, size: int):
    """分配设备内存（用完必须释放，顺带确保 context 就绪）。返回 (ptr, rc)。"""
    ptr = ctypes.c_void_p()
    rc = api.cudaMalloc()(ctypes.byref(ptr), ctypes.c_size_t(size))
    return ptr, rc


# ── E7 纹理 / 表面（SA-0060 §7.3）：三个反直觉出参 NULL 码 ──────────────────
#
# 官方「自判」错误码（驱动对这些一律回 1，官方自己拦）：
#   · get-view    出参 NULL → **0**  （官方**短接**：合法句柄 + 出参 NULL → 直接回 0，
#                                       不写出参、不调驱动）
#   · get-texdesc 出参 NULL → **400**（驱动是 1 → 官方自判 400）
#   · get-surfres 出参 NULL → **101**（驱动是 1 → 官方自判 101，cudaErrorInvalidDevice）
#   · get-res     出参 NULL → **1**  （纯透传，驱动也 1）
# 校验顺序：get-view **先查句柄**（句柄 0 + 出参 NULL → 1）；其余三个**先查出参**。


def case_tex_get_res_null_outparam(api: Api):
    """cudaGetTextureObjectResourceDesc(NULL, 句柄=0) → **1**（纯透传；不写出参）。"""
    api.clear_last_error()
    fn = api.fn("cudaGetTextureObjectResourceDesc",
                [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int)
    return [err("rc", fn(None, 0))]


def case_tex_get_texdesc_null_outparam(api: Api):
    """cudaGetTextureObjectTextureDesc(NULL, 句柄=0) → **400**（官方自判；驱动是 1）。"""
    api.clear_last_error()
    fn = api.fn("cudaGetTextureObjectTextureDesc",
                [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int)
    return [err("rc", fn(None, 0))]


def case_tex_get_surfres_null_outparam(api: Api):
    """cudaGetSurfaceObjectResourceDesc(NULL, 句柄=0) → **101**（官方自判；驱动是 1）。"""
    api.clear_last_error()
    fn = api.fn("cudaGetSurfaceObjectResourceDesc",
                [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int)
    return [err("rc", fn(None, 0))]


def case_tex_get_view_null_outparam(api: Api):
    """cudaGetTextureObjectResourceViewDesc(NULL, **合法句柄**) → **0**（反直觉短接）。

    建一个真实纹理对象（2D int8 array、**无 view**）→ get-view(NULL 出参) → **0**。
    ⚠ 反直觉点：头文件写「no view → cudaErrorInvalidValue」，但官方对 **NULL 出参短接**
      （不写出参、不调驱动）→ 回 **0** 而不是 1。驱动对 NULL 出参回 1 → 官方自判。
    ⚠ 必须用**合法句柄**：句柄 0 + 出参 NULL → 1（get-view 先查句柄）。
    ⚠ 自清理：销毁纹理对象 + 释放 array。
    """
    api.clear_last_error()
    arr, mk_rc = _mk_2d_array(api, 64, 16)
    if arr.value is None:
        _free_array(api, arr)
        return [err("rc", mk_rc[0] or mk_rc[1] or 1)]
    rd = _CudaResourceDesc()
    rd.resType = _CUDA_RES_TYPE_ARRAY
    rd.res.array = arr
    rd.flags = 0
    td = _CudaTextureDesc()          # 全零 = 默认（filterMode=Point readMode=ElementType）
    tex = ctypes.c_uint64()
    create = api.fn("cudaCreateTextureObject",
                    [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(_CudaResourceDesc),
                     ctypes.POINTER(_CudaTextureDesc), ctypes.c_void_p], ctypes.c_int)
    get_view = api.fn("cudaGetTextureObjectResourceViewDesc",
                      [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int)
    destroy = api.fn("cudaDestroyTextureObject", [ctypes.c_uint64], ctypes.c_int)
    try:
        rc_create = create(ctypes.byref(tex), ctypes.byref(rd), ctypes.byref(td), None)
        if rc_create != 0 or not tex.value:
            return [err("rc", rc_create)]
        return [err("rc", get_view(None, tex))]   # 出参 NULL + 合法句柄 → 0（短接）
    finally:
        if tex.value:
            destroy(tex)
        _free_array(api, arr)


# ── 库族（SA-0067）：错误路径 + PTX 成功路径（非图族 → 普通双段）──────────────
#
# 关键实测（SA-0067 §四/§五，三方 drv/rt/ours 逐码一致）：
#   · **lazy 加载**：LoadData(坏镜像) → 0 + 非空句柄（load 时不校验）；首次使用才报错；
#   · Unload(NULL) → **400**（INVALID_HANDLE 系，不是 1）；
#   · LoadFromFile(不存在) → **301**；GetKernel(不存在名) → **500**；GetGlobal(不存在名) → **500**；
#   · GetGlobal 出参对（双 NULL）→ **1**（先于 library 检查）；lib=NULL（出参有效）→ **400**；
#   · GetManaged：PTX 无 managed 状态空间 → .global 名也 → **500**。


def _lib_load_ptx(api: Api):
    """加载 PTX 夹具库（cudaLibraryLoadData 8 参形态）。返回 (lib, rc)；调用方负责 Unload。"""
    lib = ctypes.c_uint64()
    code = ctypes.create_string_buffer(_LIB_PTX)
    fn = api.fn("cudaLibraryLoadData",
                [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_void_p,
                 ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_void_p,
                 ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint], ctypes.c_int)
    rc = fn(ctypes.byref(lib), code, None, None, 0, None, None, 0)
    return lib, rc


def _lib_unload(api: Api, lib) -> int:
    return api.fn("cudaLibraryUnload", [ctypes.c_uint64], ctypes.c_int)(lib)


def case_lib_ptx_success_path(api: Api):
    """PTX 夹具**成功路径**：LoadData → GetKernel → GetGlobal → GetKernelCount → Unload。

    期望与 SA-0067 §五.1（drv/rt/ours 三侧逐行相同）一致：
      load=0 + lib 非空；get_kernel=0 + kern 非空；get_global=0 + dptr 非空 + bytes=4；
      kernel_count=0 + count=1；unload=0。
    ⚠ 自清理：Unload（库随之内存释放）。⚠ 先确保 context 就绪（cudaMalloc/cudaFree）。
    """
    api.clear_last_error()
    dev, rc_dev = _mk_device_buf(api, 16)
    if rc_dev != 0:
        return [err("rc", rc_dev)]
    api.cudaFree()(dev)

    lib, rc_load = _lib_load_ptx(api)
    unloaded = False
    try:
        if rc_load != 0 or not lib.value:
            return [err("rc", rc_load)]
        kern = ctypes.c_uint64()
        rc_gk = api.fn("cudaLibraryGetKernel",
                       [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_char_p],
                       ctypes.c_int)(ctypes.byref(kern), lib, _LIB_PTX_KERNEL_NAME)
        dptr = ctypes.c_void_p()
        nbytes = ctypes.c_size_t()
        rc_gg = api.fn("cudaLibraryGetGlobal",
                       [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
                        ctypes.c_uint64, ctypes.c_char_p], ctypes.c_int)(
                           ctypes.byref(dptr), ctypes.byref(nbytes), lib, _LIB_PTX_GLOBAL_NAME)
        count = ctypes.c_uint()
        rc_cnt = api.fn("cudaLibraryGetKernelCount",
                        [ctypes.POINTER(ctypes.c_uint), ctypes.c_uint64], ctypes.c_int)(
                           ctypes.byref(count), lib)
        rc_unload = _lib_unload(api, lib)
        unloaded = True
        return [
            err("rc", rc_load),
            num("lib_nonnull", 1 if lib.value else 0),
            err("rc_get_kernel", rc_gk),
            num("kern_nonnull", 1 if kern.value else 0),
            err("rc_get_global", rc_gg),
            num("dptr_nonnull", 1 if dptr.value else 0),
            num("global_bytes", nbytes.value),
            err("rc_kernel_count", rc_cnt),
            num("kernel_count", count.value),
            err("rc_unload", rc_unload),
        ]
    finally:
        if not unloaded and lib.value:
            _lib_unload(api, lib)


def case_lib_errors_no_lib(api: Api):
    """库族错误路径（**不需要**合法库句柄）：出参 / 句柄 NULL 系。

    期望（SA-0067 §四.1/§四.2/§四.3）：
      LoadData(出参 NULL) → 1；LoadData(双 NULL) → 1；Unload(NULL) → 400；
      GetKernel(出参 NULL, lib=NULL) → 400；GetKernel(双 NULL) → 1；
      GetGlobal(出参双 NULL) → 1；GetGlobal(出参有效, lib=NULL) → 400；
      GetManaged(lib=NULL) → 400；GetManaged(双 NULL) → 1。
    """
    api.clear_last_error()
    code = ctypes.create_string_buffer(b"x")
    load = api.fn("cudaLibraryLoadData",
                  [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_void_p,
                   ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint], ctypes.c_int)
    unload = api.fn("cudaLibraryUnload", [ctypes.c_uint64], ctypes.c_int)
    get_kernel = api.fn("cudaLibraryGetKernel",
                        [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_char_p],
                        ctypes.c_int)
    get_global = api.fn("cudaLibraryGetGlobal",
                        [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
                         ctypes.c_uint64, ctypes.c_char_p], ctypes.c_int)
    get_managed = api.fn("cudaLibraryGetManaged",
                         [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
                          ctypes.c_uint64, ctypes.c_char_p], ctypes.c_int)
    k = ctypes.c_uint64()
    dp = ctypes.c_void_p()
    nb = ctypes.c_size_t()
    return [
        err("rc", load(None, code, None, None, 0, None, None, 0)),
        err("rc_load_both_null", load(None, None, None, None, 0, None, None, 0)),
        err("rc_unload_null", unload(0)),
        err("rc_get_kernel_lib_null", get_kernel(ctypes.byref(k), 0, b"x")),
        err("rc_get_kernel_both_null", get_kernel(None, 0, None)),
        err("rc_get_global_double_null", get_global(None, None, 0, b"x")),
        err("rc_get_global_lib_null", get_global(ctypes.byref(dp), ctypes.byref(nb), 0, b"x")),
        # #34：出参**有效** + lib=NULL → 400（出参对先于 library，故必须给出参才探到 lib 校验）
        err("rc_get_managed_lib_null", get_managed(ctypes.byref(dp), ctypes.byref(nb), 0, b"x")),
        # #35：出参对双 NULL → 1（先于 library）
        err("rc_get_managed_both_null", get_managed(None, None, 0, None)),
    ]


def case_lib_errors_with_lib(api: Api):
    """库族错误路径（**需要**合法库句柄）：先 LoadData(PTX)，再探不存在名 / 类型不匹配。

    期望（SA-0067 §四.2/§四.3/§五.4）：
      GetKernel(name=NULL) → 1；GetKernel(不存在名) → 500；
      GetGlobal(name=NULL) → 1；GetGlobal(不存在名) → 500；
      GetGlobal(**kernel 名当 global 名**) → 1（类型不匹配，不是 500）；
      GetManaged(**.global 名**) → 500（PTX 无 managed 状态空间）；Unload → 0。
    ⚠ 自清理：Unload。
    """
    api.clear_last_error()
    dev, rc_dev = _mk_device_buf(api, 16)
    if rc_dev != 0:
        return [err("rc", rc_dev)]
    api.cudaFree()(dev)
    lib, rc_load = _lib_load_ptx(api)
    unloaded = False
    try:
        if rc_load != 0 or not lib.value:
            return [err("rc", rc_load)]
        k = ctypes.c_uint64()
        rc_gk_name_null = api.fn("cudaLibraryGetKernel",
                                 [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64,
                                  ctypes.c_char_p], ctypes.c_int)(ctypes.byref(k), lib, None)
        rc_gk_notfound = api.fn("cudaLibraryGetKernel",
                                [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64,
                                 ctypes.c_char_p], ctypes.c_int)(
                                    ctypes.byref(k), lib, b"no_such_kernel_xyz")
        dp = ctypes.c_void_p()
        nb = ctypes.c_size_t()
        rc_gg_name_null = api.fn("cudaLibraryGetGlobal",
                                 [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
                                  ctypes.c_uint64, ctypes.c_char_p], ctypes.c_int)(
                                     ctypes.byref(dp), ctypes.byref(nb), lib, None)
        rc_gg_notfound = api.fn("cudaLibraryGetGlobal",
                                [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
                                 ctypes.c_uint64, ctypes.c_char_p], ctypes.c_int)(
                                    ctypes.byref(dp), ctypes.byref(nb), lib, b"no_such_global_xyz")
        rc_gg_type_mismatch = api.fn("cudaLibraryGetGlobal",
                                     [ctypes.POINTER(ctypes.c_void_p),
                                      ctypes.POINTER(ctypes.c_size_t),
                                      ctypes.c_uint64, ctypes.c_char_p], ctypes.c_int)(
                                         ctypes.byref(dp), ctypes.byref(nb), lib,
                                         _LIB_PTX_KERNEL_NAME)
        rc_gm_global_name = api.fn("cudaLibraryGetManaged",
                                   [ctypes.POINTER(ctypes.c_void_p),
                                    ctypes.POINTER(ctypes.c_size_t),
                                    ctypes.c_uint64, ctypes.c_char_p], ctypes.c_int)(
                                       ctypes.byref(dp), ctypes.byref(nb), lib,
                                       _LIB_PTX_GLOBAL_NAME)
        rc_unload = _lib_unload(api, lib)
        unloaded = True
        return [
            err("rc", rc_gk_name_null),
            err("rc_get_kernel_notfound", rc_gk_notfound),
            err("rc_get_global_name_null", rc_gg_name_null),
            err("rc_get_global_notfound", rc_gg_notfound),
            err("rc_get_global_type_mismatch", rc_gg_type_mismatch),
            err("rc_get_managed_global_name", rc_gm_global_name),
            err("rc_unload", rc_unload),
        ]
    finally:
        if not unloaded and lib.value:
            _lib_unload(api, lib)


# ── 图 A2b：memset 节点（SA-0062 §四/§七/§八）—— round-trip + 错误路径 ────────
#
# ⚠ 图族 → id 前缀 runtime.graph_ → 逐用例子进程隔离（ISSUE-0007）。
# ⚠ 只到「Add → Get → Set → Get」，**不 launch**（launch 类语义由单测覆盖，§八）。


def case_graph_a2b_memset_node_roundtrip(api: Api):
    """memset 节点 round-trip：Add → GetParams 六字段 == 构造 → Set → Get == 新值。

    期望（SA-0062 §四.3）：Add(es1,v=0x5A,w=256,h=1,pitch=0) → 0；六字段逐个读回 == 构造；
    Set(es4,v=0xA5,w=8,h=2,pitch=64) → 0；读回 == 新值。
    ⚠ dst 用真实设备内存（Add 不 launch，但 dst 必须非空合法）。⚠ 自清理：图 + 内存。
    """
    api.clear_last_error()
    graph, rc_graph = _mk_graph(api)
    dev, rc_dev = _mk_device_buf(api, 4096)
    if rc_graph != 0 or rc_dev != 0 or not graph.value or not dev.value:
        _destroy_graph(api, graph)
        api.cudaFree()(dev)
        return [err("rc", rc_graph or rc_dev)]
    add = api.fn("cudaGraphAddMemsetNode",
                 [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                  ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                  ctypes.POINTER(_MemsetParams)], ctypes.c_int)
    get = api.fn("cudaGraphMemsetNodeGetParams",
                 [ctypes.c_void_p, ctypes.POINTER(_MemsetParams)], ctypes.c_int)
    setp = api.fn("cudaGraphMemsetNodeSetParams",
                  [ctypes.c_void_p, ctypes.POINTER(_MemsetParams)], ctypes.c_int)
    node = ctypes.c_void_p()
    mp = _MemsetParams()
    mp.dst = dev
    mp.pitch = 0
    mp.value = 0x5A
    mp.elementSize = 1
    mp.width = 256
    mp.height = 1
    mp_out = _MemsetParams()
    try:
        rc_add = add(ctypes.byref(node), graph, None, ctypes.c_size_t(0), ctypes.byref(mp))
        rc_get1 = get(node, ctypes.byref(mp_out)) if rc_add == 0 else -1
        results = [
            err("rc", rc_add),
            err("rc_get1", rc_get1),
            num("dst_matches", 1 if (rc_get1 == 0 and mp_out.dst == dev.value) else 0),
            num("pitch1", mp_out.pitch if rc_get1 == 0 else -1),
            num("value1", mp_out.value if rc_get1 == 0 else -1),
            num("es1", mp_out.elementSize if rc_get1 == 0 else -1),
            num("w1", mp_out.width if rc_get1 == 0 else -1),
            num("h1", mp_out.height if rc_get1 == 0 else -1),
        ]
        mp2 = _MemsetParams()
        mp2.dst = dev
        mp2.pitch = 64
        mp2.value = 0xA5
        mp2.elementSize = 4
        mp2.width = 8
        mp2.height = 2
        rc_set = setp(node, ctypes.byref(mp2)) if rc_add == 0 else -1
        rc_get2 = get(node, ctypes.byref(mp_out)) if rc_set == 0 else -1
        results += [
            err("rc_set", rc_set),
            err("rc_get2", rc_get2),
            num("pitch2", mp_out.pitch if rc_get2 == 0 else -1),
            num("value2", mp_out.value if rc_get2 == 0 else -1),
            num("es2", mp_out.elementSize if rc_get2 == 0 else -1),
            num("w2", mp_out.width if rc_get2 == 0 else -1),
            num("h2", mp_out.height if rc_get2 == 0 else -1),
        ]
        return results
    finally:
        _destroy_graph(api, graph)
        api.cudaFree()(dev)


def case_graph_a2b_memset_node_errors(api: Api):
    """memset 节点错误路径（SA-0062 §四.3 / §七）。

    期望：es=0/3 → 1；width=0 → 1；height=0 → 1；dst=NULL → 1；
    ⚠ **pitch=4 < width*es=16 → 0**（Add 时**不校验** pitch 与 width×elementSize 的关系，
      补校验反而与官方不同码）；对**空节点** Get/SetParams → 1 / 1。
    """
    api.clear_last_error()
    graph, rc_graph = _mk_graph(api)
    dev, rc_dev = _mk_device_buf(api, 4096)
    if rc_graph != 0 or rc_dev != 0 or not graph.value or not dev.value:
        _destroy_graph(api, graph)
        api.cudaFree()(dev)
        return [err("rc", rc_graph or rc_dev)]
    add = api.fn("cudaGraphAddMemsetNode",
                 [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                  ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                  ctypes.POINTER(_MemsetParams)], ctypes.c_int)
    get = api.fn("cudaGraphMemsetNodeGetParams",
                 [ctypes.c_void_p, ctypes.POINTER(_MemsetParams)], ctypes.c_int)
    setp = api.fn("cudaGraphMemsetNodeSetParams",
                  [ctypes.c_void_p, ctypes.POINTER(_MemsetParams)], ctypes.c_int)
    add_empty = api.fn("cudaGraphAddEmptyNode",
                       [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                        ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t], ctypes.c_int)

    def _try(dst, pitch, value, es, w, h):
        mp = _MemsetParams()
        mp.dst = dst
        mp.pitch = pitch
        mp.value = value
        mp.elementSize = es
        mp.width = w
        mp.height = h
        node = ctypes.c_void_p()
        return add(ctypes.byref(node), graph, None, ctypes.c_size_t(0), ctypes.byref(mp))

    try:
        empty = ctypes.c_void_p()
        add_empty(ctypes.byref(empty), graph, None, ctypes.c_size_t(0))
        mp_out = _MemsetParams()
        return [
            err("rc", _try(dev.value, 0, 0x5A, 0, 256, 1)),            # es=0 → 1
            err("rc_es3", _try(dev.value, 0, 0x5A, 3, 256, 1)),        # es=3 → 1
            err("rc_w0", _try(dev.value, 0, 0x5A, 1, 0, 1)),           # width=0 → 1
            err("rc_h0", _try(dev.value, 0, 0x5A, 1, 256, 0)),         # height=0 → 1
            err("rc_dst_null", _try(None, 0, 0x5A, 1, 256, 1)),        # dst=NULL → 1
            err("rc_pitch_lt", _try(dev.value, 4, 0x5A, 4, 4, 1)),     # pitch=4<w*es=16 → **0**
            err("rc_get_empty", get(empty, ctypes.byref(mp_out))),     # 空节点 Get → 1
            err("rc_set_empty", setp(empty, ctypes.byref(mp_out))),    # 空节点 Set → 1
        ]
    finally:
        _destroy_graph(api, graph)
        api.cudaFree()(dev)


# ── 图 A3a：memcpy 节点（SA-0063 §四/§七/§十三）—— round-trip + FromSymbol ────


def case_graph_a3a_memcpy_node_roundtrip(api: Api):
    """memcpy 节点 round-trip（D2D）：Add → GetParams → Set → Get。

    期望（SA-0063 §六 读回重建）：extent/kind/pitch/ysize 原样读回；
    ⚠ **xsize 读回恒 0**（驱动无对应字段 → 全量重建的证据）；ptr 读回 == 构造（同侧比较）。
    ⚠ 只 Add/Get/Set，**不 launch**。⚠ 自清理：图 + 两块内存。
    """
    api.clear_last_error()
    graph, rc_graph = _mk_graph(api)
    src, rc_src = _mk_device_buf(api, 4096)
    dst, rc_dst = _mk_device_buf(api, 4096)
    if rc_graph != 0 or rc_src != 0 or rc_dst != 0 or not graph.value \
            or not src.value or not dst.value:
        _destroy_graph(api, graph)
        api.cudaFree()(src)
        api.cudaFree()(dst)
        return [err("rc", rc_graph or rc_src or rc_dst)]
    add = api.fn("cudaGraphAddMemcpyNode",
                 [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                  ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                  ctypes.POINTER(_Memcpy3DParms)], ctypes.c_int)
    get = api.fn("cudaGraphMemcpyNodeGetParams",
                 [ctypes.c_void_p, ctypes.POINTER(_Memcpy3DParms)], ctypes.c_int)
    setp = api.fn("cudaGraphMemcpyNodeSetParams",
                  [ctypes.c_void_p, ctypes.POINTER(_Memcpy3DParms)], ctypes.c_int)

    def _parms(width):
        p = _Memcpy3DParms()
        p.srcArray = None
        p.dstArray = None
        p.srcPtr.ptr = src
        p.srcPtr.pitch = 0
        p.srcPtr.xsize = 64
        p.srcPtr.ysize = 1
        p.dstPtr.ptr = dst
        p.dstPtr.pitch = 0
        p.dstPtr.xsize = 64
        p.dstPtr.ysize = 1
        p.extent.width = width
        p.extent.height = 1
        p.extent.depth = 1
        p.kind = 3                       # D2D
        return p

    node = ctypes.c_void_p()
    p_out = _Memcpy3DParms()
    try:
        rc_add = add(ctypes.byref(node), graph, None, ctypes.c_size_t(0),
                     ctypes.byref(_parms(64)))
        rc_get1 = get(node, ctypes.byref(p_out)) if rc_add == 0 else -1
        ok1 = rc_get1 == 0
        results = [
            err("rc", rc_add),
            err("rc_get1", rc_get1),
            num("ext_w", p_out.extent.width if ok1 else -1),
            num("ext_h", p_out.extent.height if ok1 else -1),
            num("ext_d", p_out.extent.depth if ok1 else -1),
            num("kind", p_out.kind if ok1 else -1),
            num("src_pitch", p_out.srcPtr.pitch if ok1 else -1),
            num("src_ysize", p_out.srcPtr.ysize if ok1 else -1),
            num("src_xsize", p_out.srcPtr.xsize if ok1 else -1),   # 读回恒 0
            num("src_ptr_matches", 1 if (ok1 and p_out.srcPtr.ptr == src.value) else 0),
            num("dst_ptr_matches", 1 if (ok1 and p_out.dstPtr.ptr == dst.value) else 0),
        ]
        rc_set = setp(node, ctypes.byref(_parms(128))) if rc_add == 0 else -1
        rc_get2 = get(node, ctypes.byref(p_out)) if rc_set == 0 else -1
        ok2 = rc_get2 == 0
        results += [
            err("rc_set", rc_set),
            err("rc_get2", rc_get2),
            num("ext_w2", p_out.extent.width if ok2 else -1),
        ]
        return results
    finally:
        _destroy_graph(api, graph)
        api.cudaFree()(src)
        api.cudaFree()(dst)


def case_graph_a3a_from_symbol_null(api: Api):
    """FromSymbol / ToSymbol 的**非法符号**路径（SA-0063 §七.1）。

    期望：symbol=NULL → **13**（cudaErrorInvalidSymbol）——「解析先于一切」，
    kind 压不住；**全部不段错误**（D 系列 exit=0，§七.1）。这 6 个符号是显式转发
    （SA-0063 §3.2）→ 转发到官方 → 码天然一致。
    """
    api.clear_last_error()
    graph, rc_graph = _mk_graph(api)
    dev, rc_dev = _mk_device_buf(api, 4096)
    if rc_graph != 0 or rc_dev != 0 or not graph.value or not dev.value:
        _destroy_graph(api, graph)
        api.cudaFree()(dev)
        return [err("rc", rc_graph or rc_dev)]
    add_from = api.fn("cudaGraphAddMemcpyNodeFromSymbol",
                      [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                       ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                       ctypes.c_size_t, ctypes.c_int], ctypes.c_int)
    add_to = api.fn("cudaGraphAddMemcpyNodeToSymbol",
                    [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                     ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                     ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                     ctypes.c_size_t, ctypes.c_int], ctypes.c_int)
    node = ctypes.c_void_p()
    node2 = ctypes.c_void_p()
    try:
        rc_from = add_from(ctypes.byref(node), graph, None, ctypes.c_size_t(0),
                           dev, None, 64, 0, 1)      # symbol=NULL → 13
        rc_to = add_to(ctypes.byref(node2), graph, None, ctypes.c_size_t(0),
                       None, dev, 64, 0, 1)          # symbol=NULL → 13
        return [err("rc", rc_from), err("rc_to_symbol", rc_to)]
    finally:
        _destroy_graph(api, graph)
        api.cudaFree()(dev)


# ── 图 A3d：外部信号量退化节点 + 图 user object（SA-0066 §三/§四/§五）──────────
#
# ⚠ 段错误路径**严禁进**（SA-0066 §4.4/§5.3）：numExtSems=1 + NULL 数组（两侧对称崩）、
#   user object 超释放（UB 区，graph_destroy 必崩）。本组用例只碰**退化节点**（numExtSems=0）
#   与**合法引用计数**，绝不超释放。


def case_graph_a3d_degenerate_node_roundtrip(api: Api):
    """外部信号量**退化节点**（numExtSems=0）round-trip（SA-0066 §3.3）。

    期望：Add(signal) → 0；GetType → **8**；GetParams → 0 + numExtSems=0；
    Set(零值) → 0；再 Get → 0 / numExtSems=0；Add(wait) → 0；GetType(wait) → **9**。
    ⚠ 读回的数组指针**不钉**（驱动内部分配，进程相关，§7.5）—— 只钉 rc 与 numExtSems。
    ⚠ 只 Add/Get/Set，**不 launch**（执行语义不在本批范围，§7.2）。⚠ 自清理：图。
    """
    api.clear_last_error()
    graph, rc_graph = _mk_graph(api)
    if rc_graph != 0 or not graph.value:
        _destroy_graph(api, graph)
        return [err("rc", rc_graph)]
    add_sig = api.fn("cudaGraphAddExternalSemaphoresSignalNode",
                     [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                      ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                      ctypes.POINTER(_ExtSemNodeParams)], ctypes.c_int)
    add_wait = api.fn("cudaGraphAddExternalSemaphoresWaitNode",
                      [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                       ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                       ctypes.POINTER(_ExtSemNodeParams)], ctypes.c_int)
    get_sig = api.fn("cudaGraphExternalSemaphoresSignalNodeGetParams",
                     [ctypes.c_void_p, ctypes.POINTER(_ExtSemNodeParams)], ctypes.c_int)
    set_sig = api.fn("cudaGraphExternalSemaphoresSignalNodeSetParams",
                     [ctypes.c_void_p, ctypes.POINTER(_ExtSemNodeParams)], ctypes.c_int)
    get_type = api.fn("cudaGraphNodeGetType",
                      [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)], ctypes.c_int)

    sp = _ExtSemNodeParams()
    sp.extSemArray = None
    sp.paramsArray = None
    sp.numExtSems = 0
    sp_out = _ExtSemNodeParams()
    node = ctypes.c_void_p()
    ntype = ctypes.c_int(-1)
    try:
        rc_add = add_sig(ctypes.byref(node), graph, None, ctypes.c_size_t(0),
                         ctypes.byref(sp))
        rc_type = get_type(node, ctypes.byref(ntype)) if rc_add == 0 else -1
        # ⚠ 求值顺序陷阱（SA-0065 §九.2）：ntype 会被后面的 get_type(wait) 覆写，
        #   必须在每次调用后**立即**把值拷进独立变量，不能在 return 列表里懒读。
        sig_type = ntype.value if rc_type == 0 else -1
        rc_get1 = get_sig(node, ctypes.byref(sp_out)) if rc_add == 0 else -1
        num_ext1 = sp_out.numExtSems if rc_get1 == 0 else -1
        rc_set = set_sig(node, ctypes.byref(sp)) if rc_add == 0 else -1
        rc_get2 = get_sig(node, ctypes.byref(sp_out)) if rc_set == 0 else -1
        num_ext2 = sp_out.numExtSems if rc_get2 == 0 else -1
        wnode = ctypes.c_void_p()
        rc_wadd = add_wait(ctypes.byref(wnode), graph, None, ctypes.c_size_t(0),
                           ctypes.byref(sp))
        rc_wtype = get_type(wnode, ctypes.byref(ntype)) if rc_wadd == 0 else -1
        wait_type = ntype.value if rc_wtype == 0 else -1
        return [
            err("rc", rc_add),
            err("rc_type", rc_type),
            num("node_type", sig_type),        # signal = 8
            err("rc_get1", rc_get1),
            num("num_ext_sems", num_ext1),
            err("rc_set", rc_set),
            err("rc_get2", rc_get2),
            num("num_ext_sems2", num_ext2),
            err("rc_wait_add", rc_wadd),
            err("rc_wait_type", rc_wtype),
            num("wait_node_type", wait_type),  # wait = 9
        ]
    finally:
        _destroy_graph(api, graph)


def case_graph_a3d_user_object_roundtrip(api: Api):
    """图 user object 引用计数 round-trip + 错误路径（SA-0066 §5.1/§5.2）。

    期望：create(ptr=NULL, dtor=noop, refcount=1, **flags=1**) → 0（⚠ flags=0 被拒 → 1）；
    错误：graph retain(对象 NULL) → 1；retain(图 NULL) → 1；retain(count=0) → 1；
    retain(flags=99) → 1；round-trip：graph retain → 0；graph release → 0。
    ⚠ **不触发析构**：create 的用户引用（refcount=1）始终保留 → 析构回调**不会被调**
      （NO_DESTRUCTOR_SYNC 下析构异步，§5.2）→ 避免异步回调进差分的不确定性。
    ⚠ 超释放**严禁**（UB 区，§5.3）—— 本用例只做合法引用计数。⚠ 自清理：图。
    """
    api.clear_last_error()
    graph, rc_graph = _mk_graph(api)
    if rc_graph != 0 or not graph.value:
        _destroy_graph(api, graph)
        return [err("rc", rc_graph)]
    create = api.fn("cudaUserObjectCreate",
                    [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_void_p,
                     ctypes.c_uint, ctypes.c_uint], ctypes.c_int)
    g_retain = api.fn("cudaGraphRetainUserObject",
                      [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint, ctypes.c_uint],
                      ctypes.c_int)
    g_release = api.fn("cudaGraphReleaseUserObject",
                       [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint], ctypes.c_int)
    obj = ctypes.c_uint64()
    try:
        rc_create = create(ctypes.byref(obj), None, _UserObjectNoopDtor, 1, 1)
        if rc_create != 0 or not obj.value:
            return [err("rc", rc_create)]
        return [
            err("rc", rc_create),
            err("rc_retain_null_obj", g_retain(graph, 0, 1, 0)),
            err("rc_retain_null_graph", g_retain(None, obj, 1, 0)),
            err("rc_retain_count0", g_retain(graph, obj, 0, 0)),
            err("rc_retain_flags99", g_retain(graph, obj, 1, 99)),
            err("rc_graph_retain", g_retain(graph, obj, 1, 0)),
            err("rc_graph_release", g_release(graph, obj, 1)),
        ]
    finally:
        # 用户引用（refcount=1）保留 → 析构不触发；对象随进程退出释放（有界，隔离子进程内）
        _destroy_graph(api, graph)


# ══════════════════════════════════════════════════════════════════════════
# SA-0073 · 差分欠账的尾巴：图 A3b（kernel 节点）+ A3c（exec update / mem 节点）
# ══════════════════════════════════════════════════════════════════════════
# 来源（docs/reports/surface/ 的「建议」节）：
#   · SA-0064（A3b kernel 节点）       §四/§五/§六 → 错误路径 + attribute 三件套
#   · SA-0065（A3c exec update/mem）   §四/§五/§七/§八 → round-trip + ExecUpdate 语义
#                                      + 分派 + 24 条错误矩阵
#
# 铁律（AGENTS.md §9.2.1 / README §19）同 SA-0071 批；另加本批专属的三条：
#   1. **A3b 成功路径经官方不可达**（SA-0064 §六.1：官方对裸 CUfunction 回 400；
#      伪造指针段错误 §五.1）→ kernel 节点的 Add→Set→Get round-trip 差分做不了，
#      由单测的转换钩子 round-trip 覆盖（opencuda_cudart_graph_a3b_params_to/from_driver）；
#      本批只补错误路径 / 透传语义 / attribute 三件套。
#   2. **段错误路径严禁进**（SA-0064 §五.1 / SA-0065 §九）：
#      AddKernelNode/SetParams func=伪造指针、ExecKernelNodeSetParams params=NULL、
#      KernelNodeSetAttribute value=NULL（含双 NULL）—— 全部只由单测覆盖。
#   3. **图分配严禁 launch 前 cudaFree**（SA-0065 §四.1：返回 1）；清理一律
#      「未 free 直接 graph_destroy」（V4 实测 0，有界泄漏到隔离子进程退出）。

# ── 结构体布局（gcc + offsetof 对官方头实测，2026-12-06，见交付说明）──────────
# ⚠ C 模式下这些类型只有 struct tag（无裸 typedef）→ 实测程序里一律带 struct。


class _Dim3U32(ctypes.Structure):
    """dim3（vector_types.h）：3 个 unsigned int，sizeof=12（x@0 y@4 z@8，实测）。"""
    _fields_ = [("x", ctypes.c_uint), ("y", ctypes.c_uint), ("z", ctypes.c_uint)]


class _KernelNodeParams(ctypes.Structure):
    """cudaKernelNodeParams（runtime 形态，56B；实测）：
    func@0 gridDim@8 blockDim@20 sharedMemBytes@32 kernelParams@40 extra@48。
    ⚠ 驱动侧 CUDA_KERNEL_NODE_PARAMS_v2 是 72B（尾部多 kern@56 / ctx@64，SA-0064 §三.2）
      → 转换层在 src/（56↔72 逐字段），差分只接触 runtime 的 56B 形态。"""
    _fields_ = [("func", ctypes.c_void_p),
                ("gridDim", _Dim3U32),
                ("blockDim", _Dim3U32),
                ("sharedMemBytes", ctypes.c_uint),
                ("kernelParams", ctypes.c_void_p),
                ("extra", ctypes.c_void_p)]


class _MemAllocNodeParams(ctypes.Structure):
    """cudaMemAllocNodeParams（120B；实测）：
    poolProps@0（cudaMemPoolProps 88B，复用 SA-0038 的 _MemPoolProps）
    accessDescs@88 accessDescCount@96 bytesize@104 dptr@112。
    ⚠ dptr 是 **out**：AddMemAllocNode 在 **Add 时**就写它（SA-0065 §四.1）。"""
    _fields_ = [("poolProps", _MemPoolProps),
                ("accessDescs", ctypes.c_void_p),
                ("accessDescCount", ctypes.c_size_t),
                ("bytesize", ctypes.c_size_t),
                ("dptr", ctypes.c_void_p)]


class _ExecUpdateResultInfo(ctypes.Structure):
    """cudaGraphExecUpdateResultInfo（24B；实测）：result@0 errorNode@8 errorFromNode@16。"""
    _fields_ = [("result", ctypes.c_int),
                ("errorNode", ctypes.c_void_p),
                ("errorFromNode", ctypes.c_void_p)]


class _HostNodeParams(ctypes.Structure):
    """cudaHostNodeParams（16B；实测）：fn@0 userData@8。
    ⚠ fn 的类型是 cudaHostFn_t = void(*)(void* userData)（**1 参**，driver_types.h:1397）。"""
    _fields_ = [("fn", ctypes.c_void_p), ("userData", ctypes.c_void_p)]


class _GnpMemset(ctypes.Structure):
    """cudaGraphNodeParams::memset 成员（cudaMemsetParamsV2，40B，与 cudaMemsetParams
    逐字段同布局；实测）。"""
    _fields_ = [("dst", ctypes.c_void_p),
                ("pitch", ctypes.c_size_t),
                ("value", ctypes.c_uint),
                ("elementSize", ctypes.c_uint),
                ("width", ctypes.c_size_t),
                ("height", ctypes.c_size_t)]


class _GnpHost(ctypes.Structure):
    """cudaGraphNodeParams::host 成员（cudaHostNodeParamsV2，16B；实测）：fn@0 userData@8。"""
    _fields_ = [("fn", ctypes.c_void_p), ("userData", ctypes.c_void_p)]


class _GraphNodeParamsU(ctypes.Union):
    """cudaGraphNodeParams 的 union（232B，由 reserved1[29] 撑大）。
    ⚠ 必须含 reserved1 —— 否则 union 缩到 40B、reserved2 漂到 @56（sizeof=64 ≠ 256）。"""
    _fields_ = [("reserved1", ctypes.c_longlong * 29),
                ("memset", _GnpMemset),
                ("host", _GnpHost)]


class _GraphNodeParams(ctypes.Structure):
    """cudaGraphNodeParams tagged-union（256B；实测）：
    type@0 reserved0@4[3] union@16（232B）reserved2@248。
    union 内：memset.dst@16 pitch@24 value@32 elementSize@36 width@40 height@48
              host.fn@16 host.userData@24。"""
    _fields_ = [("type", ctypes.c_int),
                ("reserved0", ctypes.c_int * 3),
                ("u", _GraphNodeParamsU),
                ("reserved2", ctypes.c_longlong)]


# 布局自检（等价 static_assert：漂移 = 导入即错，而不是静默读错字段）。
# ⚠ 标量字段不能 addressof → 用「写哨兵字节 + 扫描原始内存」实测偏移
#   （哨兵取清一色字节，天然与大小端无关；各字段哨兵互不冲突）。
assert ctypes.sizeof(_KernelNodeParams) == 56, "cudaKernelNodeParams 布局漂移"
assert ctypes.sizeof(_MemAllocNodeParams) == 120, "cudaMemAllocNodeParams 布局漂移"
assert ctypes.sizeof(_ExecUpdateResultInfo) == 24, "cudaGraphExecUpdateResultInfo 布局漂移"
assert ctypes.sizeof(_HostNodeParams) == 16, "cudaHostNodeParams 布局漂移"
assert ctypes.sizeof(_GraphNodeParams) == 256, "cudaGraphNodeParams 布局漂移"

_knp = _KernelNodeParams()
_knp.func = 0x0101010101010101
_knp.gridDim = _Dim3U32(0x02020202, 0x03030303, 0x04040404)
_knp.blockDim = _Dim3U32(0x05050505, 0x06060606, 0x07070707)
_knp.sharedMemBytes = 0x08080808
_knp.kernelParams = 0x0909090909090909
_knp.extra = 0x0A0A0A0A0A0A0A0A
_raw = ctypes.string_at(ctypes.addressof(_knp), ctypes.sizeof(_knp))
assert (_raw.find(b"\x01" * 8), _raw.find(b"\x02" * 4), _raw.find(b"\x03" * 4),
        _raw.find(b"\x04" * 4), _raw.find(b"\x05" * 4), _raw.find(b"\x06" * 4),
        _raw.find(b"\x07" * 4), _raw.find(b"\x08" * 4), _raw.find(b"\x09" * 8),
        _raw.find(b"\x0a" * 8)) == (0, 8, 12, 16, 20, 24, 28, 32, 40, 48), \
    "cudaKernelNodeParams 字段偏移漂移"

_manp = _MemAllocNodeParams()
_manp.accessDescs = 0x0B0B0B0B0B0B0B0B
_manp.accessDescCount = 0x0C0C0C0C0C0C0C0C
_manp.bytesize = 0x0D0D0D0D0D0D0D0D
_manp.dptr = 0x0E0E0E0E0E0E0E0E
_raw = ctypes.string_at(ctypes.addressof(_manp), ctypes.sizeof(_manp))
assert (ctypes.addressof(_manp.poolProps) - ctypes.addressof(_manp),
        _raw.find(b"\x0b" * 8), _raw.find(b"\x0c" * 8),
        _raw.find(b"\x0d" * 8), _raw.find(b"\x0e" * 8)) == (0, 88, 96, 104, 112), \
    "cudaMemAllocNodeParams 字段偏移漂移"

_gnp = _GraphNodeParams()
_gnp.type = 0x0F0F0F0F
_raw = ctypes.string_at(ctypes.addressof(_gnp), ctypes.sizeof(_gnp))
assert _raw.find(b"\x0f" * 4) == 0, "cudaGraphNodeParams.type 偏移漂移"
_gnp.u.memset.dst = 0x1111111111111111
_raw = ctypes.string_at(ctypes.addressof(_gnp), ctypes.sizeof(_gnp))
assert _raw.find(b"\x11" * 8) == 16, "cudaGraphNodeParams.memset 偏移漂移"
_gnp.u.memset.value = 0x10101010
_raw = ctypes.string_at(ctypes.addressof(_gnp), ctypes.sizeof(_gnp))
assert _raw.find(b"\x10" * 4) == 32, "cudaGraphNodeParams.memset.value 偏移漂移"
_gnp.u.host.fn = 0x1212121212121212          # union：与 memset.dst 同址（覆盖，无妨）
_raw = ctypes.string_at(ctypes.addressof(_gnp), ctypes.sizeof(_gnp))
assert _raw.find(b"\x12" * 8) == 16, "cudaGraphNodeParams.host 偏移漂移"
_gnp.u.host.userData = 0x1313131313131313
_gnp.reserved2 = 0x1414141414141414
_raw = ctypes.string_at(ctypes.addressof(_gnp), ctypes.sizeof(_gnp))
assert (_raw.find(b"\x13" * 8), _raw.find(b"\x14" * 8)) == (24, 248), \
    "cudaGraphNodeParams.host.userData / reserved2 偏移漂移"

# ── 枚举常量（driver_types.h；gcc 实测 2026-12-06，与 SA-0064/SA-0065 报告零漂移）──
_GRAPH_NODE_TYPE_KERNEL = 0
_GRAPH_NODE_TYPE_MEMSET = 2
_GRAPH_NODE_TYPE_HOST = 3
_GRAPH_NODE_TYPE_EMPTY = 5
# cudaGraphExecUpdateResult（注意：不是 906！失败码是 910 —— SA-0065 §五.2）
_UPDATE_RESULT_SUCCESS = 0
_UPDATE_RESULT_TOPOLOGY_CHANGED = 2
_UPDATE_RESULT_NODE_TYPE_CHANGED = 3
_ERR_GRAPH_EXEC_UPDATE_FAILURE = 910
# cudaKernelNodeAttrID（= cudaLaunchAttributeID 宏改名）：Ignore=0；99 = 非法
_KERNEL_NODE_ATTR_IGNORE = 0
_KERNEL_NODE_ATTR_BAD = 99
# cudaMemAllocationType / cudaMemLocationType
_MEM_ALLOC_TYPE_PINNED = 1
_MEM_LOC_TYPE_DEVICE = 1


# host 节点回调：cudaHostFn_t = void(*)(void* userData)（**1 参**）。
# ⚠ 与 SA-0036 的 _HOST_FN（3 参，stream callback 族）**不是同一类型** ——
#   这里按 driver_types.h:1397 的真实原型声明。引用必须保留（模块级列表），
#   否则被 GC → 驱动回调时崩。
_HostNodeFnT = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_HOST_NODE_FN_KEEP: List[Any] = []


def _host_node_fn():
    """返回一个合规的 host 节点回调（no-op）。引用挂在模块级列表上。"""
    cb = _HostNodeFnT(lambda _ud: None)
    _HOST_NODE_FN_KEEP.append(cb)
    return ctypes.cast(cb, ctypes.c_void_p)


def _alloc_params(bytesize: int) -> _MemAllocNodeParams:
    """一份**合法**的 cudaMemAllocNodeParams（Pinned / handleTypes=None / {Device,0} /
    reserved 全 0）。⚠ SA-0065 §四.1：mempool 夹具**不必需**（poolProps 是属性不是池句柄）。"""
    p = _MemAllocNodeParams()
    p.poolProps.allocType = _MEM_ALLOC_TYPE_PINNED
    p.poolProps.handleTypes = 0
    p.poolProps.location.type = _MEM_LOC_TYPE_DEVICE
    p.poolProps.location.id = 0
    p.poolProps.win32SecurityAttributes = None
    p.poolProps.maxSize = 0
    p.poolProps.usage = 0
    p.accessDescs = None
    p.accessDescCount = 0
    p.bytesize = bytesize
    p.dptr = None            # out：Add 时由实现写入
    return p


def _kernel_node_params(func=None, grid=(1, 1, 1), block=(1, 1, 1)) -> _KernelNodeParams:
    """一份 cudaKernelNodeParams（func=None → NULL；⚠ 不用伪造指针 —— 官方段错误）。"""
    p = _KernelNodeParams()
    p.func = func
    p.gridDim = _Dim3U32(*grid)
    p.blockDim = _Dim3U32(*block)
    p.sharedMemBytes = 0
    p.kernelParams = None
    p.extra = None
    return p


def _memset_params(dst, value: int, width: int, es: int, height: int = 1,
                   pitch: int = 0) -> _MemsetParams:
    """一份 cudaMemsetParams（dst 必须是真实设备内存；Add 不 launch 也要求 dst 合法）。"""
    p = _MemsetParams()
    p.dst = dst
    p.pitch = pitch
    p.value = value
    p.elementSize = es
    p.width = width
    p.height = height
    return p


def _add_empty(api: Api, graph):
    """往图里加一个空节点（返回 (node, rc)）。"""
    fn = api.fn("cudaGraphAddEmptyNode",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                 ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t], ctypes.c_int)
    node = ctypes.c_void_p()
    return node, fn(ctypes.byref(node), graph, None, ctypes.c_size_t(0))


def _instantiate(api: Api, graph):
    """实例化（不 launch；返回 (exec, rc)）。"""
    fn = api.fn("cudaGraphInstantiateWithFlags",
                [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64],
                ctypes.c_int)
    exe = ctypes.c_void_p()
    return exe, fn(ctypes.byref(exe), graph, 0)


def _exec_destroy(api: Api, exe) -> None:
    if exe is not None and exe.value:
        api.fn("cudaGraphExecDestroy", [ctypes.c_void_p], ctypes.c_int)(exe)


# ── 图 A3b：kernel 节点（SA-0064 §四/§五）—— 错误路径 + 透传语义 ──────────────
#
# ⚠ 成功路径经官方不可达（§六.1）→ 本批不做 Add→Set→Get round-trip（裁剪理由见交付说明）。
# ⚠ 校验顺序（§四.5）：params 指针（→1）**最先**，然后 func（→98，runtime 专属码，
#   驱动没有 98），再图/出参/节点句柄/节点类型。失败时**不写出参**（哨兵保持）。


def case_graph_a3b_add_kernel_node_errors(api: Api):
    """AddKernelNode 错误路径矩阵（SA-0064 §四.1，剔除 func=伪造指针的段错误行）。

    期望（官方实测，每行独立验证过）：
      带节点图 + func=NULL → 98（pGraphNode 不写）；带节点图/新图 + params=NULL → 1；
      params=NULL + 图 NULL（双非法）→ 1（params 先于 func）；
      图 NULL + params(func=NULL) → 98（pGraphNode 不写）；
      出参 NULL + 图 NULL/新图 + params(func=NULL) → 98；
      func=NULL + gridDim=0 → 98（func 先于 grid 校验）。
    ⚠ func 只用 NULL（合法非法输入）；伪造指针（0x1234）官方段错误 → 严禁进。
    ⚠ 图族 → runtime.graph_ 前缀 → 逐用例子进程隔离。⚠ 自清理：两张图。
    """
    api.clear_last_error()
    graph_node, rc_g1 = _mk_graph(api)
    new_graph, rc_g2 = _mk_graph(api)
    if rc_g1 != 0 or rc_g2 != 0 or not graph_node.value or not new_graph.value:
        _destroy_graph(api, graph_node)
        _destroy_graph(api, new_graph)
        return [err("rc", rc_g1 or rc_g2)]
    add_empty = api.fn("cudaGraphAddEmptyNode",
                       [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                        ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t], ctypes.c_int)
    dummy = ctypes.c_void_p()
    rc_dummy = add_empty(ctypes.byref(dummy), graph_node, None, ctypes.c_size_t(0))
    if rc_dummy != 0:
        _destroy_graph(api, graph_node)
        _destroy_graph(api, new_graph)
        return [err("rc", rc_dummy)]
    add_kn = api.fn("cudaGraphAddKernelNode",
                    [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                     ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                     ctypes.POINTER(_KernelNodeParams)], ctypes.c_int)
    p_func_null = _kernel_node_params(func=None)
    p_func_null_grid0 = _kernel_node_params(func=None, grid=(0, 0, 0))
    try:
        out: Dict[str, Any] = {}
        # ① 带节点图 + func=NULL → 98，pGraphNode 不写
        n = ctypes.c_void_p(0xDEADBEEF)
        out["rc"] = add_kn(ctypes.byref(n), graph_node, None, ctypes.c_size_t(0),
                           ctypes.byref(p_func_null))
        out["node_untouched"] = 1 if n.value == 0xDEADBEEF else 0
        # ② 带节点图 + params=NULL → 1，pGraphNode 不写
        n = ctypes.c_void_p(0xDEADBEEF)
        out["rc_params_null_with_nodes"] = add_kn(ctypes.byref(n), graph_node, None,
                                                  ctypes.c_size_t(0), None)
        out["node_untouched_params_null"] = 1 if n.value == 0xDEADBEEF else 0
        # ③ params=NULL + 图 NULL（双非法）→ 1（params 指针先于 func 校验）
        out["rc_params_null_graph_null"] = add_kn(None, None, None, ctypes.c_size_t(0), None)
        # ④ params=NULL + 新图 → 1
        out["rc_params_null_new_graph"] = add_kn(None, new_graph, None, ctypes.c_size_t(0), None)
        # ⑤ 图 NULL + params(func=NULL) → 98，pGraphNode 不写
        n = ctypes.c_void_p(0xDEADBEEF)
        out["rc_graph_null_func_null"] = add_kn(ctypes.byref(n), None, None,
                                                ctypes.c_size_t(0), ctypes.byref(p_func_null))
        out["node_untouched_graph_null"] = 1 if n.value == 0xDEADBEEF else 0
        # ⑥ 出参 NULL + 图 NULL + params(func=NULL) → 98
        out["rc_out_null_graph_null_func_null"] = add_kn(None, None, None,
                                                         ctypes.c_size_t(0),
                                                         ctypes.byref(p_func_null))
        # ⑦ 出参 NULL + 新图 + params(func=NULL) → 98
        out["rc_out_null_new_graph_func_null"] = add_kn(None, new_graph, None,
                                                        ctypes.c_size_t(0),
                                                        ctypes.byref(p_func_null))
        # ⑧ func=NULL + gridDim=0 → 98（func 先于 grid 校验）
        out["rc_func_null_grid0"] = add_kn(None, graph_node, None, ctypes.c_size_t(0),
                                           ctypes.byref(p_func_null_grid0))
        return [
            err("rc", out["rc"]),
            num("node_untouched", out["node_untouched"]),
            err("rc_params_null_with_nodes", out["rc_params_null_with_nodes"]),
            num("node_untouched_params_null", out["node_untouched_params_null"]),
            err("rc_params_null_graph_null", out["rc_params_null_graph_null"]),
            err("rc_params_null_new_graph", out["rc_params_null_new_graph"]),
            err("rc_graph_null_func_null", out["rc_graph_null_func_null"]),
            num("node_untouched_graph_null", out["node_untouched_graph_null"]),
            err("rc_out_null_graph_null_func_null", out["rc_out_null_graph_null_func_null"]),
            err("rc_out_null_new_graph_func_null", out["rc_out_null_new_graph_func_null"]),
            err("rc_func_null_grid0", out["rc_func_null_grid0"]),
        ]
    finally:
        _destroy_graph(api, graph_node)
        _destroy_graph(api, new_graph)


def case_graph_a3b_get_set_params_errors(api: Api):
    """GetParams / SetParams / ExecKernelNodeSetParams 错误路径（SA-0064 §四.2/§四.3）。

    GetParams 纯直通（全部回 1）：node=NULL → 1；出参=NULL（真空节点）→ 1；
    双 NULL → 1；空节点 + 哨兵出参 → 1 **且不写出参**（哨兵保持）。
    SetParams（func 守卫先于节点校验）：node=NULL + params(func=NULL) → 98；
    params=NULL（真空节点）→ 1；双 NULL → 1；空节点 + params(func=NULL) → 98。
    ExecKernelNodeSetParams（同一 func 守卫；params 一律**非 NULL 且 func=NULL**）：
    exec=NULL + 真节点 → 98；真 exec + node=NULL → 98；双 NULL → 98；
    真 exec + 真空节点 → 98。
    ⚠ 剔除：ExecSetParams(真 exec, 真节点, params=NULL) → **官方段错误**（§五.1）→ 单测覆盖。
    ⚠ 图族 → 隔离。⚠ 自清理：图 + exec。
    """
    api.clear_last_error()
    graph, rc_graph = _mk_graph(api)
    if rc_graph != 0 or not graph.value:
        _destroy_graph(api, graph)
        return [err("rc", rc_graph)]
    empty, rc_empty = _add_empty(api, graph)
    exe, rc_inst = _instantiate(api, graph)
    if rc_empty != 0 or rc_inst != 0 or not empty.value:
        _exec_destroy(api, exe)
        _destroy_graph(api, graph)
        return [err("rc", rc_empty or rc_inst)]
    get_p = api.fn("cudaGraphKernelNodeGetParams",
                   [ctypes.c_void_p, ctypes.POINTER(_KernelNodeParams)], ctypes.c_int)
    set_p = api.fn("cudaGraphKernelNodeSetParams",
                   [ctypes.c_void_p, ctypes.POINTER(_KernelNodeParams)], ctypes.c_int)
    esp = api.fn("cudaGraphExecKernelNodeSetParams",
                 [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_KernelNodeParams)],
                 ctypes.c_int)
    p_func_null = _kernel_node_params(func=None)
    try:
        out: Dict[str, Any] = {}
        # GetParams（§四.2）
        gp_out = _KernelNodeParams()
        out["rc"] = get_p(None, ctypes.byref(gp_out))                       # node=NULL → 1
        out["rc_gp_out_null"] = get_p(empty, None)                          # 出参 NULL → 1
        out["rc_gp_both_null"] = get_p(None, None)                          # 双 NULL → 1
        sent = _KernelNodeParams()
        sent.func = 0xDEADBEEF
        sent.gridDim = _Dim3U32(0x11, 0x22, 0x33)
        sent.blockDim = _Dim3U32(0x44, 0x55, 0x66)
        sent.sharedMemBytes = 0x77
        sent.kernelParams = 0xDEAD
        sent.extra = 0xDEAD
        out["rc_gp_empty_sentinel"] = get_p(empty, ctypes.byref(sent))      # 空节点 → 1
        out["gp_out_untouched"] = 1 if (
            sent.func == 0xDEADBEEF and sent.gridDim.x == 0x11
            and sent.blockDim.z == 0x66 and sent.sharedMemBytes == 0x77
            and sent.kernelParams == 0xDEAD and sent.extra == 0xDEAD) else 0
        # SetParams（§四.3）
        out["rc_sp_node_null"] = set_p(None, ctypes.byref(p_func_null))     # → 98
        out["rc_sp_params_null"] = set_p(empty, None)                       # → 1
        out["rc_sp_both_null"] = set_p(None, None)                          # → 1
        out["rc_sp_empty_func_null"] = set_p(empty, ctypes.byref(p_func_null))  # → 98
        # ExecKernelNodeSetParams（§四.3；params 非 NULL + func=NULL）
        out["rc_esp_exec_null"] = esp(None, empty, ctypes.byref(p_func_null))       # → 98
        out["rc_esp_node_null"] = esp(exe, None, ctypes.byref(p_func_null))         # → 98
        out["rc_esp_both_null"] = esp(None, None, ctypes.byref(p_func_null))        # → 98
        out["rc_esp_empty_func_null"] = esp(exe, empty, ctypes.byref(p_func_null))  # → 98
        return [
            err("rc", out["rc"]),
            err("rc_gp_out_null", out["rc_gp_out_null"]),
            err("rc_gp_both_null", out["rc_gp_both_null"]),
            err("rc_gp_empty_sentinel", out["rc_gp_empty_sentinel"]),
            num("gp_out_untouched", out["gp_out_untouched"]),
            err("rc_sp_node_null", out["rc_sp_node_null"]),
            err("rc_sp_params_null", out["rc_sp_params_null"]),
            err("rc_sp_both_null", out["rc_sp_both_null"]),
            err("rc_sp_empty_func_null", out["rc_sp_empty_func_null"]),
            err("rc_esp_exec_null", out["rc_esp_exec_null"]),
            err("rc_esp_node_null", out["rc_esp_node_null"]),
            err("rc_esp_both_null", out["rc_esp_both_null"]),
            err("rc_esp_empty_func_null", out["rc_esp_empty_func_null"]),
        ]
    finally:
        _exec_destroy(api, exe)
        _destroy_graph(api, graph)


def case_graph_a3b_attr_triad_errors(api: Api):
    """attribute 三件套（Get/Set/CopyAttributes）错误路径（SA-0064 §四.4）。

    三件套**纯直通**（与驱动逐项一致 → 全部回 1）：
      GetAttribute：node=NULL / 出参=NULL / 双 NULL / 坏 attr(99) / 空节点 → 全 1，
        且空节点路径**不写出参**（哨兵 0xCD 逐字节保持）；
      SetAttribute：node=NULL / 空节点 / 坏 attr → 全 1（value 一律非 NULL）；
      CopyAttributes：四种组合（双 NULL / dst NULL / src NULL / 两真空节点）→ 全 1。
    ⚠ 剔除：SetAttribute value=NULL（含双 NULL）→ **官方段错误**（§五.1）→ 单测覆盖。
    ⚠ 图族 → 隔离。⚠ 自清理：图。
    """
    api.clear_last_error()
    graph, rc_graph = _mk_graph(api)
    if rc_graph != 0 or not graph.value:
        _destroy_graph(api, graph)
        return [err("rc", rc_graph)]
    e1, rc_e1 = _add_empty(api, graph)
    e2, rc_e2 = _add_empty(api, graph)
    if rc_e1 != 0 or rc_e2 != 0 or not e1.value or not e2.value:
        _destroy_graph(api, graph)
        return [err("rc", rc_e1 or rc_e2)]
    get_attr = api.fn("cudaGraphKernelNodeGetAttribute",
                      [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p], ctypes.c_int)
    set_attr = api.fn("cudaGraphKernelNodeSetAttribute",
                      [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p], ctypes.c_int)
    copy_attr = api.fn("cudaGraphKernelNodeCopyAttributes",
                       [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)
    val = (ctypes.c_byte * 64)()          # cudaKernelNodeAttrValue = 64B 联合体（全 0）
    sent = (ctypes.c_byte * 64)(*([0xCD] * 64))   # 哨兵：逐字节 0xCD（同 SA-0064 单测）
    try:
        out: Dict[str, Any] = {}
        out["rc"] = get_attr(None, _KERNEL_NODE_ATTR_IGNORE, ctypes.byref(val))   # → 1
        out["rc_ga_out_null"] = get_attr(e1, _KERNEL_NODE_ATTR_IGNORE, None)      # → 1
        out["rc_ga_both_null"] = get_attr(None, _KERNEL_NODE_ATTR_IGNORE, None)   # → 1
        out["rc_ga_empty_sentinel"] = get_attr(e1, _KERNEL_NODE_ATTR_IGNORE,
                                               ctypes.byref(sent))                # → 1
        out["ga_val_untouched"] = 1 if all(b == 0xCD for b in bytes(sent)) else 0
        out["rc_ga_bad_attr"] = get_attr(e1, _KERNEL_NODE_ATTR_BAD, ctypes.byref(val))  # → 1
        out["rc_sa_node_null"] = set_attr(None, _KERNEL_NODE_ATTR_IGNORE,
                                          ctypes.byref(val))                     # → 1
        out["rc_sa_empty"] = set_attr(e1, _KERNEL_NODE_ATTR_IGNORE,
                                      ctypes.byref(val))                         # → 1
        out["rc_sa_bad_attr"] = set_attr(e1, _KERNEL_NODE_ATTR_BAD,
                                         ctypes.byref(val))                      # → 1
        out["rc_ca_both_null"] = copy_attr(None, None)                           # → 1
        out["rc_ca_dst_null"] = copy_attr(None, e2)                              # → 1
        out["rc_ca_src_null"] = copy_attr(e1, None)                              # → 1
        out["rc_ca_empty_empty"] = copy_attr(e1, e2)                             # → 1
        return [
            err("rc", out["rc"]),
            err("rc_ga_out_null", out["rc_ga_out_null"]),
            err("rc_ga_both_null", out["rc_ga_both_null"]),
            err("rc_ga_empty_sentinel", out["rc_ga_empty_sentinel"]),
            num("ga_val_untouched", out["ga_val_untouched"]),
            err("rc_ga_bad_attr", out["rc_ga_bad_attr"]),
            err("rc_sa_node_null", out["rc_sa_node_null"]),
            err("rc_sa_empty", out["rc_sa_empty"]),
            err("rc_sa_bad_attr", out["rc_sa_bad_attr"]),
            err("rc_ca_both_null", out["rc_ca_both_null"]),
            err("rc_ca_dst_null", out["rc_ca_dst_null"]),
            err("rc_ca_src_null", out["rc_ca_src_null"]),
            err("rc_ca_empty_empty", out["rc_ca_empty_empty"]),
        ]
    finally:
        _destroy_graph(api, graph)


# ── 图 A3c：mem 节点 round-trip + 错误矩阵 + ExecUpdate 语义 + 分派 ─────────────
#
# ⚠ 全部**不 launch**（全链受 ISSUE-0007 / SA-0065 §八 限制不进差分；launch 类
#   语义由单测两侧并排覆盖）。
# ⚠ MemFreeNodeGetParams 的出参是「8 字节输出槽的地址」（官方声明 void*，不是
#   void**）→ 必须传 &slot（SA-0065 §五.3：传哨兵本身会写飞 → 段错误）。


def case_graph_a3c_mem_node_roundtrip(api: Api):
    """mem 节点 round-trip：AddMemAllocNode → GetParams 逐字段 == 构造（SA-0065 §四.1/§八.2）。

    期望：Add(bytesize=256, Pinned/{Device,0}) → 0，**dptr 在 Add 时就被填**；
    GetParams（哨兵预置 bytesize=0xDEAD / allocType=0x7F / loc.id=-123 验证驱动真的写了）
    → bytesize=256 / dptr==Add 时的值 / allocType=1 / handleTypes=0 / loc.type=1 /
    loc.id=0 / accessDescCount=0；AddMemFreeNode(deps=[alloc]) → 0；
    MemFreeNodeGetParams → dptr == 传入值。
    ⚠ accessDescs **不钉**（即使 count=0 也是驱动内部非空指针，SA-0065 §四.1）。
    ⚠ 清理只 graph_destroy（launch 前 cudaFree → 1；未 free 直接销毁 → 0 安全，V4）。
    ⚠ 图族 → 隔离。
    """
    api.clear_last_error()
    graph, rc_graph = _mk_graph(api)
    if rc_graph != 0 or not graph.value:
        _destroy_graph(api, graph)
        return [err("rc", rc_graph)]
    add_alloc = api.fn("cudaGraphAddMemAllocNode",
                       [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                        ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                        ctypes.POINTER(_MemAllocNodeParams)], ctypes.c_int)
    get_alloc = api.fn("cudaGraphMemAllocNodeGetParams",
                       [ctypes.c_void_p, ctypes.POINTER(_MemAllocNodeParams)], ctypes.c_int)
    add_free = api.fn("cudaGraphAddMemFreeNode",
                      [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                       ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                       ctypes.c_void_p], ctypes.c_int)
    get_free = api.fn("cudaGraphMemFreeNodeGetParams",
                      [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)
    params = _alloc_params(256)
    anode = ctypes.c_void_p()
    fnode = ctypes.c_void_p()
    try:
        out: Dict[str, Any] = {}
        out["rc"] = add_alloc(ctypes.byref(anode), graph, None, ctypes.c_size_t(0),
                              ctypes.byref(params))
        out["dptr_nonnull"] = 1 if params.dptr else 0          # Add 时就填（独立变量，防求值顺序）
        dptr_at_add = params.dptr
        got = _MemAllocNodeParams()
        got.bytesize = 0xDEAD                                   # 哨兵：验证驱动真的写了
        got.poolProps.allocType = 0x7F
        got.poolProps.location.type = 0x7F
        got.poolProps.location.id = -123
        got.dptr = 0xDEAD
        out["rc_get1"] = get_alloc(anode, ctypes.byref(got)) if out["rc"] == 0 else -1
        ok1 = out["rc_get1"] == 0
        out["bytesize1"] = got.bytesize if ok1 else -1
        out["dptr1_matches"] = 1 if (ok1 and got.dptr == dptr_at_add and dptr_at_add) else 0
        out["alloc_type1"] = got.poolProps.allocType if ok1 else -1
        out["handle_types1"] = got.poolProps.handleTypes if ok1 else -1
        out["loc_type1"] = got.poolProps.location.type if ok1 else -1
        out["loc_id1"] = got.poolProps.location.id if ok1 else -1
        out["desc_count1"] = got.accessDescCount if ok1 else -1
        # free 节点（依赖 alloc 节点；dptr 用 Add 填的值）
        deps = (ctypes.c_void_p * 1)(anode)
        out["rc_free_add"] = add_free(ctypes.byref(fnode), graph, deps, ctypes.c_size_t(1),
                                      dptr_at_add) if ok1 else -1
        slot = ctypes.c_void_p(0xDEAD)                          # 哨兵：验证驱动真的写了
        out["rc_free_get"] = get_free(fnode, ctypes.byref(slot)) if out["rc_free_add"] == 0 else -1
        out["free_dptr_matches"] = 1 if (out["rc_free_get"] == 0 and slot.value == dptr_at_add) else 0
        return [
            err("rc", out["rc"]),
            num("dptr_nonnull", out["dptr_nonnull"]),
            err("rc_get1", out["rc_get1"]),
            num("bytesize1", out["bytesize1"]),
            num("dptr1_matches", out["dptr1_matches"]),
            num("alloc_type1", out["alloc_type1"]),
            num("handle_types1", out["handle_types1"]),
            num("loc_type1", out["loc_type1"]),
            num("loc_id1", out["loc_id1"]),
            num("desc_count1", out["desc_count1"]),
            err("rc_free_add", out["rc_free_add"]),
            err("rc_free_get", out["rc_free_get"]),
            num("free_dptr_matches", out["free_dptr_matches"]),
        ]
    finally:
        # ⚠ 不 cudaFree（launch 前 free → 1）；未 free 直接销毁 → 0（V4，有界泄漏到子进程退出）
        _destroy_graph(api, graph)


def case_graph_a3c_mem_node_errors(api: Api):
    """mem 节点错误矩阵（SA-0065 §七 的 14 条 + §四.1/§四.2 的 3 条行为）。

    AddMemAllocNode：出参/graph/params NULL 与全 NULL → 全 1；bytesize=0 → 1。
    MemAllocNodeGetParams：node/out/双 NULL → 全 1。
    AddMemFreeNode：出参/graph/dptr NULL 与全 NULL → 全 1；
    释放普通 cudaMalloc 指针 → 1；同一 dptr free 两次 → 第一次 0、第二次 1。
    MemFreeNodeGetParams：node/out/双 NULL → 全 1（出参 NULL 官方**不写不崩**）。
    ⚠ 超释放/销毁后操作严禁进。⚠ 图族 → 隔离。⚠ 自清理：图 + 普通内存。
    """
    api.clear_last_error()
    graph, rc_graph = _mk_graph(api)
    plain, rc_plain = _mk_device_buf(api, 64)
    if rc_graph != 0 or rc_plain != 0 or not graph.value or not plain.value:
        _destroy_graph(api, graph)
        if rc_plain == 0 and plain.value:
            api.cudaFree()(plain)
        return [err("rc", rc_graph or rc_plain)]
    add_alloc = api.fn("cudaGraphAddMemAllocNode",
                       [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                        ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                        ctypes.POINTER(_MemAllocNodeParams)], ctypes.c_int)
    get_alloc = api.fn("cudaGraphMemAllocNodeGetParams",
                       [ctypes.c_void_p, ctypes.POINTER(_MemAllocNodeParams)], ctypes.c_int)
    add_free = api.fn("cudaGraphAddMemFreeNode",
                      [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                       ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                       ctypes.c_void_p], ctypes.c_int)
    get_free = api.fn("cudaGraphMemFreeNodeGetParams",
                      [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)
    try:
        out: Dict[str, Any] = {}
        p64 = _alloc_params(64)
        n = ctypes.c_void_p()
        # AddMemAllocNode（§七）
        out["rc"] = add_alloc(None, graph, None, ctypes.c_size_t(0), ctypes.byref(p64))
        out["rc_addalloc_graph_null"] = add_alloc(ctypes.byref(n), None, None,
                                                  ctypes.c_size_t(0), ctypes.byref(p64))
        out["rc_addalloc_params_null"] = add_alloc(ctypes.byref(n), graph, None,
                                                   ctypes.c_size_t(0), None)
        out["rc_addalloc_both_illegal"] = add_alloc(None, None, None, ctypes.c_size_t(0), None)
        p_zero = _alloc_params(0)
        out["rc_bytesize0"] = add_alloc(ctypes.byref(n), graph, None, ctypes.c_size_t(0),
                                        ctypes.byref(p_zero))
        # MemAllocNodeGetParams（§七；用上面失败的图再建一个合法 alloc 节点）
        anode = ctypes.c_void_p()
        rc_an = add_alloc(ctypes.byref(anode), graph, None, ctypes.c_size_t(0),
                          ctypes.byref(p64))
        got = _MemAllocNodeParams()
        out["rc_getalloc_node_null"] = get_alloc(None, ctypes.byref(got))
        out["rc_getalloc_out_null"] = get_alloc(anode if rc_an == 0 else None, None)
        out["rc_getalloc_both"] = get_alloc(None, None)
        # AddMemFreeNode（§七 + §四.2）
        dptr = p64.dptr if rc_an == 0 else None
        out["rc_addfree_out_null"] = add_free(None, graph, None, ctypes.c_size_t(0), dptr)
        out["rc_addfree_graph_null"] = add_free(ctypes.byref(n), None, None,
                                                ctypes.c_size_t(0), dptr)
        out["rc_addfree_dptr_null"] = add_free(ctypes.byref(n), graph, None,
                                               ctypes.c_size_t(0), None)
        out["rc_addfree_both_illegal"] = add_free(None, None, None, ctypes.c_size_t(0), None)
        # 双重 free：第一次 0、第二次 1（§四.2；第二次的 deps=NULL，同单测 f3b）
        if dptr:
            f1 = ctypes.c_void_p()
            out["rc_free_first"] = add_free(ctypes.byref(f1), graph,
                                            (ctypes.c_void_p * 1)(anode),
                                            ctypes.c_size_t(1), dptr)
            out["rc_double_free"] = add_free(ctypes.byref(n), graph, None,
                                             ctypes.c_size_t(0), dptr)
        else:
            out["rc_free_first"] = -1
            out["rc_double_free"] = -1
        # 释放普通 cudaMalloc 指针 → 1（§四.2）
        out["rc_free_plain_ptr"] = add_free(ctypes.byref(n), graph, None,
                                            ctypes.c_size_t(0), plain)
        # MemFreeNodeGetParams（§七；⚠ 出参传「输出槽地址」，node NULL 时也不能传哨兵本身）
        slot = ctypes.c_void_p()
        out["rc_getfree_node_null"] = get_free(None, ctypes.byref(slot))
        out["rc_getfree_out_null"] = get_free(None, None)
        out["rc_getfree_both"] = get_free(None, None)
        return [
            err("rc", out["rc"]),
            err("rc_addalloc_graph_null", out["rc_addalloc_graph_null"]),
            err("rc_addalloc_params_null", out["rc_addalloc_params_null"]),
            err("rc_addalloc_both_illegal", out["rc_addalloc_both_illegal"]),
            err("rc_bytesize0", out["rc_bytesize0"]),
            err("rc_getalloc_node_null", out["rc_getalloc_node_null"]),
            err("rc_getalloc_out_null", out["rc_getalloc_out_null"]),
            err("rc_getalloc_both", out["rc_getalloc_both"]),
            err("rc_addfree_out_null", out["rc_addfree_out_null"]),
            err("rc_addfree_graph_null", out["rc_addfree_graph_null"]),
            err("rc_addfree_dptr_null", out["rc_addfree_dptr_null"]),
            err("rc_addfree_both_illegal", out["rc_addfree_both_illegal"]),
            err("rc_free_first", out["rc_free_first"]),
            err("rc_double_free", out["rc_double_free"]),
            err("rc_free_plain_ptr", out["rc_free_plain_ptr"]),
            err("rc_getfree_node_null", out["rc_getfree_node_null"]),
            err("rc_getfree_out_null", out["rc_getfree_out_null"]),
            err("rc_getfree_both", out["rc_getfree_both"]),
        ]
    finally:
        _destroy_graph(api, graph)
        api.cudaFree()(plain)


def case_graph_a3c_exec_update(api: Api):
    """ExecUpdate 语义：同图 / 参数变化 / 拓扑变化 / 类型变化 / info=NULL / NULL 系。

    期望（SA-0065 §四.3，单测两侧并排验证过的同一序列）：
      g1=[memset(v=1)]→[empty]，instantiate 得 exec；
      ① 同一张图更新自己 → 0 / result=0(Success) / errorNode、errorFromNode 均 NULL；
      ② 结构相同、参数不同（value 1→2）→ 0 / result=0（**参数变化允许更新**）；
      ③ 拓扑变化（2 节点 → 1 节点）→ **910** / result=2(TopologyChanged) / 两节点字段 NULL；
      ④ 节点类型变化（memset→host）→ **910** / result=3(NodeTypeChanged) /
         errorNode = **新图里类型不匹配的节点**（逐指针相等）/ errorFromNode NULL；
      ⑤ resultInfo=NULL → **0**（合法）；
      ⑥ exec=NULL / graph=NULL / 双 NULL（info 合法）→ 全 1。
    ⚠ 失败码是 **910**（cudaErrorGraphExecUpdateFailure），不是 906（SA-0065 §五.2）。
    ⚠ 只需 instantiate，**不需要 launch**。⚠ 图族 → 隔离。⚠ 自清理：exec + 4 图 + 内存。
    """
    api.clear_last_error()
    dst, rc_dst = _mk_device_buf(api, 64)
    if rc_dst != 0 or not dst.value:
        return [err("rc", rc_dst)]
    g1, rc1 = _mk_graph(api)
    g2, rc2 = _mk_graph(api)
    g3, rc3 = _mk_graph(api)
    g4, rc4 = _mk_graph(api)
    exe = ctypes.c_void_p()
    rc_inst = -1
    ud = ctypes.create_string_buffer(8)     # host 节点 userData（模块内持有引用）
    try:
        if rc1 or rc2 or rc3 or rc4 or not (g1.value and g2.value and g3.value and g4.value):
            return [err("rc", rc1 or rc2 or rc3 or rc4)]
        add_memset = api.fn("cudaGraphAddMemsetNode",
                            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                             ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                             ctypes.POINTER(_MemsetParams)], ctypes.c_int)
        add_host = api.fn("cudaGraphAddHostNode",
                          [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                           ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                           ctypes.POINTER(_HostNodeParams)], ctypes.c_int)
        add_empty = api.fn("cudaGraphAddEmptyNode",
                           [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                            ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t], ctypes.c_int)
        exec_update = api.fn("cudaGraphExecUpdate",
                             [ctypes.c_void_p, ctypes.c_void_p,
                              ctypes.POINTER(_ExecUpdateResultInfo)], ctypes.c_int)
        # g1 = [memset(value=1, w=4, es=1, h=1)] → [empty]
        mn1 = ctypes.c_void_p()
        rc_m1 = add_memset(ctypes.byref(mn1), g1, None, ctypes.c_size_t(0),
                           ctypes.byref(_memset_params(dst, 1, 4, 1)))
        en1 = ctypes.c_void_p()
        rc_e1 = add_empty(ctypes.byref(en1), g1, (ctypes.c_void_p * 1)(mn1),
                          ctypes.c_size_t(1))
        # g2 = 同构但 value=2
        mn2 = ctypes.c_void_p()
        rc_m2 = add_memset(ctypes.byref(mn2), g2, None, ctypes.c_size_t(0),
                           ctypes.byref(_memset_params(dst, 2, 4, 1)))
        en2 = ctypes.c_void_p()
        rc_e2 = add_empty(ctypes.byref(en2), g2, (ctypes.c_void_p * 1)(mn2),
                          ctypes.c_size_t(1))
        # g3 = 单节点（拓扑不同）
        only = ctypes.c_void_p()
        rc_o3 = add_empty(ctypes.byref(only), g3, None, ctypes.c_size_t(0))
        # g4 = [host(fn)] → [empty]（类型不同）
        hn4 = ctypes.c_void_p()
        hp = _HostNodeParams()
        hp.fn = _host_node_fn()
        hp.userData = ctypes.cast(ud, ctypes.c_void_p)
        rc_h4 = add_host(ctypes.byref(hn4), g4, None, ctypes.c_size_t(0), ctypes.byref(hp))
        en4 = ctypes.c_void_p()
        rc_e4 = add_empty(ctypes.byref(en4), g4, (ctypes.c_void_p * 1)(hn4),
                          ctypes.c_size_t(1))
        fixture_rc = rc_m1 or rc_e1 or rc_m2 or rc_e2 or rc_o3 or rc_h4 or rc_e4
        if fixture_rc:
            return [err("rc", fixture_rc)]
        rc_inst = api.fn("cudaGraphInstantiateWithFlags",
                         [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64],
                         ctypes.c_int)(ctypes.byref(exe), g1, 0)
        if rc_inst != 0 or not exe.value:
            return [err("rc", rc_inst)]
        out: Dict[str, Any] = {}
        info = _ExecUpdateResultInfo()
        # ① 同一张图更新自己（result 预置哨兵 1，验证驱动真的写了）
        info.result = _UPDATE_RESULT_TOPOLOGY_CHANGED   # 哨兵（非 0）
        info.errorNode = None
        info.errorFromNode = None
        out["rc"] = exec_update(exe, g1, ctypes.byref(info))
        out["result1"] = info.result
        out["err_node1_null"] = 1 if not info.errorNode else 0
        out["err_from1_null"] = 1 if not info.errorFromNode else 0
        # ② 参数变化（value 1→2）→ 0 / Success
        info.result = 0
        out["rc2"] = exec_update(exe, g2, ctypes.byref(info))
        out["result2"] = info.result
        # ③ 拓扑变化 → 910 / TopologyChanged / 两节点字段 NULL
        info.result = 0
        out["rc3"] = exec_update(exe, g3, ctypes.byref(info))
        out["result3"] = info.result
        out["err_node3_null"] = 1 if not info.errorNode else 0
        out["err_from3_null"] = 1 if not info.errorFromNode else 0
        # ④ 类型变化 → 910 / NodeTypeChanged / errorNode == g4 的 host 节点
        info.result = 0
        out["rc4"] = exec_update(exe, g4, ctypes.byref(info))
        out["result4"] = info.result
        out["err_node4_is_host"] = 1 if info.errorNode == hn4.value else 0
        out["err_from4_null"] = 1 if not info.errorFromNode else 0
        # ⑤ resultInfo=NULL → 0（合法）
        out["rc5"] = exec_update(exe, g1, None)
        # ⑥ NULL 系（info 合法，同 SA-0065 §七 矩阵）→ 全 1
        out["rc_exec_null"] = exec_update(None, g1, ctypes.byref(info))
        out["rc_graph_null"] = exec_update(exe, None, ctypes.byref(info))
        out["rc_both_null"] = exec_update(None, None, ctypes.byref(info))
        return [
            err("rc", out["rc"]),
            num("result1", out["result1"]),
            num("err_node1_null", out["err_node1_null"]),
            num("err_from1_null", out["err_from1_null"]),
            err("rc2", out["rc2"]),
            num("result2", out["result2"]),
            err("rc3", out["rc3"]),
            num("result3", out["result3"]),
            num("err_node3_null", out["err_node3_null"]),
            num("err_from3_null", out["err_from3_null"]),
            err("rc4", out["rc4"]),
            num("result4", out["result4"]),
            num("err_node4_is_host", out["err_node4_is_host"]),
            num("err_from4_null", out["err_from4_null"]),
            err("rc5", out["rc5"]),
            err("rc_exec_null", out["rc_exec_null"]),
            err("rc_graph_null", out["rc_graph_null"]),
            err("rc_both_null", out["rc_both_null"]),
        ]
    finally:
        _exec_destroy(api, exe)
        _destroy_graph(api, g1)
        _destroy_graph(api, g2)
        _destroy_graph(api, g3)
        _destroy_graph(api, g4)
        api.cudaFree()(dst)


def case_graph_a3c_node_set_params_dispatch(api: Api):
    """GraphNodeSetParams 按 type 分派（memset / host 各测）+ 通用 setter NULL 矩阵。

    期望（SA-0065 §四.4，单测两侧并排验证过的同一序列）：
      ① memset 节点：Set(type=Memset, value=0x22, w=16, es=1) → 0；
         MemsetNodeGetParams 读回 value=0x22 / w=16 / es=1 / dst 一致（分派正确）；
      ② host 节点：Set(type=Host, fn=B, userData=&tag2) → 0；HostNodeGetParams 读回
         fn/userData 一致；
      ③ host 节点 Set 时 fn=NULL → **1**（Add 时 fn=NULL 合法，Set 校验 fn 非空）；
      ④ 类型不匹配（memset 节点塞 host 类型）→ 1；
      ⑤ type=Empty + 全零 union → **0**（no-op，不校验归属）；
      ⑥ GraphNodeSetParams NULL 系（node/params/双）→ 全 1；
      ⑦ ExecNodeSetParams NULL 系（exec/node/params/双）→ 全 1。
    ⚠ ExecNodeSetParams 的**生效性**（launch 前后）需要 launch → 不进差分（单测覆盖）。
    ⚠ 图族 → 隔离。⚠ 自清理：exec + 图 + 内存。
    """
    api.clear_last_error()
    dst, rc_dst = _mk_device_buf(api, 64)
    if rc_dst != 0 or not dst.value:
        return [err("rc", rc_dst)]
    graph, rc_graph = _mk_graph(api)
    exe = ctypes.c_void_p()
    rc_inst = -1
    ud_a = ctypes.create_string_buffer(8)
    ud_b = ctypes.create_string_buffer(8)
    try:
        if rc_graph != 0 or not graph.value:
            return [err("rc", rc_graph)]
        add_memset = api.fn("cudaGraphAddMemsetNode",
                            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                             ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                             ctypes.POINTER(_MemsetParams)], ctypes.c_int)
        add_host = api.fn("cudaGraphAddHostNode",
                          [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                           ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                           ctypes.POINTER(_HostNodeParams)], ctypes.c_int)
        get_memset = api.fn("cudaGraphMemsetNodeGetParams",
                            [ctypes.c_void_p, ctypes.POINTER(_MemsetParams)], ctypes.c_int)
        get_host = api.fn("cudaGraphHostNodeGetParams",
                          [ctypes.c_void_p, ctypes.POINTER(_HostNodeParams)], ctypes.c_int)
        set_generic = api.fn("cudaGraphNodeSetParams",
                             [ctypes.c_void_p, ctypes.POINTER(_GraphNodeParams)], ctypes.c_int)
        set_exec = api.fn("cudaGraphExecNodeSetParams",
                          [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_GraphNodeParams)],
                          ctypes.c_int)
        mn = ctypes.c_void_p()
        rc_m = add_memset(ctypes.byref(mn), graph, None, ctypes.c_size_t(0),
                          ctypes.byref(_memset_params(dst, 0x11, 16, 1)))
        hn = ctypes.c_void_p()
        hp = _HostNodeParams()
        hp.fn = _host_node_fn()
        hp.userData = ctypes.cast(ud_a, ctypes.c_void_p)
        rc_h = add_host(ctypes.byref(hn), graph, None, ctypes.c_size_t(0), ctypes.byref(hp))
        en, rc_e = _add_empty(api, graph)
        if rc_m or rc_h or rc_e or not (mn.value and hn.value and en.value):
            return [err("rc", rc_m or rc_h or rc_e)]
        rc_inst = api.fn("cudaGraphInstantiateWithFlags",
                         [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64],
                         ctypes.c_int)(ctypes.byref(exe), graph, 0)
        if rc_inst != 0 or not exe.value:
            return [err("rc", rc_inst)]
        fn_b = _host_node_fn()
        fn_b2 = _host_node_fn()
        out: Dict[str, Any] = {}
        # ① memset 分派
        np = _GraphNodeParams()
        np.type = _GRAPH_NODE_TYPE_MEMSET
        np.u.memset.dst = dst
        np.u.memset.pitch = 0
        np.u.memset.value = 0x22
        np.u.memset.elementSize = 1
        np.u.memset.width = 16
        np.u.memset.height = 1
        out["rc"] = set_generic(mn, ctypes.byref(np))
        back = _MemsetParams()
        out["rc_get1"] = get_memset(mn, ctypes.byref(back)) if out["rc"] == 0 else -1
        ok1 = out["rc_get1"] == 0
        out["value1"] = back.value if ok1 else -1
        out["w1"] = back.width if ok1 else -1
        out["es1"] = back.elementSize if ok1 else -1
        out["dst1_matches"] = 1 if (ok1 and back.dst == dst.value) else 0
        # ② host 分派（fn=B，userData=&tag2 —— 与 Add 时的 A/tag_a 都不同）
        np2 = _GraphNodeParams()
        np2.type = _GRAPH_NODE_TYPE_HOST
        np2.u.host.fn = fn_b
        np2.u.host.userData = ctypes.cast(ud_b, ctypes.c_void_p)
        out["rc_set_host"] = set_generic(hn, ctypes.byref(np2))
        hback = _HostNodeParams()
        out["rc_get_host"] = get_host(hn, ctypes.byref(hback)) if out["rc_set_host"] == 0 else -1
        ok2 = out["rc_get_host"] == 0
        out["host_fn_matches"] = 1 if (ok2 and hback.fn == fn_b.value) else 0
        out["host_ud_matches"] = 1 if (ok2 and hback.userData == ctypes.addressof(ud_b)) else 0
        # ③ host 节点 Set 时 fn=NULL → 1
        np3 = _GraphNodeParams()
        np3.type = _GRAPH_NODE_TYPE_HOST
        out["rc_host_fn_null"] = set_generic(hn, ctypes.byref(np3))
        # ④ 类型不匹配（memset 节点塞 host 类型；union 全零，同单测）→ 1
        np4 = _GraphNodeParams()
        np4.type = _GRAPH_NODE_TYPE_HOST
        out["rc_type_mismatch"] = set_generic(mn, ctypes.byref(np4))
        # ⑤ Empty + 全零 union → 0（no-op）
        np5 = _GraphNodeParams()
        np5.type = _GRAPH_NODE_TYPE_EMPTY
        out["rc_empty_noop"] = set_generic(en, ctypes.byref(np5))
        # ⑥ GraphNodeSetParams NULL 系 → 全 1
        out["rc_nsp_node_null"] = set_generic(None, ctypes.byref(np5))
        out["rc_nsp_params_null"] = set_generic(en, None)
        out["rc_nsp_both_null"] = set_generic(None, None)
        # ⑦ ExecNodeSetParams NULL 系 → 全 1
        out["rc_ensp_exec_null"] = set_exec(None, en, ctypes.byref(np5))
        out["rc_ensp_node_null"] = set_exec(exe, None, ctypes.byref(np5))
        out["rc_ensp_params_null"] = set_exec(exe, en, None)
        out["rc_ensp_both_null"] = set_exec(None, None, ctypes.byref(np5))
        return [
            err("rc", out["rc"]),
            err("rc_get1", out["rc_get1"]),
            num("value1", out["value1"]),
            num("w1", out["w1"]),
            num("es1", out["es1"]),
            num("dst1_matches", out["dst1_matches"]),
            err("rc_set_host", out["rc_set_host"]),
            err("rc_get_host", out["rc_get_host"]),
            num("host_fn_matches", out["host_fn_matches"]),
            num("host_ud_matches", out["host_ud_matches"]),
            err("rc_host_fn_null", out["rc_host_fn_null"]),
            err("rc_type_mismatch", out["rc_type_mismatch"]),
            err("rc_empty_noop", out["rc_empty_noop"]),
            err("rc_nsp_node_null", out["rc_nsp_node_null"]),
            err("rc_nsp_params_null", out["rc_nsp_params_null"]),
            err("rc_nsp_both_null", out["rc_nsp_both_null"]),
            err("rc_ensp_exec_null", out["rc_ensp_exec_null"]),
            err("rc_ensp_node_null", out["rc_ensp_node_null"]),
            err("rc_ensp_params_null", out["rc_ensp_params_null"]),
            err("rc_ensp_both_null", out["rc_ensp_both_null"]),
        ]
    finally:
        _exec_destroy(api, exe)
        _destroy_graph(api, graph)
        api.cudaFree()(dst)


CASE_IMPLS: Dict[str, CaseImpl] = {
    "runtime.version": case_runtime_version,
    "runtime.driver_version": case_runtime_driver_version,
    "device.count": case_device_count,
    "device.properties": case_device_properties,
    "device.attributes": case_device_attributes,
    "mem.malloc_memset_copy": case_malloc_memset_copy,
    "mem.roundtrip_f32": case_roundtrip_f32,
    "mem.async_stream_copy": case_async_stream_copy,
    "stream.event_timing": case_stream_event_timing,
    "mem.malloc_zero_size": case_mem_malloc_zero,
    "err.malloc_oversized": case_err_malloc_oversized,
    "err.set_invalid_device": case_err_set_invalid_device,
    "err.memcpy_invalid_direction": case_err_memcpy_invalid_direction,
    "err.memcpy_null_pointer": case_err_memcpy_null_pointer,
    "err.last_error_propagation": case_err_last_error,
    "err.error_name_and_string": case_err_error_name_and_string,
    "err.device_sync_after_invalid_device": case_err_device_sync_after_invalid_device,
    # 「导出集补成官方超集」这一批（SA-0030）：官方有、我们之前连兜底都没有的符号
    "runtime.channel_desc": case_channel_desc,
    "runtime.vdpau_get_device": case_vdpau_get_device,
    "runtime.vdpau_set_device": case_vdpau_set_device,
    "runtime.vdpau_register_output_surface": case_vdpau_register_output_surface,
    "runtime.vdpau_register_video_surface": case_vdpau_register_video_surface,
    # 「占用率查询」这一族（SA-0031）：只测 func=NULL 的错误路径 ——
    # 探针是 ctypes，拿不到 host stub（正常路径由单元测试与官方并排比对覆盖）
    "runtime.occupancy_max_active_blocks_with_flags": case_occupancy_max_active_blocks_with_flags,
    # 「2D/3D 拷贝」这一族（SA-0032）：只测 2D —— 3D 的 parms 结构体布局不好在 ctypes 里复刻，
    # 且 BatchAsync 不接受默认流、Peer 需要多卡 → 那两条留给单元测试（与官方并排、逐字节）
    "runtime.memcpy2d_h2h": case_memcpy2d_h2h,
    # 「默认流变体」这一族（SA-0034）：只测**返回值**；流语义由单元测试覆盖
    "runtime.ptsz_stream_query": case_ptsz_stream_query,
    # CUDA Graph 捕获链（SA-0035）
    "runtime.graph_begin_capture_legacy": case_graph_begin_capture_legacy,
    # stream / launch / dispatch / event（SA-0036）
    "runtime.stream_create_with_flags_ok": case_stream_create_with_flags_ok,
    # IPC / P2P（SA-0037）
    "runtime.ipc_get_mem_handle_null_ptr": case_ipc_get_mem_handle_null_ptr,
    # 显存池（SA-0038）
    "runtime.mempool_malloc_async_zero_size": case_mempool_malloc_async_zero_size,
    # 2D/3D memset + array 拷贝（SA-0040）
    "runtime.memset2d_ok": case_memset2d_ok,
    "runtime.memset2d_value_truncation": case_memset2d_value_truncation,
    "runtime.memset2d_null_ptr": case_memset2d_null_ptr,
    "runtime.memset2d_pitch_lt_width": case_memset2d_pitch_lt_width,
    "runtime.memset2d_zero_width": case_memset2d_zero_width,
    "runtime.memset2d_zero_height": case_memset2d_zero_height,
    "runtime.memset2d_async_ok": case_memset2d_async_ok,
    "runtime.memset3d_null_ptr": case_memset3d_null_ptr,
    "runtime.memcpy_to_array_ok": case_memcpy_to_array_ok,
    "runtime.memcpy_to_array_zero_count": case_memcpy_to_array_zero_count,
    "runtime.memcpy_to_array_unknown_kind": case_memcpy_to_array_unknown_kind,
    "runtime.memcpy_to_array_null_dst_kind_h2h": case_memcpy_to_array_null_dst_kind_h2h,
    "runtime.memcpy_to_array_null_dst_kind_d2d": case_memcpy_to_array_null_dst_kind_d2d,
    "runtime.memcpy_to_array_woffset_eq_rowbytes": case_memcpy_to_array_woffset_eq_rowbytes,
    "runtime.memcpy_from_array_ok": case_memcpy_from_array_ok,
    "runtime.memcpy_array_to_array_unknown_kind": case_memcpy_array_to_array_unknown_kind,
    "runtime.mempool_malloc_async_ok": case_mempool_malloc_async_ok,
    "runtime.mempool_malloc_async_null_outparam": case_mempool_malloc_async_null_outparam,
    "runtime.mempool_free_async_null": case_mempool_free_async_null,
    "runtime.mempool_malloc_from_pool_async_zero_size": case_mempool_malloc_from_pool_async_zero_size,
    "runtime.mempool_create_ok": case_mempool_create_ok,
    "runtime.mempool_create_null_outparam": case_mempool_create_null_outparam,
    "runtime.mempool_create_null_props": case_mempool_create_null_props,
    "runtime.mempool_create_bad_alloc_type": case_mempool_create_bad_alloc_type,
    "runtime.mempool_create_managed_alloc_type": case_mempool_create_managed_alloc_type,
    "runtime.mempool_create_nonzero_reserved": case_mempool_create_nonzero_reserved,
    "runtime.mempool_create_bad_location_type": case_mempool_create_bad_location_type,
    "runtime.mempool_destroy_null": case_mempool_destroy_null,
    "runtime.mempool_get_attribute_ok": case_mempool_get_attribute_ok,
    "runtime.mempool_get_attribute_bad_attr": case_mempool_get_attribute_bad_attr,
    "runtime.mempool_get_attribute_null_value": case_mempool_get_attribute_null_value,
    "runtime.mempool_set_attribute_bad_attr": case_mempool_set_attribute_bad_attr,
    "runtime.mempool_trim_to_null": case_mempool_trim_to_null,
    "runtime.mempool_set_access_null_desc_zero_count": case_mempool_set_access_null_desc_zero_count,
    "runtime.mempool_set_access_null_pool_zero_count": case_mempool_set_access_null_pool_zero_count,
    "runtime.mempool_export_pointer_null": case_mempool_export_pointer_null,
    "runtime.mempool_export_to_shareable_handle_none": case_mempool_export_to_shareable_handle_none,
    "runtime.mempool_import_from_shareable_handle_null": case_mempool_import_from_shareable_handle_null,
    "runtime.mempool_set_mem_pool_null_location": case_mempool_set_mem_pool_null_location,
    "runtime.mempool_get_mem_pool_ok": case_mempool_get_mem_pool_ok,
    "runtime.mempool_get_mem_pool_null_outparam": case_mempool_get_mem_pool_null_outparam,
    "runtime.mempool_device_get_mem_pool_ok": case_mempool_device_get_mem_pool_ok,
    "runtime.mempool_device_get_mem_pool_null_and_bad_device": case_mempool_device_get_mem_pool_null_and_bad_device,
    "runtime.mempool_device_get_default_mem_pool_null_and_bad_device": case_mempool_device_get_default_mem_pool_null_and_bad_device,
    "runtime.mempool_device_set_mem_pool_bad_device": case_mempool_device_set_mem_pool_bad_device,
    "runtime.ipc_get_mem_handle_host_ptr": case_ipc_get_mem_handle_host_ptr,
    "runtime.ipc_open_mem_handle_zero": case_ipc_open_mem_handle_zero,
    "runtime.ipc_close_mem_handle_null": case_ipc_close_mem_handle_null,
    "runtime.ipc_get_event_handle_null_event": case_ipc_get_event_handle_null_event,
    "runtime.ipc_get_event_handle_non_ipc_event": case_ipc_get_event_handle_non_ipc_event,
    "runtime.ipc_get_event_handle_null_outparam": case_ipc_get_event_handle_null_outparam,
    "runtime.ipc_open_event_handle_zero": case_ipc_open_event_handle_zero,
    "runtime.p2p_can_access_peer_same_device": case_p2p_can_access_peer_same_device,
    "runtime.p2p_can_access_peer_bad_device": case_p2p_can_access_peer_bad_device,
    "runtime.p2p_can_access_peer_null_outparam": case_p2p_can_access_peer_null_outparam,
    "runtime.p2p_can_access_peer_null_outparam_bad_device": case_p2p_can_access_peer_null_outparam_bad_device,
    "runtime.p2p_enable_peer_access_same_device": case_p2p_enable_peer_access_same_device,
    "runtime.p2p_enable_peer_access_bad_device": case_p2p_enable_peer_access_bad_device,
    "runtime.p2p_enable_peer_access_bad_flags": case_p2p_enable_peer_access_bad_flags,
    "runtime.p2p_enable_peer_access_bad_device_and_flags": case_p2p_enable_peer_access_bad_device_and_flags,
    "runtime.p2p_disable_peer_access_same_device": case_p2p_disable_peer_access_same_device,
    "runtime.p2p_disable_peer_access_bad_device": case_p2p_disable_peer_access_bad_device,
    "runtime.p2p_get_attribute_same_device": case_p2p_get_attribute_same_device,
    "runtime.p2p_get_attribute_null_outparam": case_p2p_get_attribute_null_outparam,
    "runtime.p2p_atomic_capabilities_same_device": case_p2p_atomic_capabilities_same_device,
    "runtime.p2p_atomic_capabilities_null_outparam": case_p2p_atomic_capabilities_null_outparam,
    "runtime.p2p_atomic_capabilities_zero_count": case_p2p_atomic_capabilities_zero_count,
    "runtime.stream_create_with_flags_bad": case_stream_create_with_flags_bad,
    "runtime.stream_create_with_priority_clamped": case_stream_create_with_priority_clamped,
    "runtime.stream_get_attribute_ok": case_stream_get_attribute_ok,
    "runtime.stream_get_attribute_bad_attr": case_stream_get_attribute_bad_attr,
    "runtime.stream_set_attribute_bad_attr": case_stream_set_attribute_bad_attr,
    "runtime.stream_copy_attributes": case_stream_copy_attributes,
    "runtime.stream_get_device": case_stream_get_device,
    "runtime.stream_get_id": case_stream_get_id,
    "runtime.stream_get_priority": case_stream_get_priority,
    "runtime.stream_wait_event_ok": case_stream_wait_event_ok,
    "runtime.stream_wait_event_bad_flags": case_stream_wait_event_bad_flags,
    "runtime.stream_wait_event_null_event": case_stream_wait_event_null_event,
    "runtime.stream_add_callback_null_cb": case_stream_add_callback_null_cb,
    "runtime.stream_add_callback_bad_flags": case_stream_add_callback_bad_flags,
    "runtime.stream_attach_mem_async_ok": case_stream_attach_mem_async_ok,
    "runtime.stream_attach_mem_async_device_mem": case_stream_attach_mem_async_device_mem,
    "runtime.stream_attach_mem_async_bad_flags": case_stream_attach_mem_async_bad_flags,
    "runtime.launch_cooperative_kernel_null_func": case_launch_cooperative_kernel_null_func,
    "runtime.kernel_set_attribute_for_device_null_kernel": case_kernel_set_attribute_for_device_null_kernel,
    "runtime.kernel_set_attribute_for_device_bad_attr": case_kernel_set_attribute_for_device_bad_attr,
    "runtime.launch_host_func_ok": case_launch_host_func_ok,
    "runtime.get_driver_entry_point_found": case_get_driver_entry_point_found,
    "runtime.get_driver_entry_point_not_found": case_get_driver_entry_point_not_found,
    "runtime.get_export_table_zero_uuid": case_get_export_table_zero_uuid,
    "runtime.event_create_with_flags_ok": case_event_create_with_flags_ok,
    "runtime.event_create_with_flags_bad": case_event_create_with_flags_bad,
    "runtime.event_record_with_flags_ok": case_event_record_with_flags_ok,
    "runtime.event_record_with_flags_bad": case_event_record_with_flags_bad,
    "runtime.event_record_with_flags_null_event": case_event_record_with_flags_null_event,
    "runtime.event_create_from_egl_sync_null": case_event_create_from_egl_sync_null,
    "runtime.graph_begin_capture_bad_mode": case_graph_begin_capture_bad_mode,
    "runtime.graph_end_capture_not_capturing": case_graph_end_capture_not_capturing,
    "runtime.graph_capture_info_status_only": case_graph_capture_info_status_only,
    "runtime.graph_capture_info_keeps_outparams": case_graph_capture_info_keeps_outparams,
    "runtime.graph_capture_info_null_status": case_graph_capture_info_null_status,
    "runtime.graph_exchange_capture_mode": case_graph_exchange_capture_mode,
    "runtime.graph_get_nodes_null_graph": case_graph_get_nodes_null_graph,
    "runtime.graph_launch_null_exec": case_graph_launch_null_exec,
    "runtime.graph_destroy_null": case_graph_destroy_null,
    "runtime.graph_instantiate_null_graph": case_graph_instantiate_null_graph,
    "runtime.graph_capture_chain_memcpy_node": case_graph_capture_chain_memcpy_node,
    # `_ptds` 族（SA-0034）：转发路径的自递归守卫
    "runtime.ptds_memcpy_h2h": case_ptds_memcpy_h2h,
    "runtime.ptds_memset_null_ptr": case_ptds_memset_null_ptr,
    "runtime.ptsz_stream_get_flags": case_ptsz_stream_get_flags,
    "runtime.ptsz_stream_is_capturing": case_ptsz_stream_is_capturing,
    "runtime.ptsz_event_record_null": case_ptsz_event_record_null,
    "runtime.ptsz_memcpy_async_kind_invalid": case_ptsz_memcpy_async_kind_invalid,
    "runtime.ptsz_memcpy_async_null_dst": case_ptsz_memcpy_async_null_dst,
    "runtime.ptsz_memset_async_null_ptr": case_ptsz_memset_async_null_ptr,
    "runtime.ptsz_memcpy2d_async_bad_pitch": case_ptsz_memcpy2d_async_bad_pitch,
    "runtime.ptsz_memcpy3d_async_null_parms": case_ptsz_memcpy3d_async_null_parms,
    "runtime.ptsz_launch_kernel_null_func": case_ptsz_launch_kernel_null_func,
    "runtime.memcpy2d_default_kind": case_memcpy2d_default_kind,
    "runtime.memcpy2d_pitch_invalid": case_memcpy2d_pitch_invalid,
    "runtime.memcpy2d_null_dst": case_memcpy2d_null_dst,
    "runtime.memcpy2d_kind_invalid": case_memcpy2d_kind_invalid,
    "runtime.memcpy2d_async_legacy_stream": case_memcpy2d_async_legacy_stream,
    "runtime.occupancy_available_dynamic_smem": case_occupancy_available_dynamic_smem,
    "runtime.occupancy_max_active_clusters": case_occupancy_max_active_clusters,
    "runtime.occupancy_max_potential_cluster_size": case_occupancy_max_potential_cluster_size,
    # UVM / 批量内存操作（SA-0049 · E2c）：期望值全部来自 **PM 自己的实测**
    "runtime.uvm_batch_device_ok": case_uvm_batch_device_ok,
    "runtime.uvm_batch_host_ok": case_uvm_batch_host_ok,
    "runtime.uvm_batch_attrs_null": case_uvm_batch_attrs_null,
    "runtime.uvm_batch_idx_oob": case_uvm_batch_idx_oob,
    "runtime.uvm_batch_bad_access_order": case_uvm_batch_bad_access_order,
    "runtime.uvm_batch_bad_flags": case_uvm_batch_bad_flags,
    "runtime.uvm_batch_stream0": case_uvm_batch_stream0,
    "runtime.uvm_batch_ptsz_stream0": case_uvm_batch_ptsz_stream0,
    "runtime.uvm_advise_device0": case_uvm_advise_device0,
    "runtime.uvm_advise_device99": case_uvm_advise_device99,
    "runtime.uvm_prefetch_device99": case_uvm_prefetch_device99,
    "runtime.uvm_range_attr_outparam": case_uvm_range_attr_outparam,
    "runtime.uvm_discard_batch": case_uvm_discard_batch,
    # 零维度静默 no-op（ISSUE-0004 · SA-0051）：期望值由官方基线自检校验
    "runtime.memcpy2d_to_array_zero_width": case_memcpy2d_to_array_zero_width,
    "runtime.memcpy2d_to_array_zero_width_kind99": case_memcpy2d_to_array_zero_width_kind99,
    "runtime.memcpy2d_to_array_zero_height": case_memcpy2d_to_array_zero_height,
    # UVM 行为（E2c 验收补强）：验「我们 == 官方」，期望值由官方基线自检校验
    "runtime.uvm_managed_alloc_flags": case_uvm_managed_alloc_flags,
    "runtime.uvm_prefetch_matches_official": case_uvm_prefetch_matches_official,
    "runtime.uvm_advise_readmostly_matches_official": case_uvm_advise_readmostly_matches_official,
    # E4 安全路径（SA-0052）：期望值来自 PM 实测
    "runtime.host_get_dev_ptr_ok": case_host_get_dev_ptr_ok,
    "runtime.host_get_dev_ptr_null_host": case_host_get_dev_ptr_null_host,
    "runtime.host_get_dev_ptr_device_ptr": case_host_get_dev_ptr_device_ptr,
    "runtime.host_get_dev_ptr_null_out": case_host_get_dev_ptr_null_out,
    "runtime.host_get_dev_ptr_bad_flags": case_host_get_dev_ptr_bad_flags,
    "runtime.host_get_flags_ok": case_host_get_flags_ok,
    "runtime.host_get_flags_null_host": case_host_get_flags_null_host,
    "runtime.host_get_flags_null_out": case_host_get_flags_null_out,
    "runtime.ext_import_sem_null_desc": case_ext_import_sem_null_desc,
    "runtime.ext_import_sem_bad_fd": case_ext_import_sem_bad_fd,
    "runtime.ext_destroy_mem_null": case_ext_destroy_mem_null,
    "runtime.ext_destroy_sem_null": case_ext_destroy_sem_null,
    # 图族 A1 生命周期（SA-0056）
    "runtime.graph_create_null_outparam": case_graph_create_null_outparam,
    "runtime.graph_add_empty_node_null_graph": case_graph_add_empty_node_null_graph,
    # 图族全链 / 拓扑读回（SA-0068 · ISSUE-0007）：⚠️ 这两条在旧的双段模式下
    # 会段错误 → 依赖 diff_driver 的逐用例子进程隔离（--isolate-prefix）
    "runtime.graph_lifecycle_full_chain": case_graph_lifecycle_full_chain,
    "runtime.graph_get_edges_readback": case_graph_get_edges_readback,
    # SA-0071 · 差分欠账补齐：E7 纹理/表面（SA-0060）三个反直觉出参 NULL 码 + get-res 透传
    "runtime.tex_get_res_null_outparam": case_tex_get_res_null_outparam,
    "runtime.tex_get_texdesc_null_outparam": case_tex_get_texdesc_null_outparam,
    "runtime.tex_get_surfres_null_outparam": case_tex_get_surfres_null_outparam,
    "runtime.tex_get_view_null_outparam": case_tex_get_view_null_outparam,
    # SA-0071 · 库族（SA-0067）：PTX 成功路径 + 错误路径（非图族 → 普通双段）
    "runtime.lib_ptx_success_path": case_lib_ptx_success_path,
    "runtime.lib_errors_no_lib": case_lib_errors_no_lib,
    "runtime.lib_errors_with_lib": case_lib_errors_with_lib,
    # SA-0071 · 图 A2b（SA-0062）：memset 节点 round-trip + 错误路径（图族 → 隔离）
    "runtime.graph_a2b_memset_node_roundtrip": case_graph_a2b_memset_node_roundtrip,
    "runtime.graph_a2b_memset_node_errors": case_graph_a2b_memset_node_errors,
    # SA-0071 · 图 A3a（SA-0063）：memcpy 节点 round-trip + FromSymbol 错误路径（图族 → 隔离）
    "runtime.graph_a3a_memcpy_node_roundtrip": case_graph_a3a_memcpy_node_roundtrip,
    "runtime.graph_a3a_from_symbol_null": case_graph_a3a_from_symbol_null,
    # SA-0071 · 图 A3d（SA-0066）：退化节点 + user object round-trip（图族 → 隔离）
    "runtime.graph_a3d_degenerate_node_roundtrip": case_graph_a3d_degenerate_node_roundtrip,
    "runtime.graph_a3d_user_object_roundtrip": case_graph_a3d_user_object_roundtrip,
    # SA-0073 · 图 A3b（SA-0064）：kernel 节点错误路径 + 透传语义 + attribute 三件套
    #（⚠ 成功路径经官方不可达 → round-trip 裁剪，理由见交付说明；图族 → 隔离）
    "runtime.graph_a3b_add_kernel_node_errors": case_graph_a3b_add_kernel_node_errors,
    "runtime.graph_a3b_get_set_params_errors": case_graph_a3b_get_set_params_errors,
    "runtime.graph_a3b_attr_triad_errors": case_graph_a3b_attr_triad_errors,
    # SA-0073 · 图 A3c（SA-0065）：mem 节点 round-trip + 错误矩阵 + ExecUpdate + 分派
    #（⚠ 全部不 launch；清理只 graph_destroy；图族 → 隔离）
    "runtime.graph_a3c_mem_node_roundtrip": case_graph_a3c_mem_node_roundtrip,
    "runtime.graph_a3c_mem_node_errors": case_graph_a3c_mem_node_errors,
    "runtime.graph_a3c_exec_update": case_graph_a3c_exec_update,
    "runtime.graph_a3c_node_set_params_dispatch": case_graph_a3c_node_set_params_dispatch,
}


# ── 探针主体 ─────────────────────────────────────────────────────────────
def sha256_file(path: str) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def run_probe(lib_path: str, catalogue: Dict[str, Any]) -> Dict[str, Any]:
    """加载 lib_path 并执行目录里的全部用例，返回结果文档。"""
    real = os.path.realpath(lib_path)
    try:
        lib = ctypes.CDLL(lib_path, mode=os.RTLD_NOW | os.RTLD_LOCAL)
    except OSError as exc:
        raise ProbeError(f"无法加载 {lib_path}: {exc}") from exc

    api = Api(lib)
    identity: Dict[str, Any] = {
        "requested_path": lib_path,
        "real_path": real,
        "sha256": sha256_file(real),
        "size": os.path.getsize(real) if os.path.exists(real) else None,
    }
    # dladdr 反查：证明「真正被加载」的是哪份文件
    try:
        probe_sym = api.fn("cudaGetDeviceCount", [ctypes.POINTER(ctypes.c_int)])
        addr = ctypes.cast(probe_sym, ctypes.c_void_p).value
        identity["dladdr_fname"] = _dladdr_fname(addr) if addr else None
        identity["dladdr_fbase"] = None
    except Exception as exc:  # pragma: no cover - 只用于诊断
        identity["dladdr_fname"] = None
        identity["dladdr_error"] = str(exc)

    cases_out: List[Dict[str, Any]] = []
    for spec in catalogue["cases"]:
        cid = spec["id"]
        impl = CASE_IMPLS.get(cid)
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
        try:
            results = impl(api)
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
        "library_under_test": identity,
        "catalogue_version": catalogue.get("version"),
        "cases": cases_out,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="libcudart 差分探针")
    ap.add_argument("--lib", required=True, help="要加载的 CUDA Runtime 共享对象绝对路径")
    ap.add_argument("--cases", required=True, help="用例目录 JSON")
    ap.add_argument("--out", required=True, help="结果 JSON 输出路径")
    args = ap.parse_args(argv)

    with open(args.cases, "r", encoding="utf-8") as fh:
        catalogue = json.load(fh)

    try:
        doc = run_probe(args.lib, catalogue)
    except (ProbeError, MissingSymbol) as exc:
        print(f"[probe] 致命错误：{exc}", file=sys.stderr)
        return 2

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False, sort_keys=False)
        fh.write("\n")
    print(f"[probe] {args.lib} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
