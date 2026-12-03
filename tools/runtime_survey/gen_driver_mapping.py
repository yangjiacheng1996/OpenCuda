#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · SA-0033 · runtime(cuda*) → driver(cu*) 映射表生成器

为什么需要这个工具
------------------
CUDA 的官方头文件在 `cuda.h` 里有一整层「版本重定向」：
`#define cuGraphAddKernelNode cuGraphAddKernelNode_v2`（`cuda.h:160`）、
`#define cuStreamGetCaptureInfo __CUDA_API_PTSZ(cuStreamGetCaptureInfo_v3)`（`cuda.h:180`）……
**同一个名字在头文件里指向的是带版本号的另一个符号**，
而 `libcuda.so.1` 同时导出「基名（v1 ABI）」与「`_v2`/`_v3` ABI」两套。

→ 直接 `dlsym("cuGraphAddKernelNode")` 拿到的是 **v1 结构体布局**，
  传 v2 结构体给它 = **静默读错字段**（`CUDA_KERNEL_NODE_PARAMS_v1` 56 B vs `_v2` 72 B）。

本工具**只读官方公开头文件**（不碰二进制实现），把映射表、版本后缀、结构体宽度差异一次性打印出来，
供实现阶段逐条核对。净室：只用公开声明。

用法
----
    python3 tools/runtime_survey/gen_driver_mapping.py                 # 全部 libcudart 导出
    python3 tools/runtime_survey/gen_driver_mapping.py --graph-only    # 只看图 API 族
    python3 tools/runtime_survey/gen_driver_mapping.py --include /usr/local/cuda-13.0/targets/x86_64-linux/include

输出：Markdown 表格 + 「无驱动等价物」清单 + 结构体宽度表。
"""

from __future__ import annotations

import argparse
import os
import re
import sys

DEFAULT_INCLUDE = "/usr/local/cuda-13.0/targets/x86_64-linux/include"

# ── runtime → driver 的命名例外 ────────────────────────────────────────────
# 捕获族：runtime 的名字和 driver 的名字不一致，且 driver 必须取版本后缀。
CAPTURE_MAP = {
    "cudaStreamBeginCapture": "cuStreamBeginCapture_v2",
    "cudaStreamBeginCaptureToGraph": "cuStreamBeginCaptureToGraph",
    "cudaStreamEndCapture": "cuStreamEndCapture",
    "cudaStreamIsCapturing": "cuStreamIsCapturing",
    "cudaStreamGetCaptureInfo": "cuStreamGetCaptureInfo_v3",
    "cudaStreamUpdateCaptureDependencies": "cuStreamUpdateCaptureDependencies_v2",
    "cudaThreadExchangeStreamCaptureMode": "cuThreadExchangeStreamCaptureMode",
    "cudaLaunchHostFunc": "cuLaunchHostFunc",
    "cudaEventRecordWithFlags": "cuEventRecordWithFlags",
}

# runtime 独有的「一维 / 符号拷贝」节点 API：驱动侧完全没有（实测 cuda.h 无声明、
# libcuda.so.1 无导出）→ 只能自己组装 CUDA_MEMCPY3D 再调驱动。
RUNTIME_ONLY_GRAPH = {
    "cudaGraphAddMemcpyNode1D", "cudaGraphAddMemcpyNodeFromSymbol", "cudaGraphAddMemcpyNodeToSymbol",
    "cudaGraphMemcpyNodeSetParams1D", "cudaGraphMemcpyNodeSetParamsFromSymbol",
    "cudaGraphMemcpyNodeSetParamsToSymbol",
    "cudaGraphExecMemcpyNodeSetParams1D", "cudaGraphExecMemcpyNodeSetParamsFromSymbol",
    "cudaGraphExecMemcpyNodeSetParamsToSymbol",
}

# 结构体宽度陷阱（实测 sizeof，见 docs/reports/cuda-graph-analysis.md §3.3）
STRUCT_WIDTH_NOTES = {
    "cudaGraphAddKernelNode": "结构体 56 B(runtime) vs 72 B(driver _v2) → 不可 memcpy",
    "cudaGraphKernelNodeGetParams": "同上",
    "cudaGraphKernelNodeSetParams": "同上",
    "cudaGraphExecKernelNodeSetParams": "同上",
    "cudaGraphAddMemcpyNode": "cudaMemcpy3DParms 160 B vs CUDA_MEMCPY3D 200 B → 必须逐字段转换",
    "cudaGraphMemcpyNodeGetParams": "同上",
    "cudaGraphMemcpyNodeSetParams": "同上",
    "cudaGraphExecMemcpyNodeSetParams": "同上",
}


def read(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def collect_driver(inc: str):
    """返回 (主区声明, __CUDA_API_VERSION_INTERNAL 区声明, 重定向宏)"""
    text = read(os.path.join(inc, "cuda.h"))
    lines = text.split("\n")
    primary, internal = {}, {}
    for i, line in enumerate(lines, 1):
        m = re.search(r"\b(cu[A-Za-z_0-9]+)\s*\((.*)$", line)
        if not m or "CUDAAPI" not in line:
            continue
        name = m.group(1)
        buf, j = line, i
        while ")" not in buf and j < len(lines):
            j += 1
            buf += " " + lines[j - 1].strip()
        mm = re.search(re.escape(name) + r"\s*\((.*)\)\s*;", buf)
        if not mm:
            continue
        params = re.sub(r"\s+", " ", mm.group(1)).strip()
        # 主区 = 第一个 `#if defined(__CUDA_API_VERSION_INTERNAL)` 之前
        if i < 25407:
            primary.setdefault(name, (i, params))
        else:
            internal.setdefault(name, (i, params))
    redirect = {}
    for i, line in enumerate(lines, 1):
        if i > 240:
            break
        m = re.match(r"\s*#define\s+(cu[A-Za-z_0-9]*)\s+(\S.*?)\s*$", line)
        if m:
            redirect[m.group(1)] = (m.group(2), i)
    return primary, internal, redirect


def collect_runtime(inc: str):
    text = read(os.path.join(inc, "cuda_runtime_api.h"))
    lines = text.split("\n")
    out = {}
    for i, line in enumerate(lines, 1):
        m = re.search(r"\bCUDARTAPI\s+(cuda[A-Za-z_0-9]+)\s*\((.*)$", line)
        if not m:
            continue
        name = m.group(1)
        buf, j = line, i
        while ")" not in buf and j < len(lines):
            j += 1
            buf += " " + lines[j - 1].strip()
        mm = re.search(re.escape(name) + r"\s*\((.*)\)\s*;", buf)
        if not mm:
            continue
        out.setdefault(name, (i, re.sub(r"\s+", " ", mm.group(1)).strip()))
    return out


def n_params(p: str) -> int:
    return len([x for x in re.sub(r"\s+", " ", p).split(",") if x.strip()])


# runtime → driver 的**命名别名**（名字不一样，但驱动侧确实有等价物）。
# 全部经 `cuda.h` 声明 + `nm -D libcuda.so.1` 导出表**双向核实**（见
# docs/reports/cuda-graph-analysis.md §10.11）。值为 None = 驱动侧**没有**等价物。
NAME_ALIAS = {
    # ---- 显存 ----
    "cudaMalloc": "cuMemAlloc_v2",
    "cudaMallocAsync": "cuMemAllocAsync",
    "cudaFreeAsync": "cuMemFreeAsync",
    "cudaMallocFromPoolAsync": "cuMemAllocFromPoolAsync",
    "cudaMallocPitch": "cuMemAllocPitch_v2",
    "cudaMalloc3D": None,                 # CUDA 13 的 libcuda 没有 cuMemAlloc3D
    # ---- 数组 / mipmap ----
    "cudaMallocArray": "cuArrayCreate",
    "cudaMalloc3DArray": "cuArray3DCreate",
    "cudaFreeArray": "cuArrayDestroy",
    "cudaMallocMipmappedArray": "cuMipmappedArrayCreate",
    "cudaFreeMipmappedArray": "cuMipmappedArrayDestroy",
    "cudaGetMipmappedArrayLevel": "cuMipmappedArrayGetLevel",
    "cudaArrayGetInfo": "cuArrayGetDescriptor",
    "cudaArrayGetPlane": "cuArrayGetPlane",
    "cudaArrayGetMemoryRequirements": "cuArrayGetMemoryRequirements",
    "cudaArrayGetSparseProperties": "cuArrayGetSparseProperties",
    "cudaMipmappedArrayGetMemoryRequirements": "cuMipmappedArrayGetMemoryRequirements",
    "cudaMipmappedArrayGetSparseProperties": "cuMipmappedArrayGetSparseProperties",
    # ---- P2P（注意：驱动是 **context 级**，运行时是 device 级）----
    "cudaDeviceEnablePeerAccess": "cuCtxEnablePeerAccess",
    "cudaDeviceDisablePeerAccess": "cuCtxDisablePeerAccess",
    "cudaDeviceCanAccessPeer": "cuDeviceCanAccessPeer",
    # ---- 事件（驱动**没有**带 flags 的创建接口）----
    "cudaEventCreateWithFlags": None,
    "cudaEventCreateFromEGLSync": None,
    # ---- memset（驱动没有 3D 版本）----
    "cudaMemset2D": "cuMemsetD2D8",
    "cudaMemset2DAsync": "cuMemsetD2D8Async",
    "cudaMemset3D": None,                 # 需用 cuMemsetD2D8 逐行拼
    "cudaMemset3DAsync": None,
    # ---- host ----
    "cudaHostGetDevicePointer": "cuMemHostGetDevicePointer",
    "cudaHostGetFlags": "cuMemHostGetFlags",
    # ---- 符号（运行时独有）----
    "cudaGetSymbolAddress": None,
    "cudaGetSymbolSize": None,
    "cudaGetKernel": None,
    # ---- 数组拷贝 / 符号拷贝（运行时独有，需用 cuMemcpy2D/3D 拼）----
    "cudaMemcpyArrayToArray": None,
    "cudaMemcpyFromArray": None,
    "cudaMemcpyToArray": None,
    "cudaMemcpyFromArrayAsync": None,
    "cudaMemcpyToArrayAsync": None,
    "cudaMemcpyFromSymbolAsync": None,
    "cudaMemcpyToSymbolAsync": None,
    # ---- profiler（不是驱动 API，是 CUPTI）----
    "cudaProfilerStart": None,
    "cudaProfilerStop": None,
    # ---- dispatch ----
    "cudaGetDriverEntryPoint": "cuGetProcAddress_v2",
    "cudaGetExportTable": "cuGetExportTable",
    # ---- 显存池 ----
    "cudaMemPoolCreate": "cuMemPoolCreate",
    "cudaMemPoolDestroy": "cuMemPoolDestroy",
    "cudaMemPoolTrimTo": "cuMemPoolTrimTo",
    "cudaMemPoolGetAccess": "cuMemPoolGetAccess",
    "cudaMemPoolSetAccess": "cuMemPoolSetAccess",
    "cudaMemPoolGetAttribute": "cuMemPoolGetAttribute",
    "cudaMemPoolSetAttribute": "cuMemPoolSetAttribute",
    "cudaMemPoolExportPointer": "cuMemPoolExportPointer",
    "cudaMemPoolImportPointer": "cuMemPoolImportPointer",
    "cudaMemPoolExportToShareableHandle": "cuMemPoolExportToShareableHandle",
    "cudaMemPoolImportFromShareableHandle": "cuMemPoolImportFromShareableHandle",
    "cudaMemGetMemPool": "cuMemGetMemPool",
    "cudaMemGetDefaultMemPool": "cuMemGetDefaultMemPool",
    "cudaMemSetMemPool": "cuMemSetMemPool",
    "cudaDeviceGetMemPool": "cuDeviceGetMemPool",
    "cudaDeviceSetMemPool": "cuDeviceSetMemPool",
    "cudaDeviceGetDefaultMemPool": "cuDeviceGetDefaultMemPool",
    # ---- 图内存属性 ----
    "cudaDeviceGraphMemTrim": "cuDeviceGraphMemTrim",
    "cudaDeviceGetGraphMemAttribute": "cuDeviceGetGraphMemAttribute",
    "cudaDeviceSetGraphMemAttribute": "cuDeviceSetGraphMemAttribute",
    # ---- 外部内存 / 信号量 ----
    "cudaImportExternalMemory": "cuImportExternalMemory",
    "cudaDestroyExternalMemory": "cuDestroyExternalMemory",
    "cudaImportExternalSemaphore": "cuImportExternalSemaphore",
    "cudaDestroyExternalSemaphore": "cuDestroyExternalSemaphore",
    "cudaExternalMemoryGetMappedBuffer": "cuExternalMemoryGetMappedBuffer",
    "cudaExternalMemoryGetMappedMipmappedArray": "cuExternalMemoryGetMappedMipmappedArray",
    "cudaSignalExternalSemaphoresAsync": "cuSignalExternalSemaphoresAsync",
    "cudaWaitExternalSemaphoresAsync": "cuWaitExternalSemaphoresAsync",
    # ---- IPC ----
    "cudaIpcGetMemHandle": "cuIpcGetMemHandle",
    "cudaIpcOpenMemHandle": "cuIpcOpenMemHandle",
    "cudaIpcCloseMemHandle": "cuIpcCloseMemHandle",
    "cudaIpcGetEventHandle": "cuIpcGetEventHandle",
    "cudaIpcOpenEventHandle": "cuIpcOpenEventHandle",
    # ---- library ----
    "cudaLibraryLoadData": "cuLibraryLoadData",
    "cudaLibraryLoadFromFile": "cuLibraryLoadFromFile",
    "cudaLibraryUnload": "cuLibraryUnload",
    "cudaLibraryGetKernel": "cuLibraryGetKernel",
    "cudaLibraryGetKernelCount": "cuLibraryGetKernelCount",
    "cudaLibraryEnumerateKernels": "cuLibraryEnumerateKernels",
    "cudaLibraryGetGlobal": "cuLibraryGetGlobal",
    "cudaLibraryGetManaged": "cuLibraryGetManaged",
    # ---- 日志 ----
    "cudaLogsCurrent": "cuLogsCurrent",
    "cudaLogsDumpToFile": "cuLogsDumpToFile",
    "cudaLogsDumpToMemory": "cuLogsDumpToMemory",
    "cudaLogsRegisterCallback": "cuLogsRegisterCallback",
    "cudaLogsUnregisterCallback": "cuLogsUnregisterCallback",
    # ---- 流 ----
    "cudaStreamCreateWithFlags": "cuStreamCreate",
    "cudaStreamCreateWithPriority": "cuStreamCreateWithPriority",
    "cudaStreamGetAttribute": "cuStreamGetAttribute",
    "cudaStreamSetAttribute": "cuStreamSetAttribute",
    "cudaStreamCopyAttributes": "cuStreamCopyAttributes",
    "cudaStreamGetDevice": "cuStreamGetDevice",
    "cudaStreamGetId": "cuStreamGetId",
    "cudaStreamGetPriority": "cuStreamGetPriority",
    "cudaStreamGetFlags": "cuStreamGetFlags",
    "cudaStreamWaitEvent": "cuStreamWaitEvent",
    "cudaStreamAddCallback": "cuStreamAddCallback",
    "cudaStreamAttachMemAsync": "cuStreamAttachMemAsync",
    "cudaStreamSynchronize": "cuStreamSynchronize",
    "cudaStreamQuery": "cuStreamQuery",
    # ---- 指针属性 / 查询 ----
    "cudaPointerGetAttributes": "cuPointerGetAttributes",
    "cudaDriverGetVersion": "cuDriverGetVersion",
    "cudaCtxResetPersistingL2Cache": "cuCtxResetPersistingL2Cache",
    "cudaKernelSetAttributeForDevice": "cuKernelSetAttribute",
    # ---- 内存范围 / 建议 ----
    "cudaMemRangeGetAttribute": "cuMemRangeGetAttribute",
    "cudaMemRangeGetAttributes": "cuMemRangeGetAttributes",
    "cudaMemAdvise": "cuMemAdvise",
    "cudaMemPrefetchAsync": "cuMemPrefetchAsync",
    "cudaMemDiscardBatchAsync": "cuMemDiscardBatchAsync",
    "cudaMemPrefetchBatchAsync": "cuMemPrefetchBatchAsync",
    "cudaMemDiscardAndPrefetchBatchAsync": "cuMemDiscardAndPrefetchBatchAsync",
    "cudaMemcpyBatchAsync": "cuMemcpyBatchAsync",
    # ---- 设备属性 / P2P 属性 ----
    "cudaDeviceGetP2PAttribute": "cuDeviceGetP2PAttribute",
    "cudaDeviceGetP2PAtomicCapabilities": "cuDeviceGetP2PAtomicCapabilities",
    "cudaDeviceGetHostAtomicCapabilities": "cuDeviceGetHostAtomicCapabilities",
    "cudaDeviceGetPCIBusId": "cuDeviceGetPCIBusId",
    "cudaDeviceGetByPCIBusId": "cuDeviceGetByPCIBusId",
    "cudaDeviceGetNvSciSyncAttributes": "cuDeviceGetNvSciSyncAttributes",
    "cudaDeviceRegisterAsyncNotification": "cuDeviceRegisterAsyncNotification",
    "cudaDeviceUnregisterAsyncNotification": "cuDeviceUnregisterAsyncNotification",
    "cudaDeviceGetTexture1DLinearMaxWidth": "cuDeviceGetTexture1DLinearMaxWidth",
    "cudaDeviceFlushGPUDirectRDMAWrites": "cuDeviceFlushGPUDirectRDMAWrites",
}


def resolve_real(name: str, redirect: dict):
    """跟随 cuda.h 的版本重定向宏，返回 (真正该 dlsym 的符号, 说明)

    `cuda.h:160` 的 `#define cuGraphAddKernelNode cuGraphAddKernelNode_v2` 意味着：
      * C++ 里写 `cuGraphAddKernelNode(...)` → 实际调用 `cuGraphAddKernelNode_v2`（v2 ABI，72 B 结构体）
      * `libcuda.so.1` 的**基名** `cuGraphAddKernelNode` 则是 **v1 ABI**（56 B 结构体）
    → 两者**不能混用**：必须明确选一条路。
    """
    if name not in redirect:
        return name, ""
    val, line = redirect[name]
    if val.startswith("__CUDA_API_PTSZ(") or val.startswith("__CUDA_API_PTDS("):
        real = val[val.index("(") + 1:-1]
        return real, f"cuda.h:{line} → {val}（per-thread default stream 变体；默认编译不加 _ptsz）"
    if val != name:
        return val, f"cuda.h:{line} → {val}（**基名是 v1 ABI，别取基名**）"
    return name, ""


def build_reverse(redirect: dict):
    """真实符号 → 头文件里的基名（用于回查声明所在行）"""
    rev = {}
    for name, (val, line) in redirect.items():
        if val.startswith("__CUDA_API_PTSZ(") or val.startswith("__CUDA_API_PTDS("):
            real = val[val.index("(") + 1:-1]
        else:
            real = val
        rev.setdefault(real, name)
    return rev


def find_decl(c: str, primary: dict, internal: dict, rev: dict):
    """找 c 的声明（优先主区；主区没有就回查重定向的基名）"""
    if c in primary:
        return primary[c], c
    base = rev.get(c)
    if base and base in primary:
        return primary[base], base
    if c in internal:
        return internal[c], c
    if base and base in internal:
        return internal[base], base
    return None, None




def driver_candidates(rt_name: str):
    if rt_name in CAPTURE_MAP:
        return [CAPTURE_MAP[rt_name]]
    if rt_name in NAME_ALIAS:
        a = NAME_ALIAS[rt_name]
        return [a] if a else []
    return ["cu" + rt_name[4:]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--include", default=DEFAULT_INCLUDE, help="CUDA include 目录")
    ap.add_argument("--graph-only", action="store_true", help="只输出图 API 族")
    ap.add_argument("--surface-csv", default=None,
                    help="full_surface.csv 路径；给了就只处理其中 libcudart 的 W 符号")
    args = ap.parse_args()

    inc = args.include
    for f in ("cuda.h", "cuda_runtime_api.h"):
        if not os.path.exists(os.path.join(inc, f)):
            print(f"[gen_driver_mapping] 找不到 {inc}/{f}", file=sys.stderr)
            return 2

    primary, internal, redirect = collect_driver(inc)
    runtime = collect_runtime(inc)
    rev = build_reverse(redirect)

    targets = sorted(runtime)
    if args.surface_csv:
        import csv
        with open(args.surface_csv, newline="") as fh:
            rows = list(csv.DictReader(fh))
        w = {r["symbol"] for r in rows if r["library"] == "libcudart" and r["binding"] == "W"}
        targets = sorted(w & set(runtime))
    if args.graph_only:
        targets = [t for t in targets
                   if t.startswith(("cudaGraph", "cudaUserObject"))
                   or t in CAPTURE_MAP
                   or "Capture" in t or t == "cudaLaunchHostFunc"]

    print(f"# runtime → driver 映射表（CUDA {inc}）\n")
    print(f"runtime 符号总数：{len(targets)}\n")
    print("| runtime 符号 | 驱动符号（**应 dlsym 这个**） | 头文件里的写法 | cuda.h 行 | 形参数 | 结构体宽度陷阱 |")
    print("| --- | --- | --- | --- | --- | --- |")

    no_equiv, versioned = [], []
    for t in targets:
        rline, rparams = runtime[t]
        cands = driver_candidates(t)
        found = None
        for c in cands:
            decl, base = find_decl(c, primary, internal, rev)
            if decl is not None:
                found = (c, decl, base)
                break
        if found is None:
            no_equiv.append(t)
            continue
        c, (cline, cparams), base = found
        real, why = resolve_real(c, redirect)
        nR, nD = n_params(rparams), n_params(cparams)
        shape = "同" if nR == nD else f"{nR}→{nD}"
        note = STRUCT_WIDTH_NOTES.get(t, "")
        if why:
            note = (note + "；" if note else "") + why
        if real != c:
            versioned.append((t, c, real, cline))
        shown = c if c == base else f"{c} (= {base})"
        print(f"| `{t}` | `{real}` | {shown} | {cline} | {shape} | {note} |")

    print()
    print("## 无驱动等价物（只能转发，或自己组装底层参数后调驱动）\n")
    for t in sorted(no_equiv):
        tag = "（runtime 独有：需自己组装 CUDA_MEMCPY3D）" if t in RUNTIME_ONLY_GRAPH else ""
        print(f"- `{t}`{tag}")

    if versioned:
        print()
        print("## ⚠️ 必须换版本后缀（基名是 v1 ABI，取错就静默读错字段）\n")
        print("| runtime 符号 | 头文件里的写法 | **应 dlsym 的符号** | cuda.h 行 |")
        print("| --- | --- | --- | --- |")
        for t, base, real, cline in versioned:
            print(f"| `{t}` | `{base}` | `{real}` | {cline} |")

    print()
    print("## `cuda.h` 里的版本重定向宏（决定实际调用哪个符号）\n")
    print("| cuda.h 行 | 宏 | 实际符号 |")
    print("| --- | --- | --- |")
    for k in sorted(redirect):
        if not k.startswith(("cuGraph", "cuStreamBeginCapture", "cuStreamEndCapture",
                             "cuStreamGetCaptureInfo", "cuStreamUpdateCaptureDependencies",
                             "cuStreamIsCapturing", "cuUserObject", "cuGraphics")):
            continue
        v, ln = redirect[k]
        real = v.replace("__CUDA_API_PTSZ(", "").replace("__CUDA_API_PTDS(", "").rstrip(")")
        print(f"| {ln} | `{k}` | `{real}` |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
