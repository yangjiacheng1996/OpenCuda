#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · E3 调用图采集器 · LD_PRELOAD 拦截器代码生成器

为什么需要这个生成器
--------------------
覆盖率矩阵要求 **符号级** 的调用次数。CUDA-X 库（cuBLAS / cuBLASLt / cuDNN / cuFFT / cuRAND /
cuSPARSE / cuSOLVER / NCCL）的公开入口在 nsys 与 CUPTI 的 **runtime/driver API 轨迹**里
**根本不会出现** —— nsys 与 CUPTI 只能看到 CUDA Runtime / Driver API 与 GPU 侧活动。

因此本生成器从**官方头文件**（只读，不改一个字）自动派生一份 `LD_PRELOAD` 拦截器：
把每个公开入口包一层 trampoline，调用真实实现（`dlsym(RTLD_NEXT, ...)`）的同时计数。

净室说明
--------
* 只使用**公开头文件中的声明**（API 签名），不读取、不反编译官方二进制实现；
* 真实实现通过动态链接器在运行时解析，**不复制任何官方代码**；
* 生成结果与官方头文件逐函数对应 —— 头文件变，生成结果跟着变。

用法
----
    python3 tools/callgraph/gen_interposer.py --out-dir <dir>

产出
----
    <dir>/interposer.cc   完整可编译的拦截器
    <dir>/build_meta.json 编译所需的 include 目录 / 目标 .so 清单（供 collect.sh 使用）
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# 库定义：每一项对应 manifest.lock「替换面」清单里的一个 soname
#
# 「soname」不再写死 —— 用 `so_globs`（通配）**探测**目标 venv 里实际存在的
# `.so`。原因（E7 实测）：
#   * PyTorch 2.14+cu130 的 wheel 把 CUDA 13 的库全部装在 `nvidia/cu13/lib`
#     （libcudart.so.13 / libcublas.so.13 / libcufft.so.12 / ...）；
#   * TensorFlow 2.22 的 wheel 只提供 **CUDA 12** 的库，而且是**按组件分开**的
#     （nvidia/cuda_runtime/lib/libcudart.so.12、nvidia/cublas/lib/libcublas.so.12、
#      nvidia/cufft/lib/libcufft.so.11、nvidia/cusolver/lib/libcusolver.so.11 ...）。
#   两种布局的**目录结构与 soname 都不同**，写死就只能采一种。
#
# 探测规则：按 `so_globs` 的顺序，在 `site-packages/nvidia/*/lib` 里找**第一个**
# 命中的文件（同一 pattern 命中多个时取文件名最短的 —— 那才是 soname 本身，
# 形如 `libcudart.so.12`；`libcudart.so.12.9.3.13` 才是完整文件名）。
# `soname` 字段保留为**探测失败时的兜底标签**。
# ─────────────────────────────────────────────────────────────────────────────

LIBRARIES: List[dict] = [
    {
        "key": "libcudart",
        "library": "libcudart",
        "soname": "libcudart.so.13",
        "so_globs": ["libcudart.so.*"],
        "prefixes": ("cuda",),
        "headers": ["cuda_runtime_api.h"],
        "fallback": "cudaErrorUnknown",
        "fallback_type": "cudaError_t",
        "status_type": "cudaError_t",
    },
    {
        "key": "cublas",
        "library": "cublas",
        "soname": "libcublas.so.13",
        "so_globs": ["libcublas.so.*"],
        "prefixes": ("cublas",),
        "headers": ["cublas_api.h"],
        "fallback": "CUBLAS_STATUS_NOT_INITIALIZED",
        "fallback_type": "cublasStatus_t",
        "status_type": "cublasStatus_t",
    },
    {
        "key": "cublaslt",
        "library": "cublas",
        "soname": "libcublasLt.so.13",
        "so_globs": ["libcublasLt.so.*"],
        "prefixes": ("cublasLt",),
        "headers": ["cublasLt.h"],
        "fallback": "CUBLAS_STATUS_NOT_INITIALIZED",
        "fallback_type": "cublasStatus_t",
        "status_type": "cublasStatus_t",
    },
    {
        "key": "cudnn",
        "library": "cudnn",
        "soname": "libcudnn.so.9",
        # 顺序即优先级：主库在前（同名符号以**先到者**为准）
        "so_globs": ["libcudnn.so.*", "libcudnn_graph.so.*", "libcudnn_ops.so.*",
                     "libcudnn_cnn.so.*", "libcudnn_adv.so.*", "libcudnn_heuristic.so.*",
                     "libcudnn_engines_precompiled.so.*",
                     "libcudnn_engines_runtime_compiled.so.*",
                     "libcudnn_engines_tensor_ir.so.*"],
        "prefixes": ("cudnn",),
        "headers": ["cudnn.h", "cudnn_graph_v9.h", "cudnn_ops.h", "cudnn_cnn.h",
                    "cudnn_adv.h", "cudnn_backend.h"],
        "fallback": "CUDNN_STATUS_BAD_PARAM",
        "fallback_type": "cudnnStatus_t",
        "status_type": "cudnnStatus_t",
    },
    {
        "key": "cufft",
        "library": "cufft",
        "soname": "libcufft.so.12",
        "so_globs": ["libcufft.so.*"],
        "prefixes": ("cufft",),
        "headers": ["cufft.h"],
        "fallback": "CUFFT_INVALID_VALUE",
        "fallback_type": "cufftResult",
        "status_type": "cufftResult",
    },
    {
        "key": "curand",
        "library": "curand",
        "soname": "libcurand.so.10",
        "so_globs": ["libcurand.so.*"],
        "prefixes": ("curand",),
        "headers": ["curand.h"],
        "fallback": "CURAND_STATUS_INITIALIZATION_FAILED",
        "fallback_type": "curandStatus_t",
        "status_type": "curandStatus_t",
    },
    {
        "key": "cusparse",
        "library": "cusparse",
        "soname": "libcusparse.so.12",
        "so_globs": ["libcusparse.so.*"],
        "prefixes": ("cusparse",),
        "headers": ["cusparse.h"],
        "fallback": "CUSPARSE_STATUS_NOT_INITIALIZED",
        "fallback_type": "cusparseStatus_t",
        "status_type": "cusparseStatus_t",
    },
    {
        "key": "cusolver",
        "library": "cusolver",
        "soname": "libcusolver.so.12",
        "so_globs": ["libcusolver.so.*"],
        "prefixes": ("cusolver",),
        "headers": ["cusolverDn.h", "cusolverSp.h"],
        "fallback": "CUSOLVER_STATUS_NOT_INITIALIZED",
        "fallback_type": "cusolverStatus_t",
        "status_type": "cusolverStatus_t",
    },
    {
        "key": "nccl",
        "library": "nccl",
        "soname": "libnccl.so.2",
        "so_globs": ["libnccl.so.*"],
        "prefixes": ("nccl",),
        "headers": ["nccl.h"],
        "fallback": "ncclInvalidArgument",
        "fallback_type": "ncclResult_t",
        "status_type": "ncclResult_t",
    },
]

# 手写 trampoline（需要额外采集 grid/block 维度，生成器无法从签名里得到）
# 注意 `__cudaLaunchKernel` / `__cudaLaunchKernel_ptsz` 是 **CUDA 12+ 的内部发射入口**：
# nvcc 的 `<<<>>>` 展开成它们，PyTorch 的 libtorch_cuda.so 导入的正是
# `__cudaLaunchKernel@libcudart.so.13`（实测 readelf/nm）。只拦公开的
# `cudaLaunchKernel` 会漏掉全部自定义 kernel 的发射次数。
MANUAL_SYMBOLS = {"cudaLaunchKernel", "cudaLaunchKernelExC",
                  "__cudaLaunchKernel", "__cudaLaunchKernel_ptsz"}

# 参数级采集规则：函数名 -> [(参数名, 采集槽)]
#   "bytes" : 累加到字节槽（size / count 类）
#   "extra" : 累加到第二数值槽
#   "hist"  : 记入离散值直方图（枚举 / 维度类）
#
# ⚠️ **参数名必须与官方头文件逐字一致** —— 名字对不上时规则**静默失效**
#    （生成的 trampoline 里根本没有那句 OCG_HIST → 直方图永远是 null，
#     而调用计数照常有 → 看起来「采集成功」，只是少了这一项）。
#    实测踩过：cuDNN 的属性参数官方叫 `attributeName`，这里曾写成 `attr`
#    → 两条属性直方图规则**从未生效**。
#    → 改完记得**重新采集**（已入库的 JSON 里那一项是 null）。
CAPTURE_RULES: Dict[str, List[Tuple[str, str]]] = {
    "cudaMalloc": [("size", "bytes")],
    "cudaMallocManaged": [("size", "bytes")],
    "cudaMallocHost": [("size", "bytes")],
    "cudaHostAlloc": [("size", "bytes")],
    "cudaHostRegister": [("size", "bytes")],
    "cudaMemcpy": [("count", "bytes")],
    "cudaMemcpyAsync": [("count", "bytes")],
    "cudaMemcpyToSymbol": [("count", "bytes")],
    "cudaMemcpyFromSymbol": [("count", "bytes")],
    "cudaMemset": [("count", "bytes")],
    "cudaMemsetAsync": [("count", "bytes")],
    "cudnnBackendSetAttribute": [("attributeName", "hist")],
    "cudnnBackendGetAttribute": [("attributeName", "hist")],
}

# ─────────────────────────────────────────────────────────────────────────────
# 头文件解析
# ─────────────────────────────────────────────────────────────────────────────

_TYPE_KEYWORDS = {
    "void", "int", "char", "short", "long", "float", "double", "signed", "unsigned",
    "bool", "size_t", "ssize_t", "wchar_t", "bool_t",
}

_STRIP_KEYWORDS = (
    "extern", "static", "inline", "__inline__", "__inline", "__forceinline__",
    "__extension__", "__restrict", "__restrict__", "__cdecl", "__stdcall",
    "__cudart_builtin__", "noexcept", "_Nonnull", "_Nullable", "__nullable",
    "__nonnull", "__const", "__volatile__", "__used", "__unused",
)


def _remove_attribute_calls(text: str) -> str:
    """去掉 `__attribute__((...))`（括号配对必须正确，否则会留下孤立的 ')'）。"""
    out: List[str] = []
    i = 0
    n = len(text)
    marker = "__attribute__"
    while True:
        j = text.find(marker, i)
        if j < 0:
            out.append(text[i:])
            break
        out.append(text[i:j])
        k = j + len(marker)
        while k < n and text[k].isspace():
            k += 1
        if k < n and text[k] == "(":
            depth = 0
            m = k
            while m < n:
                if text[m] == "(":
                    depth += 1
                elif text[m] == ")":
                    depth -= 1
                    if depth == 0:
                        m += 1
                        break
                m += 1
            i = m
        else:
            out.append(marker)
            i = j + len(marker)
    return "".join(out)


def _remove_bracket_attributes(text: str) -> str:
    """去掉 C++ 标准属性 `[[deprecated]]` 等（成对方括号）。"""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        j = text.find("[[", i)
        if j < 0:
            out.append(text[i:])
            break
        out.append(text[i:j])
        depth = 0
        k = j
        while k < n:
            if text[k] == "[":
                depth += 1
            elif text[k] == "]":
                depth -= 1
                if depth == 0:
                    k += 1
                    break
            k += 1
        i = k
    return "".join(out)


def _strip_attributes(text: str) -> str:
    return _remove_bracket_attributes(_remove_attribute_calls(text))


def _clean_return_type(text: str) -> str:
    text = _strip_attributes(text)
    for kw in _STRIP_KEYWORDS:
        text = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(kw) + r"(?![A-Za-z0-9_])", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _fix_array_param(raw: str) -> Optional[Tuple[str, str]]:
    """把数组形参 `T name[N]` / `T name[]` 归一成 `T* name`（形参退化的真实类型）。

    返回 (退化后的类型, 名字)；无法安全归一时返回 None。
    """
    if not raw.endswith("]"):
        return None
    depth = 0
    open_idx = -1
    for i in range(len(raw) - 1, -1, -1):
        if raw[i] == "]":
            depth += 1
        elif raw[i] == "[":
            depth -= 1
            if depth == 0:
                open_idx = i
                break
    if open_idx < 0:
        return None
    inner = raw[open_idx + 1:-1].strip()
    if inner and not inner.isdigit():
        return None
    head = raw[:open_idx].strip()
    m = re.search(r"([A-Za-z_]\w*)$", head)
    if not m:
        return None
    name = m.group(1)
    ptype = head[: m.start(1)].strip()
    if not ptype:
        return None
    return ptype + "*", name


def _split_top_level(text: str, sep: str = ",") -> List[str]:
    parts, buf, depth = [], [], 0
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def strip_linkage_braces(text: str) -> str:
    """去掉 `extern "C" { ... }` 的花括号（保留块内声明）。

    CUDA 官方头文件把整个 API 声明包在 `extern "C" { ... }` 里；若不处理，
    花括号深度会让顶层分号切分失效。
    """
    out: List[str] = []
    i = 0
    while True:
        m = re.search(r'extern\s*"C(?:\+\+)?"\s*\{', text[i:])
        if not m:
            out.append(text[i:])
            break
        start = i + m.start()
        out.append(text[i:start])
        depth = 1
        j = i + m.end()
        while j < len(text) and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        out.append(text[i + m.end(): j - 1])
        i = j
    return "".join(out)


def iter_statements(text: str):
    """按顶层 `;` 切分预处理后的头文件文本。"""
    depth_paren = depth_brace = 0
    buf: List[str] = []
    for ch in text:
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
        if depth_paren == 0 and depth_brace == 0 and ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                yield stmt
            buf = []
        else:
            buf.append(ch)


class Param:
    __slots__ = ("type", "name")

    def __init__(self, type_: str, name: str):
        self.type = type_
        self.name = name


def parse_declaration(stmt: str) -> Optional[Tuple[str, str, List[Param]]]:
    """把一条预处理后的声明解析成 (返回类型, 函数名, 参数列表)。失败返回 None。"""
    if "template" in stmt or "operator" in stmt:
        return None
    if "{" in stmt or "}" in stmt:
        return None
    if "typedef" in stmt or "using " in stmt:
        return None
    stmt = _strip_attributes(stmt)
    open_idx = stmt.find("(")
    if open_idx < 0:
        return None
    close_idx = _matching_paren(stmt, open_idx)
    if close_idx < 0:
        return None
    # 函数名：紧邻 `(` 之前的标识符
    m = re.search(r"([A-Za-z_]\w*)\s*$", stmt[:open_idx])
    if not m:
        return None
    name = m.group(1)
    if name in _TYPE_KEYWORDS:
        return None
    ret = _clean_return_type(stmt[: m.start(1)])
    if not ret or "(" in ret or ")" in ret:
        return None
    # 按值返回的聚合 / 非平凡类型无法安全 trampoline（构造函数、非平凡拷贝）→ 跳过
    if re.search(r"\b(struct|class|union)\b", ret):
        return None
    raw_params = stmt[open_idx + 1 : close_idx]
    params: List[Param] = []
    if raw_params.strip() not in ("", "void"):
        for idx, raw in enumerate(_split_top_level(raw_params)):
            raw = raw.strip()
            if not raw or raw == "...":
                return None
            raw = _strip_attributes(raw)
            raw = re.sub(r"\s*=\s*[^,]*$", "", raw)          # 去掉默认实参
            raw = re.sub(r"\s+", " ", raw).strip()
            arr = _fix_array_param(raw)
            if arr is not None:
                ptype, pname = arr
            else:
                pm = re.search(r"([A-Za-z_]\w*)$", raw)
                if pm and pm.group(1) not in _TYPE_KEYWORDS:
                    ptype = raw[: pm.start(1)].strip()
                    pname = pm.group(1)
                else:
                    ptype = raw
                    pname = "a%d" % idx
            if not ptype:
                return None
            params.append(Param(ptype, pname))
    return ret, name, params


# ─────────────────────────────────────────────────────────────────────────────
# 外部工具
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(header: str, include_dirs: Sequence[str], defines: Sequence[str] = ()):
    """预处理一个头文件，返回 (文本, 还需要额外定义的宏)。

    **为什么要「自愈」**：CUDA 12 的 `cublas_api.h` 开头就是
    ``#error "This file should not be included without defining CUBLASAPI"``
    —— 它必须由 `cublas_v2.h` 先 `#define CUBLASAPI` 再包含。
    CUDA 13 的同名头文件没有这个限制。

    与其按 CUDA 大版本写死，不如**试一次、失败了就按报错信息补宏再来一次**
    —— 对任何「需要先定义某个宏」的头文件都通用。
    """
    text, err = _preprocess_once(header, include_dirs, defines)
    extra: List[str] = []
    for _ in range(4):
        if text is not None:
            return text, extra
        m = re.search(r"without defining\s+([A-Za-z_][A-Za-z0-9_]*)", err or "")
        if not m:
            break
        macro = m.group(1)
        if macro in extra:
            break
        extra.append(macro)
        text, err = _preprocess_once(header, include_dirs, list(defines) + extra)
    if text is None:
        raise RuntimeError("预处理 %s 失败:\n%s" % (header, (err or "")[:4000]))
    return text, extra


def _preprocess_once(header: str, include_dirs: Sequence[str], defines: Sequence[str]):
    """预处理一次。成功返回 (文本, "")，失败返回 (None, 报错文本)。"""
    with tempfile.TemporaryDirectory() as tmp:
        stub = os.path.join(tmp, "stub.cc")
        with open(stub, "w", encoding="utf-8") as fh:
            fh.write('#include "%s"\n' % header)
        cmd = ["g++", "-E", "-P", "-x", "c++"]
        for d in defines:
            # 必须定义成**空值**：`-DFOO` 会把 FOO 定义成 `1`，
            # 而 cublas_api.h 把 CUBLASAPI 当**装饰器**用
            # （`CUBLASAPI cublasStatus_t cublasCreate_v2(...)`）→ `1 cublasStatus_t` 语法错。
            cmd += ["-D%s=" % d]
        for d in include_dirs:
            cmd += ["-I", d]
        cmd += ["-o", os.path.join(tmp, "out.i"), stub]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return None, res.stderr
        with open(os.path.join(tmp, "out.i"), "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(), ""


def exported_symbols(so_path: str) -> set:
    """读取 .so 真实导出的动态符号（去掉 @@VER / @VER ���缀）。"""
    res = subprocess.run(["nm", "-D", "--defined-only", so_path], capture_output=True, text=True)
    out = set()
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] in ("T", "W", "i"):
            out.add(re.sub(r"@@?.*$", "", parts[2]))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 布局探测
#
# venv 里的 CUDA 库有两种布局（E7 实测）：
#   * **CUDA 13 布局**（PyTorch 2.14+cu130）：全部装在 `nvidia/cu13/lib`，
#     头文件在 `nvidia/cu13/include`；cuDNN 在 `nvidia/cudnn/`，NCCL 在 `nvidia/nccl/`。
#   * **CUDA 12 布局**（TensorFlow 2.22 / JAX cuda12 的 wheel）：**按组件分开**，
#     `nvidia/cuda_runtime/lib`、`nvidia/cublas/lib`、`nvidia/cufft/lib` ...
#
# 统一做法：**扫描 `site-packages/nvidia/*/lib` 与 `site-packages/nvidia/*/include`**，
# 按名字排序（保证可复现），再按各库的 `so_globs` / 头文件名命中。
# ─────────────────────────────────────────────────────────────────────────────

def discover_dirs(sp: str, leaf: str) -> List[str]:
    """列出 `site-packages/nvidia/*/<leaf>` 下**已存在**的目录（按名字排序）。"""
    root = os.path.join(sp, "nvidia")
    out: List[str] = []
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name, leaf)
        if os.path.isdir(d):
            out.append(d)
    return out


def resolve_sonames(lib: dict, lib_dirs: Sequence[str]) -> List[Tuple[str, str]]:
    """按 `so_globs` 顺序解析出 (soname, 绝对路径) 列表。

    * 同一 pattern 在多个目录命中 → 取**第一个**（目录名排序保证可复现）；
    * 同一目录内命中多个 → 取**文件名最短**的（那才是 soname 本身：
      `libcudart.so.12` 而不是 `libcudart.so.12.9.3.13`）。
    """
    found: List[Tuple[str, str]] = []
    for pat in lib["so_globs"]:
        for d in lib_dirs:
            hits = sorted(glob.glob(os.path.join(d, pat)))
            if hits:
                best = min(hits, key=lambda p: (len(os.path.basename(p)), p))
                found.append((os.path.basename(best), os.path.abspath(best)))
                break
    return found


def resolve_header_dirs(headers: Sequence[str], include_dirs: Sequence[str]) -> Dict[str, str]:
    """给每个头文件找出它所在的 include 目录（按候选顺序取第一个命中）。"""
    out: Dict[str, str] = {}
    for hdr in headers:
        for d in include_dirs:
            if os.path.isfile(os.path.join(d, hdr)):
                out[hdr] = d
                break
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 代码生成
# ─────────────────────────────────────────────────────────────────────────────

RUNTIME_HEAD = r"""
// ===== OpenCuda E3 调用图拦截器 · 运行时 =====
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <vector>
#include <dlfcn.h>
#include <unistd.h>
#include <csignal>

namespace opencuda {
namespace cg {

constexpr int kMaxSymbols = 4096;
constexpr int kHistSize = 64;

struct HistEntry { std::uint64_t value; std::uint64_t count; };

struct SymbolSlot {
    const char* name;
    const char* library;
    const char* soname;
    std::atomic<std::uint64_t> calls{0};
    std::atomic<std::uint64_t> bytes{0};
    std::atomic<std::uint64_t> extra{0};
    std::atomic<bool> resolved{false};
    std::atomic<int> hist_len{0};
    std::atomic<std::int64_t> last_ret{0};
    std::atomic<std::uint64_t> fails{0};
    HistEntry hist[kHistSize];
};

SymbolSlot g_slots[kMaxSymbols];
int g_slot_count = 0;
std::mutex g_hist_mutex;
std::mutex g_path_mutex;
std::string g_resolved_path[kMaxSymbols];

// 最近调用环形缓冲：崩溃时用来定位「最后调到哪个符号」
constexpr int kRingSize = 128;
std::atomic<int> g_ring_pos{0};
std::atomic<int> g_ring_count{0};
int g_ring[kRingSize];

void RingPush(int idx) {
    int pos = g_ring_pos.fetch_add(1, std::memory_order_relaxed) % kRingSize;
    g_ring[pos] = idx;
    int c = g_ring_count.load(std::memory_order_relaxed);
    if (c < kRingSize) g_ring_count.store(c + 1, std::memory_order_relaxed);
}

void InitSlot(int idx, const char* name, const char* library, const char* soname) {
    g_slots[idx].name = name;
    g_slots[idx].library = library;
    g_slots[idx].soname = soname;
}

void RecordResolved(int idx, void* addr) {
    g_slots[idx].resolved.store(addr != nullptr, std::memory_order_relaxed);
    if (!addr) return;
    Dl_info info;
    if (dladdr(addr, &info) && info.dli_fname) {
        std::lock_guard<std::mutex> g(g_path_mutex);
        if (g_resolved_path[idx].empty()) g_resolved_path[idx] = info.dli_fname;
    }
}

void AddHist(int idx, std::uint64_t value) {
    std::lock_guard<std::mutex> g(g_hist_mutex);
    SymbolSlot& s = g_slots[idx];
    int n = s.hist_len.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i) {
        if (s.hist[i].value == value) { s.hist[i].count++; return; }
    }
    if (n < kHistSize) {
        s.hist[n].value = value;
        s.hist[n].count = 1;
        s.hist_len.store(n + 1, std::memory_order_relaxed);
    }
}

std::string JsonEscape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); out += b; }
                else out += c;
        }
    }
    return out;
}

std::string NowIso() {
    std::time_t t = std::time(nullptr);
    std::tm tmv{};
    gmtime_r(&t, &tmv);
    char buf[64];
    strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tmv);
    return std::string(buf);
}

// 写出一份快照
extern "C" int opencuda_callgraph_dump(const char* path) {
    if (!path || !*path) return 1;
    std::lock_guard<std::mutex> g(g_hist_mutex);
    FILE* f = fopen(path, "w");
    if (!f) return 2;
    fprintf(f, "{\n");
    fprintf(f, "  \"schema\": \"opencuda.callgraph.interposer/1\",\n");
    fprintf(f, "  \"generated_at\": \"%s\",\n", NowIso().c_str());
    fprintf(f, "  \"pid\": %d,\n", (int)getpid());
    fprintf(f, "  \"symbols\": [\n");
    bool first = true;
    for (int i = 0; i < g_slot_count; ++i) {
        SymbolSlot& s = g_slots[i];
        if (!first) fprintf(f, ",\n");
        first = false;
        fprintf(f, "    {\"library\": \"%s\", \"soname\": \"%s\", \"symbol\": \"%s\", "
                   "\"calls\": %llu, \"bytes\": %llu, \"extra\": %llu, \"fails\": %llu, "
                   "\"last_ret\": %lld, \"resolved\": %s",
                JsonEscape(s.library).c_str(), JsonEscape(s.soname).c_str(),
                JsonEscape(s.name).c_str(),
                (unsigned long long)s.calls.load(), (unsigned long long)s.bytes.load(),
                (unsigned long long)s.extra.load(),
                (unsigned long long)s.fails.load(),
                (long long)s.last_ret.load(),
                s.resolved.load() ? "true" : "false");
        std::string pathv;
        { std::lock_guard<std::mutex> gp(g_path_mutex); pathv = g_resolved_path[i]; }
        fprintf(f, ", \"resolved_path\": \"%s\"", JsonEscape(pathv).c_str());
        int n = s.hist_len.load(std::memory_order_relaxed);
        if (n > 0) {
            fprintf(f, ", \"hist\": {");
            for (int j = 0; j < n; ++j) {
                if (j) fprintf(f, ", ");
                fprintf(f, "\"%llu\": %llu", (unsigned long long)s.hist[j].value,
                        (unsigned long long)s.hist[j].count);
            }
            fprintf(f, "}");
        }
        fprintf(f, "}");
    }
    fprintf(f, "\n  ]\n}\n");
    fclose(f);
    return 0;
}

// 清零所有计数器（用于把「测量区间」与「模型加载 / 预热」分开）
extern "C" void opencuda_callgraph_reset() {
    for (int i = 0; i < g_slot_count; ++i) {
        g_slots[i].calls.store(0);
        g_slots[i].bytes.store(0);
        g_slots[i].extra.store(0);
        std::lock_guard<std::mutex> g(g_hist_mutex);
        g_slots[i].hist_len.store(0);
    }
}

extern "C" int opencuda_callgraph_symbol_count() { return g_slot_count; }

// ── 按库解析真实实现 ─────────────────────────────────────────────────────
// 为什么不用 RTLD_NEXT：
//   PyTorch 的 libtorch_global_deps.so 只把 **libcudart** 拉进**全局**作用域；
//   cuBLAS / cuDNN / cuFFT … 只是 libtorch_cuda.so 的**局部**依赖，
//   RTLD_NEXT 在全局作用域里找不到它们 → dlsym 返回 NULL。
//   （这正是 AGENTS.md §5.3 点名的「RTLD_NEXT 语义陷阱」。）
// 做法与转发层一致：**按绝对路径 dlopen**（dlopen 按 inode 去重，
//   拿到的还是 PyTorch 正在用的那一份实例，句柄/状态共享），再 dlsym。
__OCG_RESOLVE_INLIB__

extern "C" void opencuda_callgraph_crash_handler(int sig) {
    const char* p = getenv("OPENCUDA_CALLGRAPH_CRASH_OUT");
    if (p && *p) {
        FILE* f = fopen(p, "w");
        if (f) {
            fprintf(f, "# crash signal=%d\n", sig);
            int n = g_ring_count.load(std::memory_order_relaxed);
            if (n > kRingSize) n = kRingSize;
            int start = g_ring_pos.load(std::memory_order_relaxed) - n;
            if (start < 0) start += kRingSize;
            fprintf(f, "# last %d symbols (oldest -> newest)\n", n);
            for (int k = 0; k < n; ++k) {
                int idx = g_ring[(start + k) % kRingSize];
                if (idx >= 0 && idx < g_slot_count) {
                    fprintf(f, "%s\t%s\tcalls=%llu\tlast_ret=%lld\n",
                            g_slots[idx].library, g_slots[idx].name,
                            (unsigned long long)g_slots[idx].calls.load(),
                            (long long)g_slots[idx].last_ret.load());
                }
            }
            fclose(f);
        }
    }
    signal(sig, SIG_DFL);
    raise(sig);
}

// 崩溃取证：被 SIGSEGV/SIGBUS/SIGABRT 打断时，把「最后调到的符号」与计数写出来
extern "C" void opencuda_callgraph_install_crash_handler() {
    const char* p = getenv("OPENCUDA_CALLGRAPH_CRASH_OUT");
    if (!p || !*p) return;
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = opencuda_callgraph_crash_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESETHAND;
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    sigaction(SIGABRT, &sa, nullptr);
    sigaction(SIGFPE, &sa, nullptr);
}

__attribute__((destructor)) void opencuda_callgraph_at_exit() {
    const char* p = getenv("OPENCUDA_CALLGRAPH_OUT");
    if (p && *p) opencuda_callgraph_dump(p);
}

}  // namespace cg
}  // namespace opencuda

#define OCG_IDX(n) (n)
#define OCG_HIT(idx, nm) \
    do { \
        (::opencuda::cg::g_slots[idx].calls.fetch_add(1, std::memory_order_relaxed)); \
        (::opencuda::cg::RingPush(idx)); \
    } while (0)
#define OCG_BYTES(idx, v) \
    (::opencuda::cg::g_slots[idx].bytes.fetch_add((std::uint64_t)(v), std::memory_order_relaxed))
#define OCG_EXTRA(idx, v) \
    (::opencuda::cg::g_slots[idx].extra.fetch_add((std::uint64_t)(v), std::memory_order_relaxed))
#define OCG_HIST(idx, v) (::opencuda::cg::AddHist(idx, (std::uint64_t)(v)))
#define OCG_RESOLVED(idx, addr) (::opencuda::cg::RecordResolved(idx, (void*)(addr)))
#define OCG_RET(idx, v) \
    (::opencuda::cg::g_slots[idx].last_ret.store((std::int64_t)(v), std::memory_order_relaxed))
#define OCG_FAIL(idx) \
    (::opencuda::cg::g_slots[idx].fails.fetch_add(1, std::memory_order_relaxed))
"""


# ─────────────────────────────────────────────────────────────────────────────
# dlsym 拦截（**可选**，只在 `--intercept-dlsym` 时拼进去）
#
# 为什么需要它（E7 实测）：
#   XLA / StreamExecutor **不把 CUDA 库写进 NEEDED**，而是在运行时
#   `dlopen("libcuda.so.1")` + `dlsym(handle, "cuXxx")` 取入口。
#   LD_PRELOAD 的 trampoline 只在**动态链接器**解析符号时生效 ——
#   显式 `dlsym(handle, ...)` 拿到的是**库自己那份**，绕过了我们。
#   实测：不开这个开关时，JAX 的调用图里 **2167 个符号只命中 1 个**。
#
# 做法：拦截 `dlsym`，若请求的名字是我们**已经**拦下的 CUDA 符号，
#       就返回**我们的 trampoline**（它再按调用方给的 handle 取真实实现）。
#
# 风险与边界：
#   * 只对**我们表里有的名字**生效 → 不影响其它 dlsym；
#   * 我们自己的解析走真 dlsym（`g_in_resolver` 守卫）→ 不会递归；
#   * 真 dlsym 用 `dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5")` 取 ——
#     不能用 dlsym 取 dlsym（会递归）。
# ─────────────────────────────────────────────────────────────────────────────
DLSYM_INTERCEPT_HEAD = r"""
// ===== dlsym 拦截（XLA / StreamExecutor 走 dlopen+dlsym 取 CUDA 入口）=====
namespace opencuda {
namespace cg {

struct OcgSymEntry { const char* name; void* addr; };
extern OcgSymEntry g_ocg_symtab[];
extern int g_ocg_symtab_count;
// 调用方 dlsym 时给的 handle（与 g_ocg_symtab 平行）——
// 用它取「真实实现」，**不做 dlopen**（见 ResolveByHandle 的注释）。
extern void* g_ocg_handles[];
// handle 的「版本号」：同一个符号名可能被**不同的库**各 dlsym 一次
// （实测：libcudnn.so.9 与 libcudnn_graph.so.9 都有 cudnnGetVersion，
//   签名可能不同 —— 用错库的符号会当场段错误）。
// → trampoline 发现版本号变了就**按新的 handle 重新解析**。
extern int g_ocg_handle_gen[];

typedef void* (*ocg_dlsym_fn)(void*, const char*);
ocg_dlsym_fn g_real_dlsym = nullptr;

// 调试开关：OPENCUDA_CALLGRAPH_DEBUG=1 → 把「dlsym 被重定向」与「取真实实现」
// 的过程打到 stderr（排查崩溃时用）
inline bool OcgDebug() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("OPENCUDA_CALLGRAPH_DEBUG");
        v = (e && e[0] == '1') ? 1 : 0;
    }
    return v == 1;
}

// 取真实实现：
//   1. **优先用调用方 dlsym 时给的 handle** → `dlsym(handle, name)`，
//      拿到的是**调用方本来要的那个库里的那个符号**，一个字节都不用猜；
//      而且**不触发 dlopen** → 不会在「目标库自己的构造函数里」重入加载器
//      （实测：不这样就会在 cuDNN 的 init 里段错误）；
//   2. 拿不到（调用方用 RTLD_DEFAULT / 符号不存在）→ 退回按绝对路径 dlopen。
void* ResolveByHandle(int idx, const char* so_path, const char* name) {
    void* h = g_ocg_handles[idx];
    if (h && g_real_dlsym) {
        g_in_resolver = true;
        void* p = g_real_dlsym(h, name);
        g_in_resolver = false;
        if (OcgDebug()) {
            fprintf(stderr, "[ocg] resolve[%d] %s via handle=%p -> %p\n",
                    idx, name, h, p);
        }
        if (p) return p;
    }
    if (OcgDebug()) {
        fprintf(stderr, "[ocg] resolve[%d] %s via dlopen(%s)\n", idx, name, so_path);
    }
    return ResolveInLib(so_path, name);
}

}  // namespace cg
}  // namespace opencuda

extern "C" void* dlsym(void* handle, const char* name) noexcept {
    if (!::opencuda::cg::g_real_dlsym) {
        ::opencuda::cg::g_real_dlsym = reinterpret_cast<::opencuda::cg::ocg_dlsym_fn>(
            dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5"));
    }
    if (name && !::opencuda::cg::g_in_resolver) {
        for (int i = 0; i < ::opencuda::cg::g_ocg_symtab_count; ++i) {
            if (std::strcmp(::opencuda::cg::g_ocg_symtab[i].name, name) == 0) {
                // 地址为空（理论上不会 —— 符号表是常量初始化的）就退回真 dlsym，
                // 绝不能把 nullptr 交给调用方（会当场段错误）。
                if (::opencuda::cg::g_ocg_symtab[i].addr) {
                    // 记住调用方的 handle —— trampoline 用它取真实实现（不 dlopen）
                    ::opencuda::cg::g_ocg_handles[i] = handle;
                    ::opencuda::cg::g_ocg_handle_gen[i]++;
                    if (::opencuda::cg::OcgDebug()) {
                        fprintf(stderr, "[ocg] dlsym(%p, %s) -> redirect trampoline %p\n",
                                handle, name, ::opencuda::cg::g_ocg_symtab[i].addr);
                    }
                    return ::opencuda::cg::g_ocg_symtab[i].addr;
                }
                break;
            }
        }
    }
    if (!::opencuda::cg::g_real_dlsym) return nullptr;
    return ::opencuda::cg::g_real_dlsym(handle, name);
}
"""


# ─────────────────────────────────────────────────────────────────────────────
# ResolveInLib 的两种形态
#
# 默认（不开 dlsym 拦截）：**原样** —— 一个字节都不改，保持既有基线。
# 开 dlsym 拦截时：加 `g_in_resolver` 守卫 —— 本函数自己也要调 dlsym，
#   若 dlsym 被我们拦了，这里必须走**真** dlsym，否则无限递归；
#   并且用 RTLD_NOLOAD 先拿「已经加载」的实例 → 不会在目标库自己的
#   构造函数里重入加载器。
# ─────────────────────────────────────────────────────────────────────────────
RESOLVE_INLIB_PLAIN = r"""void* ResolveInLib(const char* so_path, const char* name) {
    static std::mutex m;
    std::lock_guard<std::mutex> g(m);
    void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (h) {
        void* p = dlsym(h, name);
        if (p) return p;
    }
    return dlsym(RTLD_NEXT, name);
}"""

RESOLVE_INLIB_GUARDED = r"""thread_local bool g_in_resolver = false;

void* ResolveInLib(const char* so_path, const char* name) {
    static std::mutex m;
    std::lock_guard<std::mutex> g(m);
    // **先用 RTLD_NOLOAD 拿「已经加载」的实例**（不触发它的初始化）。
    //   否则会出事：XLA 先 dlsym("cudnnGetVersion") → 我们 dlopen(cudnn_graph)
    //   → 触发 cuDNN 自己的构造函数 → cuDNN 构造时又 dlsym("cudnnXXX")
    //   → 回到我们 → **重入 dlopen**（还在加载中）→ 段错误。
    void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
    if (!h) {
        h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    }
    if (h) {
        g_in_resolver = true;
        void* p = dlsym(h, name);
        g_in_resolver = false;
        if (p) return p;
    }
    g_in_resolver = true;
    void* p = dlsym(RTLD_NEXT, name);
    g_in_resolver = false;
    return p;
}"""


# dlsym 拦截时**不重定向**的符号（走正常链接器路径时仍然被拦截）。
#
# 为什么：同一个符号名在**不同的库**里签名可能不同。调用方按它 dlsym 到的
# 那个库的签名来调用，而我们的 trampoline 用的是**头文件里那一份**签名 ——
# 用错签名就会当场段错误（往野指针写）。
#
# 实测踩到：`cudnnGetVersion` 在 `libcudnn.so.9`（v9：`cudnnStatus_t(size_t*)`）
# 与 `libcudnn_graph.so.9`（旧版：`size_t()`）里都有 → 崩溃。
DLSYM_NO_REDIRECT = {
    "cudnnGetVersion",
    "cudnnGetProperty",
}


# 手写符号的签名（用于 dlsym 拦截的符号表 —— `&cudaLaunchKernel` 会因为
# 头文件里的 C++ 重载而歧义，必须给出具体类型）
MANUAL_SIGNATURES: Dict[str, Tuple[str, str]] = {
    "cudaLaunchKernel":
        ("cudaError_t", "const void*, dim3, dim3, void**, size_t, cudaStream_t"),
    "cudaLaunchKernelExC":
        ("cudaError_t", "const cudaLaunchConfig_t*, const void*, void**"),
    "__cudaLaunchKernel":
        ("cudaError_t", "cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t"),
    "__cudaLaunchKernel_ptsz":
        ("cudaError_t", "cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t"),
}


def build_wrapper(idx: int, ret: str, name: str, params: List[Param],
                  library: str, soname: str, fallback: str,
                  status_type: str = "", so_path: str = "",
                  use_handle: bool = False) -> str:
    arg_types = ", ".join(p.type for p in params)
    arg_names = ", ".join(p.name for p in params)
    sig = ", ".join("%s %s" % (p.type, p.name) for p in params)

    # 返回值兜底：指针类必须给 nullptr（把整数强转成指针再解引用 = 段错误）
    is_pointer = "*" in ret
    is_void = ret == "void"
    if is_pointer:
        fb = "nullptr"
    elif is_void:
        fb = ""
    else:
        fb = "(%s)(%s)" % (ret, fallback)

    lines = []
    lines.append("extern \"C\" %s %s(%s) {" % (ret, name, sig))
    lines.append("    typedef %s (*ocg_fn_t)(%s);" % (ret, arg_types))
    lines.append("    static ocg_fn_t real = nullptr;")
    if use_handle:
        # 同一个符号名可能被**不同的库**各 dlsym 一次（实测 cuDNN / cuDNN_graph
        # 都有 cudnnGetVersion，签名可能不同）→ handle 的「版本号」变了就重新解析，
        # 否则会用错库的符号 → 当场段错误。
        lines.append("    static int last_gen = -1;")
        lines.append("    int gen = ::opencuda::cg::g_ocg_handle_gen[%d];" % idx)
        lines.append("    if (real == nullptr || gen != last_gen) {")
        lines.append("        real = reinterpret_cast<ocg_fn_t>("
                     "::opencuda::cg::ResolveByHandle(%d, \"%s\", \"%s\"));"
                     % (idx, so_path, name))
        lines.append("        last_gen = gen;")
    else:
        lines.append("    if (real == nullptr) {")
        lines.append("        real = reinterpret_cast<ocg_fn_t>("
                     "::opencuda::cg::ResolveInLib(\"%s\", \"%s\"));" % (so_path, name))
    lines.append("        OCG_RESOLVED(%d, real);" % idx)
    lines.append("    }")
    lines.append("    OCG_HIT(%d, \"%s\");" % (idx, name))

    for pname, slot in CAPTURE_RULES.get(name, []):
        if pname not in [p.name for p in params]:
            continue
        if slot == "bytes":
            lines.append("    OCG_BYTES(%d, %s);" % (idx, pname))
        elif slot == "extra":
            lines.append("    OCG_EXTRA(%d, %s);" % (idx, pname))
        elif slot == "hist":
            lines.append("    OCG_HIST(%d, (std::uint64_t)(%s));" % (idx, pname))

    if is_void:
        lines.append("    if (real == nullptr) return;")
        lines.append("    real(%s);" % arg_names)
    else:
        lines.append("    if (real == nullptr) { OCG_RET(%d, (%s)(%s)); return (%s)(%s); }"
                     % (idx, ret, fallback, ret, fallback))
        lines.append("    auto ocg_rv = real(%s);" % arg_names)
        lines.append("    OCG_RET(%d, ocg_rv);" % idx)
        if status_type and ret == status_type:
            # 状态码类：0 = 成功，非 0 记一次错误返回（用于差分测试的错误路径覆盖）
            lines.append("    if (ocg_rv != (%s)0) OCG_FAIL(%d);" % (ret, idx))
        lines.append("    return ocg_rv;")
    lines.append("}")
    return "\n".join(lines)


MANUAL_CUDA_LAUNCH_KERNEL = r"""
// 手写 trampoline：cudaLaunchKernel 需要额外采集 grid / block 维度
extern "C" cudaError_t cudaLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim,
                                         void** args, size_t sharedMem, cudaStream_t stream) {
    typedef cudaError_t (*ocg_fn_t)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
    static ocg_fn_t real = nullptr;
    if (real == nullptr) {
        real = reinterpret_cast<ocg_fn_t>(::opencuda::cg::ResolveInLib("__OCG_CUDART_PATH__", "cudaLaunchKernel"));
        OCG_RESOLVED(__OCG_IDX_cudaLaunchKernel__, real);
    }
    OCG_HIT(__OCG_IDX_cudaLaunchKernel__, "cudaLaunchKernel");
    OCG_BYTES(__OCG_IDX_cudaLaunchKernel__,
              (std::uint64_t)gridDim.x * gridDim.y * gridDim.z);
    OCG_EXTRA(__OCG_IDX_cudaLaunchKernel__,
              (std::uint64_t)blockDim.x * blockDim.y * blockDim.z);
    OCG_HIST(__OCG_IDX_cudaLaunchKernel__,
             (std::uint64_t)gridDim.x * gridDim.y * gridDim.z);
    if (real == nullptr) { OCG_RET(__OCG_IDX_cudaLaunchKernel__, cudaErrorUnknown); return (cudaError_t)(cudaErrorUnknown); }
    auto ocg_rv = real(func, gridDim, blockDim, args, sharedMem, stream);
    OCG_RET(__OCG_IDX_cudaLaunchKernel__, ocg_rv);
    return ocg_rv;
}

extern "C" cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* config, const void* func,
                                            void** args) {
    typedef cudaError_t (*ocg_fn_t)(const cudaLaunchConfig_t*, const void*, void**);
    static ocg_fn_t real = nullptr;
    if (real == nullptr) {
        real = reinterpret_cast<ocg_fn_t>(::opencuda::cg::ResolveInLib("__OCG_CUDART_PATH__", "cudaLaunchKernelExC"));
        OCG_RESOLVED(__OCG_IDX_cudaLaunchKernelExC__, real);
    }
    OCG_HIT(__OCG_IDX_cudaLaunchKernelExC__, "cudaLaunchKernelExC");
    if (real == nullptr) { OCG_RET(__OCG_IDX_cudaLaunchKernelExC__, cudaErrorUnknown); return (cudaError_t)(cudaErrorUnknown); }
    auto ocg_rv = real(config, func, args);
    OCG_RET(__OCG_IDX_cudaLaunchKernelExC__, ocg_rv);
    return ocg_rv;
}

// CUDA 12+ 的内部 kernel 发射入口（nvcc `<<<>>>` 展开的目标）
extern "C" cudaError_t __cudaLaunchKernel(cudaKernel_t kernel, dim3 gridDim, dim3 blockDim,
                                          void** args, size_t sharedMem, cudaStream_t stream) {
    typedef cudaError_t (*ocg_fn_t)(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t);
    static ocg_fn_t real = nullptr;
    if (real == nullptr) {
        real = reinterpret_cast<ocg_fn_t>(::opencuda::cg::ResolveInLib("__OCG_CUDART_PATH__", "__cudaLaunchKernel"));
        OCG_RESOLVED(__OCG_IDX___cudaLaunchKernel__, real);
    }
    OCG_HIT(__OCG_IDX___cudaLaunchKernel__, "__cudaLaunchKernel");
    OCG_BYTES(__OCG_IDX___cudaLaunchKernel__,
              (std::uint64_t)gridDim.x * gridDim.y * gridDim.z);
    OCG_EXTRA(__OCG_IDX___cudaLaunchKernel__,
              (std::uint64_t)blockDim.x * blockDim.y * blockDim.z);
    OCG_HIST(__OCG_IDX___cudaLaunchKernel__,
             (std::uint64_t)gridDim.x * gridDim.y * gridDim.z);
    if (real == nullptr) { OCG_RET(__OCG_IDX___cudaLaunchKernel__, cudaErrorUnknown); return (cudaError_t)(cudaErrorUnknown); }
    auto ocg_rv = real(kernel, gridDim, blockDim, args, sharedMem, stream);
    OCG_RET(__OCG_IDX___cudaLaunchKernel__, ocg_rv);
    return ocg_rv;
}

extern "C" cudaError_t __cudaLaunchKernel_ptsz(cudaKernel_t kernel, dim3 gridDim, dim3 blockDim,
                                               void** args, size_t sharedMem, cudaStream_t stream) {
    typedef cudaError_t (*ocg_fn_t)(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t);
    static ocg_fn_t real = nullptr;
    if (real == nullptr) {
        real = reinterpret_cast<ocg_fn_t>(::opencuda::cg::ResolveInLib("__OCG_CUDART_PATH__", "__cudaLaunchKernel_ptsz"));
        OCG_RESOLVED(__OCG_IDX___cudaLaunchKernel_ptsz__, real);
    }
    OCG_HIT(__OCG_IDX___cudaLaunchKernel_ptsz__, "__cudaLaunchKernel_ptsz");
    OCG_BYTES(__OCG_IDX___cudaLaunchKernel_ptsz__,
              (std::uint64_t)gridDim.x * gridDim.y * gridDim.z);
    OCG_EXTRA(__OCG_IDX___cudaLaunchKernel_ptsz__,
              (std::uint64_t)blockDim.x * blockDim.y * blockDim.z);
    if (real == nullptr) { OCG_RET(__OCG_IDX___cudaLaunchKernel_ptsz__, cudaErrorUnknown); return (cudaError_t)(cudaErrorUnknown); }
    auto ocg_rv = real(kernel, gridDim, blockDim, args, sharedMem, stream);
    OCG_RET(__OCG_IDX___cudaLaunchKernel_ptsz__, ocg_rv);
    return ocg_rv;
}
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 OpenCuda E3 的 LD_PRELOAD 拦截器")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--site-packages", default=os.environ.get("OPENCUDA_SITE_PACKAGES"),
                    help="目标 venv 的 site-packages（默认取**当前解释器**的；"
                         "collect.sh 传入被测 venv 的那个）")
    ap.add_argument("--cuda-include", default=os.environ.get(
        "OPENCUDA_CUDA_INCLUDE", "/usr/local/cuda-13.0/targets/x86_64-linux/include"),
        help="系统 CUDA 的 include 目录（**兜底**，venv 自带的头文件优先）")
    ap.add_argument("--no-system-cuda", action="store_true",
                    help="完全不引入系统 CUDA 的头文件 —— venv 自带的是 CUDA 12 时**必须**加，"
                         "否则 CUDA 13 与 CUDA 12 的头文件会混在一起")
    ap.add_argument("--intercept-dlsym", action="store_true",
                    help="**额外**拦截 dlsym：把「框架用 dlopen+dlsym 取 CUDA 入口」"
                         "（XLA / StreamExecutor 就是这么干的）的调用也统计进来。"
                         "PyTorch 走的是 NEEDED 链接路径，不需要这个开关。")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    if args.no_system_cuda:
        args.cuda_include = ""
    if not args.site_packages:
        # 默认 = 当前解释器的 site-packages（collect.sh 用被测 venv 的 python 跑本脚本）
        import site
        import sysconfig
        cands = []
        try:
            cands = list(site.getsitepackages())
        except Exception:                                  # noqa: BLE001
            pass
        purelib = sysconfig.get_paths().get("purelib")
        if purelib:
            cands.append(purelib)
        args.site_packages = next((c for c in cands if os.path.isdir(c)),
                                  cands[0] if cands else "")
    sp = os.path.abspath(args.site_packages)

    # ── 布局探测（CUDA 13 的 nvidia/cu13 布局 vs CUDA 12 的按组件布局）──────
    venv_include_dirs = discover_dirs(sp, "include")
    venv_lib_dirs = discover_dirs(sp, "lib")
    if not venv_include_dirs and not venv_lib_dirs:
        print("[gen_interposer] 警告: %s 下没有 nvidia/* 目录 —— "
              "只能退回系统 CUDA（%s）" % (sp, args.cuda_include), file=sys.stderr)

    # venv 的 include 目录**优先**，系统 CUDA 目录放最后（兜底）
    all_include_dirs: List[str] = list(venv_include_dirs)
    if args.cuda_include and os.path.isdir(args.cuda_include) \
            and args.cuda_include not in all_include_dirs:
        all_include_dirs.append(args.cuda_include)

    symbols: List[dict] = []          # {name, ret, params, library, soname, fallback, fallback_type}
    seen = set()
    skipped: List[dict] = []
    detected: Dict[str, List[str]] = {}    # library key → 实际命中的 soname 列表
    required_defines: List[str] = []      # 头文件要求先定义的宏（如 CUBLASAPI）

    for lib in LIBRARIES:
        # 该库族的所有 .so（cuDNN 一个「库」由多个 .so 组成）
        exported: Dict[str, str] = {}      # 符号 → 提供它的 soname
        so_paths: Dict[str, str] = {}      # soname → 绝对路径
        sos = resolve_sonames(lib, venv_lib_dirs)
        if not sos:
            # venv 里没有 → 退回系统 CUDA 的库目录（老布局：/usr/local/cuda/lib64）
            sys_lib_dirs = []
            if args.cuda_include:
                sys_lib_dirs = [os.path.normpath(
                    os.path.join(args.cuda_include, "..", "..", "..", "lib64"))]
            sos = resolve_sonames(lib, [d for d in sys_lib_dirs if os.path.isdir(d)])
        for so_name, so_path in sos:
            so_paths[so_name] = so_path
            for sym in exported_symbols(so_path):
                exported.setdefault(sym, so_name)
        if not exported:
            skipped.append({"library": lib["key"],
                            "reason": "目标 .so 不存在（探测 %s 无果）"
                                      % ", ".join(lib["so_globs"])})
            continue
        detected[lib["key"]] = [s for s, _ in sos]
        primary_soname = sos[0][0]

        # 该库的头文件各自可能在不同目录（cuDNN 在 nvidia/cudnn，其余在 nvidia/cu13 …）
        header_dirs = resolve_header_dirs(lib["headers"], all_include_dirs)
        # 预处理用**全部** include 目录 —— 头文件之间会互相 include
        # （例：cublas_api.h 要 driver_types.h，那在 cuda_runtime 的目录里）。
        # 顺序 = venv 优先、系统 CUDA 兜底（与编译时的 -I 顺序一致）。
        lib_includes = list(all_include_dirs)
        for header in lib["headers"]:
            hdr_dir = header_dirs.get(header)
            if hdr_dir is None:
                skipped.append({"library": lib["key"],
                                "reason": "头文件缺失: %s（探测过的 include 目录: %s）"
                                          % (header, ", ".join(all_include_dirs))})
                continue
            text, extra_defines = preprocess(header, lib_includes)
            for d in extra_defines:
                if d not in required_defines:
                    required_defines.append(d)
            text = strip_linkage_braces(text)
            for stmt in iter_statements(text):
                parsed = parse_declaration(stmt)
                if not parsed:
                    continue
                ret, name, params = parsed
                if not any(name.startswith(p) for p in lib["prefixes"]):
                    continue
                if name in seen:
                    continue
                if name in MANUAL_SYMBOLS:
                    continue
                if name not in exported:
                    skipped.append({"library": lib["key"], "symbol": name,
                                    "reason": "未在 %s 导出（跳过）" % primary_soname})
                    continue
                seen.add(name)
                symbols.append({
                    "name": name, "ret": ret, "params": params,
                    "library": lib["library"], "soname": exported[name],
                    "so_path": so_paths.get(exported[name], ""),
                    "fallback": lib["fallback"], "fallback_type": lib["fallback_type"],
                    "status_type": lib.get("status_type", ""),
                    "key": lib["key"],
                })

    # 手写符号：签名固定，但同样需要进入计数表
    cudart_soname = (detected.get("libcudart") or ["libcudart.so.13"])[0]
    manual_defs = {
        "cudaLaunchKernel": ("cudaError_t", "libcudart", cudart_soname, "cudaErrorUnknown"),
        "cudaLaunchKernelExC": ("cudaError_t", "libcudart", cudart_soname, "cudaErrorUnknown"),
        "__cudaLaunchKernel": ("cudaError_t", "libcudart", cudart_soname, "cudaErrorUnknown"),
        "__cudaLaunchKernel_ptsz": ("cudaError_t", "libcudart", cudart_soname, "cudaErrorUnknown"),
    }
    for name, (ret, library, soname, fallback) in manual_defs.items():
        if name in seen:
            continue
        seen.add(name)
        symbols.append({"name": name, "ret": ret, "params": None, "library": library,
                        "soname": soname, "fallback": fallback, "fallback_type": ret,
                        "key": "libcudart", "manual": True})

    # 排序：同库聚在一起，名字序稳定
    symbols.sort(key=lambda s: (s["library"], s["soname"], s["name"]))
    index = {s["name"]: i for i, s in enumerate(symbols)}

    parts: List[str] = []
    parts.append("// Generated by tools/callgraph/gen_interposer.py — DO NOT EDIT BY HAND.\n")
    parts.append("// 拦截器只统计「调用次数 / 字节数 / 枚举直方图」，真实实现全部转发给官方库。\n")
    parts.append('#include <cuda_runtime_api.h>\n')
    parts.append('#include <cublas_api.h>\n')
    parts.append('#include <cublasLt.h>\n')
    parts.append('#include <cudnn.h>\n')
    parts.append('#include <cufft.h>\n')
    parts.append('#include <curand.h>\n')
    parts.append('#include <cusparse.h>\n')
    parts.append('#include <cusolverDn.h>\n')
    parts.append('#include <cusolverSp.h>\n')
    parts.append('#include <nccl.h>\n')
    parts.append(RUNTIME_HEAD.replace(
        "__OCG_RESOLVE_INLIB__",
        RESOLVE_INLIB_GUARDED if args.intercept_dlsym else RESOLVE_INLIB_PLAIN))
    if args.intercept_dlsym:
        # 前置声明：trampoline 要用 ResolveByHandle / g_ocg_handle_gen
        # （定义在文件末尾）
        parts.append("namespace opencuda { namespace cg { "
                     "void* ResolveByHandle(int, const char*, const char*); "
                     "extern int g_ocg_handle_gen[]; } }")

    parts.append("namespace opencuda { namespace cg {")
    parts.append("void RegisterSlots() {")
    parts.append("    g_slot_count = %d;" % len(symbols))
    for i, s in enumerate(symbols):
        parts.append('    InitSlot(%d, "%s", "%s", "%s");' % (i, s["name"], s["library"], s["soname"]))
    parts.append("}")
    parts.append("} }")
    parts.append("namespace opencuda { namespace cg {")
    parts.append("__attribute__((constructor)) void ocg_register() { RegisterSlots(); "
                 "opencuda_callgraph_install_crash_handler(); }")
    parts.append("} }")

    manual_txt = MANUAL_CUDA_LAUNCH_KERNEL
    for _m in ("cudaLaunchKernelExC", "cudaLaunchKernel",
               "__cudaLaunchKernel_ptsz", "__cudaLaunchKernel"):
        manual_txt = manual_txt.replace("__OCG_IDX_%s__" % _m, str(index.get(_m, 0)))
        if args.intercept_dlsym:
            manual_txt = manual_txt.replace(
                '::opencuda::cg::ResolveInLib("__OCG_CUDART_PATH__", "%s")' % _m,
                '::opencuda::cg::ResolveByHandle(%d, "__OCG_CUDART_PATH__", "%s")'
                % (index.get(_m, 0), _m))
    cudart_path = ""
    for s in symbols:
        if s["key"] == "libcudart" and s.get("so_path"):
            cudart_path = s["so_path"]
            break
    if not cudart_path:
        for so_name, so_path in resolve_sonames(LIBRARIES[0], venv_lib_dirs):
            cudart_path = so_path
            break
    manual_txt = manual_txt.replace("__OCG_CUDART_PATH__", cudart_path)
    parts.append(manual_txt)

    for i, s in enumerate(symbols):
        if s.get("manual"):
            continue
        parts.append(build_wrapper(i, s["ret"], s["name"], s["params"], s["library"],
                                   s["soname"], s["fallback"], s.get("status_type", ""),
                                   s.get("so_path", ""), args.intercept_dlsym))

    parts.append("extern \"C\" void opencuda_callgraph_register_slots() { "
                 "::opencuda::cg::RegisterSlots(); }")

    # ── dlsym 拦截（可选）：符号名 → trampoline 地址 的查找表 ──────────────
    if args.intercept_dlsym:
        parts.append(DLSYM_INTERCEPT_HEAD)
        parts.append("namespace opencuda { namespace cg {")
        parts.append("extern OcgSymEntry g_ocg_symtab[] = {")
        for s in symbols:
            if s["name"] in DLSYM_NO_REDIRECT:
                # 签名在不同库里可能不一致 → 不参与 dlsym 重定向
                parts.append('    {"%s", nullptr},' % s["name"])
                continue
            ret = s["ret"]
            params = s.get("params")
            if params is None:
                # 手写符号（cudaLaunchKernel 等）：签名在 MANUAL_SIGNATURES 里
                sig = MANUAL_SIGNATURES.get(s["name"])
                if sig is None:
                    parts.append('    {"%s", nullptr},' % s["name"])
                    continue
                ret, arg_types = sig
            else:
                arg_types = ", ".join(p.type for p in params)
            # 必须写成 **static_cast 到具体函数指针类型**：
            #   直接 `&name` 在 CUDA 的 C++ 头文件里会因为**重载**而歧义
            #   （例：cudaOccupancyMaxActiveBlocksPerMultiprocessor
            #     既有普通重载又有模板重载）。
            #   目标类型参与重载决议 → 非模板版本胜出 → 唯一
            #   而且这是**常量初始化** —— 不用等构造函数跑完，
            #   避免「加载早期 dlsym 拿到 nullptr」的启动期崩溃。
            parts.append('    {"%s", (void*)(%s(*)(%s))%s},'
                         % (s["name"], ret, arg_types, s["name"]))
        parts.append("};")
        parts.append("extern int g_ocg_symtab_count = %d;" % len(symbols))
        parts.append("} }")
        # handle 数组：与符号表平行，存「调用方 dlsym 时给的 handle」
        parts.append("namespace opencuda { namespace cg {")
        parts.append("extern void* g_ocg_handles[] = {")
        for _s in symbols:
            parts.append("    nullptr,")
        parts.append("};")
        parts.append("extern int g_ocg_handle_gen[] = {")
        for _s in symbols:
            parts.append("    0,")
        parts.append("};")
        parts.append("} }")

    src = "\n\n".join(parts) + "\n"
    out_cc = os.path.join(out_dir, "interposer.cc")
    with open(out_cc, "w", encoding="utf-8") as fh:
        fh.write(src)

    meta = {
        "schema": "opencuda.callgraph.interposer.build/1",
        "interposer_cc": out_cc,
        "include_dirs": all_include_dirs,
        "site_packages": sp,
        "required_defines": required_defines,
        "intercept_dlsym": bool(args.intercept_dlsym),
        "libraries": [
            {"key": lib["key"], "library": lib["library"],
             "soname": (detected.get(lib["key"]) or [lib["soname"]])[0],
             "sonames": detected.get(lib["key"], []),
             "path": next((os.path.join(d, (detected.get(lib["key"]) or [lib["soname"]])[0])
                           for d in venv_lib_dirs
                           if os.path.exists(os.path.join(
                               d, (detected.get(lib["key"]) or [lib["soname"]])[0]))), ""),
             "headers": lib["headers"],
             "include_dirs": sorted({resolve_header_dirs(lib["headers"], all_include_dirs).get(h, "")
                                     for h in lib["headers"]} - {""})}
            for lib in LIBRARIES
        ],
        "symbol_count": len(symbols),
        "symbols": [{"index": i, "name": s["name"], "library": s["library"],
                     "soname": s["soname"], "key": s["key"]} for i, s in enumerate(symbols)],
        "skipped": skipped,
    }
    with open(os.path.join(out_dir, "build_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)

    print("[gen_interposer] 符号数 = %d（跳过 %d 条）" % (len(symbols), len(skipped)))
    print("[gen_interposer] 写出 %s" % out_cc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
