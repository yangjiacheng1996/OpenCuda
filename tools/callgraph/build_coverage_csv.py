#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · E3 · 调用图 → 覆盖率矩阵（coverage.csv）

把 `docs/callgraph/<model>-<framework>.json` 归并成 `docs/callgraph/coverage.csv`。

**硬性规则**
* 表头必须与 `AGENTS.md` §4.2 的 12 列**逐字符一致**；
* `calls` 列**只能**来自调用图 JSON（实测），禁止手填；
* M0 阶段 `status` 一律 `uncovered`（还没有任何实现）；
* `owner` 留空（认领是 PM 的事）；
* 每个符号的 `priority` 按「调用频次 × 模型关键度 × 实现难度」判定，
  判定依据写进 `notes`。

用法
----
    python3 tools/callgraph/build_coverage_csv.py \
        --callgraph docs/callgraph/resnet50-pytorch.json \
        --out docs/callgraph/coverage.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Dict, List

# AGENTS.md §4.2 规定的表头 —— 逐字符一致，不得改动
HEADER = ["library", "symbol", "calls", "priority", "dtypes", "shapes", "status",
          "owner", "impl_path", "test_path", "tolerance", "notes"]

# ---- CUDA Runtime 的「阻塞级」符号：模型要跑起来必须经过的那条路径 ------------
# 分组：显存 / 拷贝 / 清零 / 发射 / 函数属性 / 设备 / 流与事件 / 错误码
CUDART_P0 = {
    # 显存
    "cudaMalloc", "cudaFree", "cudaMallocHost", "cudaFreeHost",
    "cudaHostAlloc", "cudaHostRegister", "cudaHostUnregister",
    # 拷贝 / 清零
    "cudaMemcpy", "cudaMemcpyAsync", "cudaMemcpyToSymbol", "cudaMemcpyFromSymbol",
    "cudaMemset", "cudaMemsetAsync",
    # kernel 发射
    "__cudaLaunchKernel", "__cudaLaunchKernel_ptsz", "cudaLaunchKernel",
    "cudaLaunchKernelExC", "cudaFuncSetAttribute", "cudaFuncGetAttributes",
    # 设备
    "cudaSetDevice", "cudaGetDevice", "cudaGetDeviceCount", "cudaDeviceGetAttribute",
    # 流 / 事件
    "cudaStreamCreate", "cudaStreamDestroy", "cudaStreamSynchronize",
    "cudaDeviceSynchronize", "cudaEventCreate", "cudaEventDestroy",
    "cudaEventRecord", "cudaEventSynchronize",
    # 错误码
    "cudaGetLastError", "cudaPeekAtLastError", "cudaGetErrorString",
}

# ---- 数值结果类符号：差分测试要比数值（容差有意义）--------------------------
NUMERIC_LIBS = {"cublas", "cudnn", "cufft", "curand", "cusparse", "cusolver", "nccl"}

# ---- 浮点容差（fp32 路径；本基线模型跑在 fp32）--------------------------------
TOL_NUMERIC = "rtol=1e-5,atol=1e-6"
# ---- 错误码类：必须完全一致（AGENTS.md §9.2）----------------------------------
TOL_EXACT = "exact"
# ---- 无可比对象 ---------------------------------------------------------------
TOL_NONE = "-"


def classify_tolerance(library: str, symbol: str) -> str:
    if library == "libcudart":
        # 内存/发射/同步类只比错误码与副作用；拷贝类比字节数（也要求完全一致）
        return TOL_EXACT
    if library in NUMERIC_LIBS:
        return TOL_NUMERIC
    return TOL_NONE


def classify_priority(library: str, symbol: str, calls: int) -> str:
    """priority = P0 阻塞 / P1 关键路径 / P2 长尾。

    口径（依据写进 notes）：
    * P0 —— **本次实测被调用**的 CUDA Runtime 核心符号：缺了模型跑不起来；
    * P1 —— 主计算路径（cuDNN / cuBLAS）或高频调用；
    * P2 —— 长尾：本次实测 0 次的符号（含 CUDA Runtime 核心 API 里本次没走到的部分）。
    """
    if calls > 0 and library == "libcudart" and symbol in CUDART_P0:
        return "P0"
    if calls <= 0:
        return "P2"
    if library in ("cudnn", "cublas"):
        return "P1"
    if calls >= 100:
        return "P1"
    return "P2"


def priority_reason(library: str, symbol: str, calls: int, priority: str) -> str:
    if priority == "P0":
        return ("阻塞级：CUDA Runtime 核心能力（显存/发射/拷贝/同步/设备/错误码），"
                "本次实测 %d 次 —— 缺了它模型跑不起来" % calls)
    if calls <= 0:
        return ("长尾：本次模型（resnet50）实测 0 次 —— 不在这条推理路径上；"
                "但它属于 %s 的公开 API，其它模型/其它阶段可能用上" % library)
    if library in ("cudnn", "cublas"):
        return ("关键路径：cuDNN/cuBLAS 直接决定卷积与全连接的数值结果，"
                "实测 %d 次；差分测试要逐个比对" % calls)
    if priority == "P1":
        return "关键路径：实测 %d 次（高频）" % calls
    return "关键路径边缘：实测 %d 次（低频）" % calls


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenCuda E3 · 调用图 → 覆盖率矩阵")
    ap.add_argument("--callgraph", required=True)
    ap.add_argument("--out", default="docs/callgraph/coverage.csv")
    ap.add_argument("--only-called", action="store_true",
                    help="只写实测被调用过的符号（默认写「被调用过的」+ CUDA Runtime 核心 API）")
    ap.add_argument("--all-probed", action="store_true",
                    help="写全部被探测的公开 API（默认不写，避免矩阵被 0 调用符号淹没）")
    args = ap.parse_args()

    with open(args.callgraph, "r", encoding="utf-8") as fh:
        doc = json.load(fh)

    symbols: List[dict] = doc.get("symbols", [])
    if args.all_probed:
        keep = list(symbols)
    else:
        keep = [s for s in symbols if int(s.get("calls", 0)) > 0
                or (s.get("library") == "libcudart" and s.get("symbol") in CUDART_P0)]
    run = doc.get("run", {})
    gpu = run.get("gpu", "")
    framework = run.get("framework", "pytorch")

    rows = []
    seen_syms = set()
    for s in keep:
        calls = int(s.get("calls", 0))
        steady = int(s.get("calls_after_load", 0))
        if args.only_called and calls <= 0:
            continue
        library = s["library"]
        symbol = s["symbol"]
        seen_syms.add(symbol)
        soname = s.get("soname", "")
        priority = classify_priority(library, symbol, calls)
        dtypes = ",".join(s.get("dtypes", []) or []) or "-"
        shapes = ",".join(s.get("shapes", []) or []) or "-"
        notes = []
        notes.append(priority_reason(library, symbol, calls, priority))
        notes.append("一次模型运行=%d 次；稳态(单次推理)=%d 次" % (calls, steady))
        if soname:
            notes.append("soname=%s" % soname)
        if s.get("bytes"):
            notes.append("bytes=%d" % s["bytes"])
        if s.get("fails"):
            notes.append("错误返回=%d" % s["fails"])
        hist = s.get("hist") or {}
        if hist:
            items = sorted(hist.items(), key=lambda kv: -kv[1])[:4]
            notes.append("直方图=" + ",".join("%s×%d" % (k, v) for k, v in items))
        if s.get("op_attribution"):
            ops = sorted(s["op_attribution"].items(), key=lambda kv: -kv[1])[:4]
            notes.append("来源op=" + ",".join("%s×%d" % (k, v) for k, v in ops))
        rows.append({
            "library": library,
            "symbol": symbol,
            "calls": calls,
            "priority": priority,
            "dtypes": dtypes,
            "shapes": shapes,
            "status": "uncovered",
            "owner": "",
            "impl_path": "",
            "test_path": "",
            "tolerance": classify_tolerance(library, symbol),
            "notes": "; ".join(notes),
        })

    # CUDA Runtime 核心 API：即使本次模型没走到，也要列出来 ——
    # M1 的「libcudart 最小集」就是这批，转发层必须把它们暴露出来。
    if not args.only_called and not args.all_probed:
        for s in symbols:
            symbol = s["symbol"]
            if s["library"] != "libcudart" or symbol not in CUDART_P0:
                continue
            if symbol in seen_syms:
                continue
            rows.append({
                "library": "libcudart",
                "symbol": symbol,
                "calls": 0,
                "priority": "P2",
                "dtypes": "-",
                "shapes": "-",
                "status": "uncovered",
                "owner": "",
                "impl_path": "",
                "test_path": "",
                "tolerance": classify_tolerance("libcudart", symbol),
                "notes": ("长尾：本次模型（resnet50）实测 0 次 —— 不在这条推理路径上；"
                          "但它是 CUDA Runtime 核心 API，M1 的 libcudart 最小集必须覆盖；"
                          "soname=%s" % s.get("soname", "")),
            })

    rows.sort(key=lambda r: ({"P0": 0, "P1": 1, "P2": 2}[r["priority"]],
                             r["library"], -r["calls"], r["symbol"]))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=HEADER, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    n = {p: sum(1 for r in rows if r["priority"] == p) for p in ("P0", "P1", "P2")}
    print("[build_coverage_csv] 写出 %s：%d 行（P0=%d P1=%d P2=%d）"
          % (args.out, len(rows), n["P0"], n["P1"], n["P2"]))
    print("[build_coverage_csv] 来源：%s（%s / %s / %s）"
          % (args.callgraph, framework, run.get("torch_version", "?"), gpu))
    return 0


if __name__ == "__main__":
    sys.exit(main())
