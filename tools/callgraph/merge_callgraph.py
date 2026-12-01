#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · E3 · 调用图合并器

把三路证据合并成 `docs/callgraph/<model>-<framework>.json`：

  1. **拦截器快照**（`*.interposer.json`）—— 符号级调用次数（主证据）
  2. **PyTorch profiler 汇总**（`*.profiler.json`）—— op 级 dtype / shape
  3. **Nsight Systems 报告**（`nsys_*.csv`，可选）—— GPU 侧 kernel / memcpy / API 轨迹（交叉验证）

产出 JSON 的每个符号都带 `calls`，`docs/callgraph/coverage.csv` 的 `calls` 列
**只能**从这里取，禁止手填。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opmap import attribute_symbols, trim_shapes, normalize_shape  # noqa: E402


def read_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def read_csv_rows(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def parse_nsys(out_dir: str, stem: str) -> dict:
    """读取 nsys stats 的 CSV 报告（存在才读，缺失不影响主流程）。"""
    result = {"available": False}
    api_rows = read_csv_rows(os.path.join(out_dir, stem + ".nsys_api.csv"))
    kern_rows = read_csv_rows(os.path.join(out_dir, stem + ".nsys_kern.csv"))
    mem_rows = read_csv_rows(os.path.join(out_dir, stem + ".nsys_mem.csv"))
    if not (api_rows or kern_rows or mem_rows):
        return result
    result["available"] = True

    api = []
    for r in api_rows:
        api.append({
            "api": r.get("API", ""),
            "calls": int(float(r.get("Num Calls", 0) or 0)),
            "total_ns": int(float(r.get("Total Time (ns)", 0) or 0)),
        })
    api.sort(key=lambda x: (-x["calls"], x["api"]))

    kern = []
    for r in kern_rows:
        name = r.get("Name", "")
        kern.append({
            "kernel": name,
            "calls": int(float(r.get("Instances", 0) or 0)),
            "total_ns": int(float(r.get("Total Time (ns)", 0) or 0)),
            "avg_ns": int(float(r.get("Avg (ns)", 0) or 0)),
        })
    kern.sort(key=lambda x: (-x["calls"], x["kernel"]))

    mem = []
    for r in mem_rows:
        mem.append({
            "operation": r.get("Operation", ""),
            "count": int(float(r.get("Count", 0) or 0)),
            "total_ns": int(float(r.get("Total Time (ns)", 0) or 0)),
        })
    mem.sort(key=lambda x: (-x["count"], x["operation"]))

    result["cuda_api"] = api
    result["gpu_kernels"] = kern
    result["gpu_memops"] = mem
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenCuda E3 · 调用图合并器")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="resnet50")
    ap.add_argument("--framework", default="pytorch")
    ap.add_argument("--interposer", default=None,
                    help="推理之后的快照（一次模型运行 = 加载 + 推理）—— coverage.csv 的 calls 列口径")
    ap.add_argument("--interposer-pre", default=None,
                    help="推理之前的快照（模型加载完成）—— 与上面的快照相减得到稳态单次推理")
    ap.add_argument("--profiler", default=None)
    ap.add_argument("--run-meta", default=None)
    ap.add_argument("--nsys", action="store_true")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    stem = "%s-%s" % (args.model, args.framework)
    od = args.out_dir
    interposer_path = args.interposer or os.path.join(od, stem + ".interposer.json")
    pre_path = args.interposer_pre or os.path.join(od, stem + ".interposer.pre.json")
    profiler_path = args.profiler or os.path.join(od, stem + ".profiler.json")
    run_path = args.run_meta or os.path.join(od, stem + ".run.json")
    out_path = args.output or os.path.join(od, stem + ".json")

    interposer = read_json(interposer_path)
    if interposer is None:
        print("[merge] 缺少拦截器快照: %s" % interposer_path, file=sys.stderr)
        return 2
    pre = read_json(pre_path) or {"symbols": []}
    profiler = read_json(profiler_path) or {"ops": []}
    run_meta = read_json(run_path) or {}
    nsys = parse_nsys(od, stem) if args.nsys else {"available": False}

    # pre = 模型加载阶段；post − pre = 稳态单次推理
    pre_calls = {s["symbol"]: int(s.get("calls", 0)) for s in pre.get("symbols", [])}

    ops = profiler.get("ops", [])
    attribution = attribute_symbols(ops)

    symbols = []
    for s in interposer.get("symbols", []):
        name = s["symbol"]
        attr = attribution.get(name, {})
        dtypes = sorted(x for x in attr.get("dtypes", []) if x and x != "None")
        shapes = trim_shapes(sorted(attr.get("shapes", [])))
        shapes = [normalize_shape(s) for s in shapes]
        shapes = [s for s in shapes if s]
        row = {
            "library": s["library"],
            "soname": s["soname"],
            "symbol": name,
            "calls": int(s["calls"]),
            "calls_after_load": max(0, int(s["calls"]) - pre_calls.get(name, 0)),
            "resolved": bool(s.get("resolved", False)),
            "resolved_path": s.get("resolved_path", ""),
        }
        if s.get("fails"):
            row["fails"] = int(s["fails"])
        if s.get("bytes"):
            row["bytes"] = int(s["bytes"])
        if s.get("extra"):
            row["extra"] = int(s["extra"])
        if s.get("hist"):
            row["hist"] = s["hist"]
        if dtypes:
            row["dtypes"] = dtypes
        if shapes:
            row["shapes"] = shapes
        if attr.get("ops"):
            row["op_attribution"] = attr["ops"]
        symbols.append(row)

    symbols.sort(key=lambda x: (x["library"], x["symbol"]))

    doc = {
        "schema": "opencuda.callgraph/1",
        "model": args.model,
        "framework": args.framework,
        "run": run_meta,
        "method": {
            "primary": "LD_PRELOAD interposer (tools/callgraph/gen_interposer.py)",
            "primary_reason": (
                "覆盖率矩阵需要**符号级**调用次数；nsys 与 CUPTI 的 runtime/driver API 轨迹"
                "**不覆盖 CUDA-X 库入口**（cuBLAS / cuBLASLt / cuDNN / cuFFT / cuRAND / "
                "cuSPARSE / cuSOLVER / NCCL），只有动态链接层的符号拦截能覆盖它们。"
            ),
            "secondary": ["PyTorch profiler (op 级 dtype / shape)",
                          "Nsight Systems 2025.3.2 (GPU 侧 kernel / memcpy / API 轨迹，交叉验证)"],
            "interposer_derived_from": "官方公开头文件（cuda_runtime_api.h / cublas_api.h / "
                                       "cublasLt.h / cudnn.h / cufft.h / curand.h / cusparse.h / "
                                       "cusolverDn.h / cusolverSp.h / nccl.h）",
            "calls_scope": "calls = 一次完整模型运行（模型加载 + 一次推理）；"
                           "calls_after_load = 稳态单次推理（= 推理后快照 − 推理前快照）",
        },
        "totals": {
            "symbols": len(symbols),
            "calls": sum(x["calls"] for x in symbols),
            "calls_after_load": sum(x["calls_after_load"] for x in symbols),
            "symbols_called": sum(1 for x in symbols if x["calls"] > 0),
        },
        "symbols": symbols,
        "framework_ops": ops,
    }
    if nsys.get("available"):
        doc["nsys"] = nsys

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
    print("[merge] 写出 %s（符号 %d 个，其中被调用 %d 个，累计调用 %d 次）"
          % (out_path, len(symbols), doc["totals"]["symbols_called"], doc["totals"]["calls"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
