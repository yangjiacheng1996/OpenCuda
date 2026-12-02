#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · E3 · 「三大框架合起来，我们还差哪些符号」报告器

输入
----
* 一份**多模型调用图**（`tools/callgraph/model_runner.py --merge-callgraphs` 的产物）；
* 覆盖率矩阵 `docs/callgraph/coverage.csv`（**只读** —— 矩阵是 PM 的白名单，
  AGENTS.md §1.5 第 9 步）。

输出
----
* 终端报告 + 可选 Markdown 文件；
* 三个**决策问题**的答案：
  1. TensorFlow 到底调不调**经典 cuBLAS API**？
     （`cublasGemmEx` / `cublasSgemm_v2` / `cublasSgemmStridedBatched` / `cublasSgemv_v2` …）
  2. JAX 的卷积走不走 **cuDNN**？
  3. 哪些库（cuFFT / cuSOLVER / cuSPARSE / cuRAND / NCCL）**真的**被用到？
     —— 它们是覆盖率矩阵里**一行都没有**的新缺口。

用法
----
    python3 tools/callgraph/framework_gap_report.py \
        --merged docs/callgraph/all-models.merged.json \
        --coverage docs/callgraph/coverage.csv \
        --markdown docs/callgraph/framework-gap-report.md
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Tuple

# 经典 cuBLAS API（不是 cuBLASLt）—— 我们**已经自研实现**了其中几个
# （SA-0020 cublasSgemm_v2 / SA-0021 cublasSgemmStridedBatched / SA-0021 cublasSgemv_v2）
CLASSIC_CUBLAS_PREFIXES = ("cublasGemm", "cublasSgemm", "cublasDgemm", "cublasHgemm",
                           "cublasCgemm", "cublasZgemm", "cublasSgemv", "cublasDgemv",
                           "cublasHgemv", "cublasCgemv", "cublasZgemv", "cublasAxpy",
                           "cublasScal", "cublasCopy", "cublasDot", "cublasSetMathMode",
                           "cublasSetStream", "cublasSetPointerMode")

# cuBLASLt（PyTorch / XLA 走的路）
CUBLASLT_PREFIXES = ("cublasLt",)


def read_coverage(path: str) -> Dict[Tuple[str, str], dict]:
    """只读 coverage.csv → {(library, symbol): row}。"""
    table: Dict[Tuple[str, str], dict] = {}
    if not path or not os.path.isfile(path):
        return table
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            table[(row.get("library", ""), row.get("symbol", ""))] = row
    return table


def load_merged(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def split_key(doc: dict) -> List[Tuple[str, str]]:
    """从合并产物里取出 [(模型键, 框架)] 列表。"""
    out = []
    for m in doc.get("models", []):
        key = m.get("key") or m.get("model")
        framework = m.get("framework") or ""
        out.append((key, framework))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenCuda E3 · 框架缺口报告")
    ap.add_argument("--merged", required=True, help="多模型调用图 JSON")
    ap.add_argument("--coverage", default="docs/callgraph/coverage.csv")
    ap.add_argument("--markdown", default=None, help="把报告写成 Markdown")
    ap.add_argument("--top", type=int, default=25, help="每个框架列出多少个热点符号")
    args = ap.parse_args()

    doc = load_merged(args.merged)
    cov = read_coverage(args.coverage)
    keys = split_key(doc)
    symbols = doc.get("symbols", [])

    # 按框架聚合
    by_framework: Dict[str, List[dict]] = {}
    for key, framework in keys:
        by_framework.setdefault(framework or "?", []).append({"key": key})

    def calls_of(row: dict, key: str) -> int:
        return int(row.get("calls_by_model", {}).get(key, 0))

    lines: List[str] = []

    def out(s: str = "") -> None:
        lines.append(s)
        print(s)

    out("# 三大框架调用图 · 覆盖缺口报告")
    out("")
    out("> 调用图: `%s`" % os.path.basename(args.merged))
    out("> 覆盖率矩阵: `%s`（**只读**，本次不修改）" % args.coverage)
    out("> 模型: " + ", ".join("%s(%s)" % (m.get("model"), m.get("framework"))
                              for m in doc.get("models", [])))
    out("")

    # ── 每个框架的热点符号 ────────────────────────────────────────────────
    out("## 1. 各框架热点符号（按 calls）")
    out("")
    for framework, entries in sorted(by_framework.items()):
        out("### %s" % framework)
        out("")
        out("| 模型 | 符号 | 库 | calls（一次模型运行） | 稳态单次推理 | 矩阵状态 |")
        out("| --- | --- | --- | --- | --- | --- |")
        rows = []
        for row in symbols:
            for e in entries:
                c = calls_of(row, e["key"])
                if c <= 0:
                    continue
                rows.append((c, row, e["key"]))
        rows.sort(key=lambda t: (-t[0], t[1]["library"], t[1]["symbol"]))
        for c, row, key in rows[:args.top]:
            st = cov.get((row["library"], row["symbol"]), {}).get("status", "（矩阵里没有）")
            after = int(row.get("calls_after_load_by_model", {}).get(key, 0))
            out("| %s | `%s` | %s | %d | %d | %s |"
                % (key, row["symbol"], row["library"], c, after, st))
        out("")

    # ── 我们还没实现的（status ≠ implemented）──────────────────────────────
    out("## 2. 各框架**还没实现**的符号（矩阵里 status ≠ implemented）")
    out("")
    out("| 框架 | 模型 | 符号 | 库 | calls | 矩阵 status | 矩阵 priority |")
    out("| --- | --- | --- | --- | --- | --- | --- |")
    seen = set()
    for framework, entries in sorted(by_framework.items()):
        rows = []
        for row in symbols:
            for e in entries:
                c = calls_of(row, e["key"])
                if c <= 0:
                    continue
                st = cov.get((row["library"], row["symbol"]), {}).get("status", "")
                if st == "implemented":
                    continue
                rows.append((c, row, e["key"], st))
        rows.sort(key=lambda t: (-t[0], t[1]["library"], t[1]["symbol"]))
        for c, row, key, st in rows:
            tag = (framework, key, row["library"], row["symbol"])
            if tag in seen:
                continue
            seen.add(tag)
            pr = cov.get((row["library"], row["symbol"]), {}).get("priority", "-")
            out("| %s | %s | `%s` | %s | %d | %s | %s |"
                % (framework, key, row["symbol"], row["library"], c,
                   st or "（矩阵里没有）", pr))
    out("")

    # ── 三个决策问题 ──────────────────────────────────────────────────────
    out("## 3. 三个决策问题")
    out("")

    # Q1: 经典 cuBLAS API
    out("### Q1 · TensorFlow 到底调不调**经典 cuBLAS API**？")
    out("")
    out("| 符号 | 库 | " + " | ".join("%s calls" % k for k, _ in keys) + " |")
    out("| --- | --- | " + " | ".join("---" for _ in keys) + " |")
    classic_rows = []
    for row in symbols:
        name = row["symbol"]
        if not name.startswith(CLASSIC_CUBLAS_PREFIXES):
            continue
        vals = [calls_of(row, k) for k, _ in keys]
        if sum(vals) <= 0:
            continue
        classic_rows.append((sum(vals), row, vals))
    classic_rows.sort(key=lambda t: (-t[0], t[1]["symbol"]))
    for _, row, vals in classic_rows:
        out("| `%s` | %s | %s |" % (row["symbol"], row["library"],
                                     " | ".join(str(v) for v in vals)))
    if not classic_rows:
        out("| （无） | | | |")
    out("")

    # Q2: JAX 的卷积走不走 cuDNN
    out("### Q2 · JAX 的卷积走不走 **cuDNN**？")
    out("")
    jax_keys = [k for k, f in keys if f == "jax"]
    cudnn_rows = []
    for row in symbols:
        if row["library"] != "cudnn":
            continue
        vals = [calls_of(row, k) for k, _ in keys]
        if sum(vals) <= 0:
            continue
        cudnn_rows.append((sum(vals), row, vals))
    cudnn_rows.sort(key=lambda t: (-t[0], t[1]["symbol"]))
    out("| 符号 | " + " | ".join("%s calls" % k for k, _ in keys) + " |")
    out("| --- | " + " | ".join("---" for _ in keys) + " |")
    for _, row, vals in cudnn_rows:
        out("| `%s` | %s |" % (row["symbol"], " | ".join(str(v) for v in vals)))
    if not cudnn_rows:
        out("| （无） | " + " | ".join("0" for _ in keys) + " |")
    out("")
    # JAX 有没有自己发射卷积 kernel（__cudaLaunchKernel 的次数）
    out("JAX 侧 `__cudaLaunchKernel`（XLA 自己生成的融合 kernel）次数：")
    out("")
    any_launch = False
    for row in symbols:
        if row["symbol"] not in ("__cudaLaunchKernel", "cudaLaunchKernel",
                                 "__cudaLaunchKernel_ptsz", "cudaLaunchKernelExC"):
            continue
        vals = [calls_of(row, k) for k, _ in keys]
        if sum(vals) <= 0:
            continue
        any_launch = True
        out("- `%s`: %s" % (row["symbol"],
                            ", ".join("%s=%d" % (k, calls_of(row, k)) for k, _ in keys)))
    if not any_launch:
        out("- （三个框架的 Runtime API 发射入口都是 0）")
    out("")
    out("> ⚠️ **XLA/XLA-GPU 的 kernel 发射走的是 CUDA Driver API（`cuLaunchKernel`），"
        "不是 Runtime API**（实测：nsys 的 CUDA API 轨迹里只有 `cu*`，没有 `cudaLaunchKernel`）。")
    out("> 而 **Driver 层不在 OpenCuda 的替换范围内**（`AGENTS.md` §3.2：保留官方 `libcuda.so`）"
        " → 所以 JAX 的「自研 kernel」对覆盖率矩阵**没有影响**。")
    out("")

    # Q3: 哪些库真的被用到
    out("### Q3 · 哪些库（cuFFT / cuSOLVER / cuSPARSE / cuRAND / NCCL …）真的被用到？")
    out("")
    libs: Dict[str, int] = {}
    lib_models: Dict[str, Dict[str, int]] = {}
    for row in symbols:
        c = int(row.get("calls_total", 0))
        if c <= 0:
            continue
        libs[row["library"]] = libs.get(row["library"], 0) + c
        per = lib_models.setdefault(row["library"], {})
        for k, _ in keys:
            v = calls_of(row, k)
            if v > 0:
                per[k] = per.get(k, 0) + v
    out("| 库 | 总 calls | " + " | ".join("%s" % k for k, _ in keys) + " | 矩阵里有多少行 |")
    out("| --- | --- | " + " | ".join("---" for _ in keys) + " | --- |")
    for lib in sorted(libs, key=lambda l: (-libs[l], l)):
        per = lib_models.get(lib, {})
        in_matrix = sum(1 for (l, s) in cov if l == lib)
        out("| %s | %d | %s | %d |"
            % (lib, libs[lib], " | ".join(str(per.get(k, 0)) for k, _ in keys), in_matrix))
    out("")

    # ── 新符号（矩阵里没有的）────────────────────────────────────────────
    out("## 4. **矩阵里完全没有**的符号（新的覆盖缺口）")
    out("")
    new_rows = []
    for row in symbols:
        if (row["library"], row["symbol"]) in cov:
            continue
        if int(row.get("calls_total", 0)) <= 0:
            continue
        new_rows.append(row)
    new_rows.sort(key=lambda r: (-int(r["calls_total"]), r["library"], r["symbol"]))
    out("| 库 | 符号 | " + " | ".join("%s" % k for k, _ in keys) + " | 合计 |")
    out("| --- | --- | " + " | ".join("---" for _ in keys) + " | --- |")
    for row in new_rows:
        out("| %s | `%s` | %s | %d |"
            % (row["library"], row["symbol"],
               " | ".join(str(calls_of(row, k)) for k, _ in keys),
               int(row["calls_total"])))
    out("")
    out("合计 **%d** 个新符号。" % len(new_rows))
    out("")

    if args.markdown:
        os.makedirs(os.path.dirname(os.path.abspath(args.markdown)), exist_ok=True)
        with open(args.markdown, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        print("[gap_report] 写出 %s" % args.markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
