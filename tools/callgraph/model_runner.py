#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · E3 调用图采集 · 模型运行器

在**官方 CUDA 13.0 基线**上跑一次真实模型推理，供调用图采集使用。

计数区间
--------
* **两份计数**，由两次快照相减得到，不依赖进程退出时的析构回调：
  * `pre`  —— 模型加载完成、推理开始之前的快照；
  * `post` —— 一次推理结束之后的快照；
  * 因此 **一次模型运行（加载 + 推理）= post**，**稳态单次推理 = post − pre**。
* 计数由 `LD_PRELOAD` 拦截器提供（`opencuda_callgraph_reset` /
  `opencuda_callgraph_dump`），本脚本不自己统计任何 CUDA 调用。

产出
----
* <out-dir>/<model>-<framework>.interposer.json  拦截器快照（符号级调用次数）
* <out-dir>/<model>-<framework>.profiler.json     PyTorch profiler 解析出的 op 级 dtype / shape
* <out-dir>/<model>-<framework>.run.json          本次运行的元信息

另有一种**不跑模型**的用法（``--merge-callgraphs``）：把多份单模型调用图
合并成一份**多模型调用图**，并给出与 ``docs/callgraph/coverage.csv`` 的差异清单。
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

# ── 支持的模型 ────────────────────────────────────────────────────────────
# 每个条目声明：torchvision 权重枚举、权重 URL / 文件名 / sha256 / 字节数、
# 以及**输入张量的边长**（= 官方 transforms 的 crop_size）。
#
# 「加一个模型」= 在这里加一条 + 在 torchvision 里有对应的构造器。
MODELS = {
    "resnet50": {
        "weights_enum": "ResNet50_Weights.IMAGENET1K_V1",
        "url": "https://download.pytorch.org/models/resnet50-0676ba61.pth",
        "file": "resnet50-0676ba61.pth",
        "sha256": "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a",
        "size": 102530333,
        "input_size": 224,
    },
    "resnet18": {
        "weights_enum": "ResNet18_Weights.IMAGENET1K_V1",
        "url": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "file": "resnet18-f37072fd.pth",
        "sha256": None,
        "size": None,
        "input_size": 224,
    },
    # ViT-B/16：Transformer —— 注意力是**批量 GEMM**（bmm），MLP 是 GEMM。
    # 采集它是为了让覆盖率矩阵里出现「批量 / 瘦矩阵」形状的 GEMM 符号，
    # 用来论证「经典 cuBLAS 的批量入口」为什么值得实现。
    "vit_b16": {
        "weights_enum": "ViT_B_16_Weights.IMAGENET1K_V1",
        # torchvision 的构造器名是 vit_b_16（带下划线），模型标识是 vit_b16
        "builder": "vit_b_16",
        "url": "https://download.pytorch.org/models/vit_b_16-c867db91.pth",
        "file": "vit_b_16-c867db91.pth",
        "sha256": "c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9",
        "size": 346328529,
        "input_size": 224,
    },
}


def _interposer():
    """拿到已加载的拦截器（由 LD_PRELOAD 注入，主程序全局命名空间里可见）。"""
    try:
        lib = ctypes.CDLL(None)
    except OSError:
        return None
    for name in ("opencuda_callgraph_reset", "opencuda_callgraph_dump"):
        if not hasattr(lib, name):
            return None
    lib.opencuda_callgraph_reset.argtypes = []
    lib.opencuda_callgraph_dump.argtypes = [ctypes.c_char_p]
    lib.opencuda_callgraph_dump.restype = ctypes.c_int
    return lib


def build_model(name: str):
    """按模型名构造 torchvision 模型，返回 (model, weights)。

    权重枚举与构造器都来自 ``MODELS`` 声明 —— 不在这里写死具体模型。
    """
    import torch
    import torchvision.models as tvm

    spec = MODELS.get(name)
    if spec is None:
        raise SystemExit("暂不支持的模型: %s（可用: %s）"
                         % (name, ", ".join(sorted(MODELS))))
    cls_name, _, member = spec["weights_enum"].partition(".")
    enum_cls = getattr(tvm, cls_name, None)
    if enum_cls is None:
        raise SystemExit("torchvision 里没有权重枚举 %s" % cls_name)
    weights = getattr(enum_cls, member, None)
    if weights is None:
        raise SystemExit("权重枚举 %s 里没有成员 %s" % (cls_name, member))
    builder = getattr(tvm, spec.get("builder", name), None)
    if builder is None:
        raise SystemExit("torchvision 里没有构造器 %s" % spec.get("builder", name))
    model = builder(weights=weights)
    return model.eval(), weights


def input_size_of(name: str) -> int:
    """模型输入张量的边长（= 官方 transforms 的 crop_size）。"""
    spec = MODELS.get(name)
    if spec is None:
        raise SystemExit("暂不支持的模型: %s" % name)
    return int(spec.get("input_size", 224))


DTYPE_MAP = {
    "float": "float32",
    "double": "float64",
    "Half": "float16",
    "BFloat16": "bfloat16",
    "Long": "int64",
    "Int": "int32",
    "Short": "int16",
    "Char": "int8",
    "Byte": "uint8",
    "Bool": "bool",
    "ComplexFloat": "complex64",
}


def parse_chrome_trace(path: str):
    """把 profiler 的 chrome trace 压成「op → 次数 / dtype / shape」。

    chrome trace 里每个 aten 事件的 args 含：
      * ``Input Dims``  —— 每个输入的维度列表（空列表 = 非张量输入）
      * ``Input type`` —— 每个输入的类型名（``float`` / ``Scalar`` / ...）
    """
    with open(path, "r", encoding="utf-8") as fh:
        trace = json.load(fh)
    events = trace.get("traceEvents", [])
    agg = {}
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = ev.get("cat", "")
        if cat not in ("cpu_op", "kernel", "gpu_user_annotation"):
            continue
        name = ev.get("name", "")
        if not name.startswith("aten::") and not name.startswith("cuda"):
            continue
        args = ev.get("args", {}) or {}
        dims = args.get("Input Dims")
        types = args.get("Input type") or args.get("Input Dtype")
        slot = agg.setdefault(name, {"op": name, "count": 0, "dtypes": set(),
                                     "shapes": set(), "categories": set()})
        slot["count"] += 1
        slot["categories"].add(cat)
        if isinstance(types, str):
            types = [types]
        for t in (types or []):
            t = str(t)
            if t in DTYPE_MAP:
                slot["dtypes"].add(DTYPE_MAP[t])
        if isinstance(dims, str):
            dims = [[dims]]
        for d in (dims or []):
            if not d:
                continue
            if isinstance(d, str):
                d = [d]
            dims_s = [str(x).strip() for x in d]
            if any(x for x in dims_s):
                slot["shapes"].add("x".join(dims_s))
    out = []
    for slot in agg.values():
        out.append({
            "op": slot["op"],
            "count": slot["count"],
            "dtypes": sorted(x for x in slot["dtypes"] if x),
            "shapes": sorted(x for x in slot["shapes"] if x),
            "categories": sorted(slot["categories"]),
        })
    out.sort(key=lambda x: (-x["count"], x["op"]))
    return out


def _run_profiler(args, model, x_cpu):
    """在当前进程里跑一次带 PyTorch profiler 的推理，导出 op 级 dtype / shape。"""
    import torch
    from torch.profiler import ProfilerActivity, profile

    stem = "%s-%s" % (args.model, args.framework)
    with torch.inference_mode():
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     record_shapes=True) as prof:
            model(x_cpu.cuda())
            torch.cuda.synchronize()
    trace_path = os.path.join(args.out_dir, stem + ".chrome.trace.json")
    prof.export_chrome_trace(trace_path)
    ops = parse_chrome_trace(trace_path)
    with open(os.path.join(args.out_dir, stem + ".profiler.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"schema": "opencuda.callgraph.profiler/1", "ops": ops},
                  fh, indent=2, ensure_ascii=False)
    return ops


# ── 多模型调用图合并 ──────────────────────────────────────────────────────
def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_coverage(csv_path: str):
    """只读 coverage.csv → {(library, symbol): calls}。

    **矩阵是 PM 的白名单**（AGENTS.md §1.5 第 9 步）—— 本函数**只读不写**。
    """
    if not csv_path or not os.path.isfile(csv_path):
        return {}, None
    table = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                calls = int(row.get("calls") or 0)
            except ValueError:
                calls = 0
            table[(row.get("library", ""), row.get("symbol", ""))] = calls
    return table, _sha256_file(csv_path)


def merge_callgraphs(paths, out_path: str, coverage_csv=None, model_key="model") -> int:
    """把多份单模型调用图 JSON 合并成一份**多模型调用图**。

    输出（schema ``opencuda.callgraph.multimodel/1``）：

    * ``models[]``      —— 每个模型的元信息（模型名 / totals / run）
    * ``symbols[]``     —— 按 ``(library, symbol)`` 归并；每个符号带
                          ``calls_by_model`` / ``calls_total`` /
                          ``calls_after_load_by_model``
    * ``coverage_diff`` —— 与 ``docs/callgraph/coverage.csv`` 的差异清单
                          （新出现的符号 / 调用次数变大的符号 / 各模型各自的增量）

    ⚠️ **口径提醒**：单模型调用图的 ``calls`` = 「一次完整模型运行」；
    合并后的 ``calls_total`` = 各模型之和，**语义与单模型不同** ——
    覆盖率矩阵的 ``calls`` 列仍应取**单模型**调用图。

    ``model_key``：``calls_by_model`` 里的**键**怎么取。

    * ``"model"``（默认，旧行为）—— 只用模型名。**不同框架的同名模型会互相覆盖**
      （E7 实测：TF 的 ``transformer`` 与 JAX 的 ``transformer`` 同名）；
    * ``"model-framework"`` —— 用 ``<模型>-<框架>``，跨框架同名模型**不会冲突**。
      采集三大框架时必须用这个。
    """
    docs = []
    for p in paths:
        if not os.path.isfile(p):
            print("[merge] 缺少调用图: %s" % p, file=sys.stderr)
            return 2
        with open(p, "r", encoding="utf-8") as fh:
            docs.append((p, json.load(fh)))

    merged = {}
    models = []
    for path, doc in docs:
        name = doc.get("model") or os.path.splitext(os.path.basename(path))[0]
        framework = doc.get("framework")
        if model_key == "model-framework" and framework:
            key = "%s-%s" % (name, framework)
        else:
            key = name
        models.append({
            "model": name,
            "framework": framework,
            "key": key,
            "callgraph": os.path.basename(path),
            "totals": doc.get("totals", {}),
            "run": doc.get("run", {}),
        })
        for s in doc.get("symbols", []):
            k = (s.get("library", ""), s.get("symbol", ""))
            slot = merged.setdefault(k, {
                "library": k[0],
                "soname": s.get("soname", ""),
                "symbol": k[1],
                "calls_by_model": {},
                "calls_after_load_by_model": {},
                "dtypes": set(),
                "shapes": set(),
                "op_attribution_by_model": {},
            })
            slot["calls_by_model"][key] = int(s.get("calls", 0))
            slot["calls_after_load_by_model"][key] = int(s.get("calls_after_load", 0))
            slot["dtypes"].update(s.get("dtypes", []) or [])
            slot["shapes"].update(s.get("shapes", []) or [])
            if s.get("op_attribution"):
                slot["op_attribution_by_model"][key] = s["op_attribution"]

    symbols = []
    for slot in merged.values():
        row = {
            "library": slot["library"],
            "soname": slot["soname"],
            "symbol": slot["symbol"],
            "calls_by_model": slot["calls_by_model"],
            "calls_total": sum(slot["calls_by_model"].values()),
            "calls_after_load_by_model": slot["calls_after_load_by_model"],
            "calls_after_load_total": sum(slot["calls_after_load_by_model"].values()),
            "models_called": sorted(m for m, c in slot["calls_by_model"].items() if c > 0),
            "dtypes": sorted(slot["dtypes"]),
            "shapes": sorted(slot["shapes"]),
            "op_attribution_by_model": slot["op_attribution_by_model"],
        }
        symbols.append(row)
    symbols.sort(key=lambda x: (x["library"], x["symbol"]))

    # ── 与 coverage.csv 的差异（只读）──────────────────────────────────────
    csv_path = coverage_csv
    if csv_path is None:
        root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            "..", ".."))
        csv_path = os.path.join(root, "docs", "callgraph", "coverage.csv")
    table, csv_sha = _read_coverage(csv_path)

    new_symbols = []
    increased = []
    unchanged = 0
    for row in symbols:
        key = (row["library"], row["symbol"])
        old = table.get(key)
        if old is None:
            if row["calls_total"] > 0:
                new_symbols.append({
                    "library": row["library"],
                    "symbol": row["symbol"],
                    "calls_by_model": row["calls_by_model"],
                    "calls_total": row["calls_total"],
                    "dtypes": row["dtypes"],
                    "shapes": row["shapes"],
                })
        elif row["calls_total"] > old:
            increased.append({
                "library": row["library"],
                "symbol": row["symbol"],
                "coverage_calls": old,
                "merged_calls_total": row["calls_total"],
                "calls_by_model": row["calls_by_model"],
            })
        else:
            unchanged += 1

    per_model_new = {}
    for row in symbols:
        for m, c in row["calls_by_model"].items():
            if c <= 0:
                continue
            sym_key = (row["library"], row["symbol"])
            if sym_key not in table:
                per_model_new.setdefault(m, []).append({
                    "library": row["library"],
                    "symbol": row["symbol"],
                    "calls": c,
                })

    doc = {
        "schema": "opencuda.callgraph.multimodel/1",
        "generated_by": "tools/callgraph/model_runner.py --merge-callgraphs",
        "models": models,
        "totals": {
            "models": len(models),
            "symbols": len(symbols),
            "symbols_called": sum(1 for s in symbols if s["calls_total"] > 0),
            "calls_total": sum(s["calls_total"] for s in symbols),
            "calls_after_load_total": sum(s["calls_after_load_total"] for s in symbols),
        },
        "calls_semantics": (
            "单模型调用图的 calls = 一次完整模型运行（模型加载 + 一次推理）；"
            "本文件的 calls_total = 各模型之和，**与单模型口径不同** —— "
            "覆盖率矩阵的 calls 列仍应取单模型调用图。"
        ),
        "symbols": symbols,
        "coverage_diff": {
            "coverage_csv": os.path.relpath(csv_path, os.path.abspath(
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))),
            "coverage_csv_sha256": csv_sha,
            "note": ("覆盖率矩阵是 PM 的白名单（AGENTS.md §1.5 第 9 步）—— "
                     "本节只**读**它算差异，不修改它。"),
            "new_symbols": new_symbols,
            "increased_calls": increased,
            "unchanged_symbols": unchanged,
            "per_model_new_symbols": per_model_new,
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
    print("[merge] 写出 %s：%d 个模型 / %d 个符号（其中被调用 %d 个）"
          % (out_path, len(models), len(symbols), doc["totals"]["symbols_called"]))
    print("[merge] 与 coverage.csv 的差异：新符号 %d 个，调用次数变大 %d 个"
          % (len(new_symbols), len(increased)))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenCuda E3 · 模型运行器")
    ap.add_argument("--model", default="resnet50")
    ap.add_argument("--framework", default="pytorch")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--profile", action="store_true",
                    help="额外跑一遍带 PyTorch profiler 的（取 op 级 dtype / shape；"
                         "在**独立子进程**里跑，避免污染整进程计数）")
    ap.add_argument("--profile-only", action="store_true",
                    help="只跑 profiler 那一段（由父进程以子进程方式调用）")
    ap.add_argument("--allow-no-interposer", action="store_true",
                    help="没有 LD_PRELOAD 拦截器时也继续跑（nsys 采集时用）")
    ap.add_argument("--merge-callgraphs", nargs="+", metavar="JSON",
                    default=None,
                    help="不跑模型：把多份单模型调用图 JSON 合并成一份多模型调用图")
    ap.add_argument("--merge-output", default=None,
                    help="合并结果输出路径（配合 --merge-callgraphs）")
    ap.add_argument("--coverage-csv", default=None,
                    help="覆盖率矩阵路径（配合 --merge-callgraphs，**只读**，默认 "
                         "docs/callgraph/coverage.csv）")
    ap.add_argument("--model-key", choices=["model", "model-framework"],
                    default="model",
                    help="合并后 calls_by_model 的键怎么取（默认 model = 旧行为；"
                         "采三大框架时用 model-framework —— 否则 TF 的 transformer "
                         "与 JAX 的 transformer 会互相覆盖）")
    args = ap.parse_args()

    # ── 多模型调用图合并（不需要 GPU / torch）─────────────────────────────
    if args.merge_callgraphs:
        out = args.merge_output
        if not out:
            stem = os.path.splitext(os.path.basename(args.merge_callgraphs[-1]))[0]
            out = os.path.join(args.out_dir, stem + ".merged.json")
        return merge_callgraphs(args.merge_callgraphs, out, args.coverage_csv,
                                args.model_key)

    os.makedirs(args.out_dir, exist_ok=True)
    stem = "%s-%s" % (args.model, args.framework)

    import torch

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not torch.cuda.is_available():
        print("[model_runner] CUDA 不可用", file=sys.stderr)
        return 3

    print("[model_runner] torch=%s cuda=%s" % (torch.__version__, torch.version.cuda))
    print("[model_runner] gpu=%s" % torch.cuda.get_device_name(0))

    model, weights = build_model(args.model)
    model = model.cuda()
    size = input_size_of(args.model)
    x_cpu = torch.randn(args.batch, 3, size, size)

    # ── 只跑 profiler 的模式（由父进程以子进程方式调用）──────────────────
    if args.profile_only:
        _run_profiler(args, model, x_cpu)
        return 0

    # ── 预热：框架初始化、显存池建立、cuDNN/cuBLAS handle 创建 ──────────────
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(x_cpu.cuda())
    torch.cuda.synchronize()

    # ── 测量区间：一次完整推理（含 H2D 输入拷贝）────────────────────────
    interposer = _interposer()
    if interposer is None:
        if not args.allow_no_interposer:
            print("[model_runner] 未检测到调用图拦截器（LD_PRELOAD 未生效？）", file=sys.stderr)
            return 4
        print("[model_runner] 无拦截器（按 --allow-no-interposer 继续）", file=sys.stderr)

    # 快照 1：模型加载完成、推理开始之前
    pre_path = os.path.join(args.out_dir, stem + ".interposer.pre.json")
    if interposer is not None:
        interposer.opencuda_callgraph_dump(pre_path.encode())

    # 用单调时钟：WSL 的 wall clock 会因宿主时间同步而跳变（实测出现负值）
    t0 = time.monotonic()
    try:
        with torch.inference_mode():
            x = x_cpu.cuda()
            y = model(x)
            torch.cuda.synchronize()
    except Exception as exc:            # noqa: BLE001 —— 失败也要留下现场
        if interposer is not None:
            interposer.opencuda_callgraph_dump(
                os.path.join(args.out_dir, stem + ".interposer.failed.json").encode())
        print("[model_runner] 推理失败，已留下拦截器快照: %s" % exc, file=sys.stderr)
        raise
    elapsed = time.monotonic() - t0

    # 快照 2：一次推理结束之后（= 一次模型运行：加载 + 推理）
    post_path = os.path.join(args.out_dir, stem + ".interposer.json")
    if interposer is not None:
        rc = interposer.opencuda_callgraph_dump(post_path.encode())
        if rc != 0:
            print("[model_runner] 拦截器快照写出失败 rc=%d" % rc, file=sys.stderr)
            return 5
        print("[model_runner] 测量区间 %.3f s" % elapsed)
        print("[model_runner] 快照: pre=%s  post=%s（一次模型运行）" % (pre_path, post_path))
    else:
        print("[model_runner] 测量区间 %.3f s（无拦截器）" % elapsed)

    # ── profiler 跑一遍：取 op 级 dtype / shape ────────────────────────────
    # 必须在**独立子进程**里跑：profiler 会引入大量额外 CUDA 调用，
    # 放在同一进程会污染「一次模型运行」的整进程计数（coverage.csv 的 calls 列）。
    profiler_ops = []
    if args.profile or args.profile_only:
        if args.profile_only:
            _run_profiler(args, model, x_cpu)
        else:
            cmd = [sys.executable, os.path.abspath(__file__),
                   "--model", args.model, "--framework", args.framework,
                   "--batch", str(args.batch), "--seed", str(args.seed),
                   "--out-dir", args.out_dir, "--profile-only"]
            rc = subprocess.call(cmd, env=dict(os.environ))
            if rc != 0:
                print("[model_runner] profiler 子进程失败 rc=%d" % rc, file=sys.stderr)
            ppath = os.path.join(args.out_dir, stem + ".profiler.json")
            if os.path.exists(ppath):
                with open(ppath, "r", encoding="utf-8") as fh:
                    profiler_ops = json.load(fh).get("ops", [])
            print("[model_runner] profiler op 数 = %d" % len(profiler_ops))

    # ── 权重指纹（权重不入库，只记录 URL + sha256）────────────────────────
    wpath = None
    model_spec = MODELS.get(args.model, {})
    for cand in glob.glob(os.path.join(
            os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch")),
            "hub", "checkpoints", "*")):
        if os.path.basename(cand) == model_spec.get("file"):
            wpath = cand
    weight_info = dict(model_spec)
    if wpath and os.path.exists(wpath):
        h = hashlib.sha256()
        with open(wpath, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        weight_info["sha256_observed"] = h.hexdigest()
        weight_info["local_path"] = wpath
    weight_info["input_size"] = size

    run_meta = {
        "schema": "opencuda.callgraph.run/1",
        "model": args.model,
        "framework": args.framework,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cudnn_enabled": bool(torch.backends.cudnn.enabled),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "batch": args.batch,
        "iters": args.iters,
        "warmup": args.warmup,
        "seed": args.seed,
        "measured_seconds": elapsed,
        "weights": weight_info,
        "input_shape": list(x_cpu.shape),
        "output_shape": list(y.shape),
        "interposer_json": os.path.basename(post_path),
        "interposer_pre_json": os.path.basename(pre_path),
    }
    with open(os.path.join(args.out_dir, stem + ".run.json"), "w", encoding="utf-8") as fh:
        json.dump(run_meta, fh, indent=2, ensure_ascii=False)
    print("[model_runner] 完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
