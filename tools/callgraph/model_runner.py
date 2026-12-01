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
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

WEIGHTS = {
    "resnet50": {
        "url": "https://download.pytorch.org/models/resnet50-0676ba61.pth",
        "file": "resnet50-0676ba61.pth",
        "sha256": "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a",
        "size": 102530333,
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
    import torch
    import torchvision.models as tvm

    if name == "resnet50":
        weights = tvm.ResNet50_Weights.IMAGENET1K_V1
        model = tvm.resnet50(weights=weights)
    elif name == "resnet18":
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1
        model = tvm.resnet18(weights=weights)
    else:
        raise SystemExit("暂不支持的模型: %s" % name)
    return model.eval(), weights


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
    args = ap.parse_args()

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
    x_cpu = torch.randn(args.batch, 3, 224, 224)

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
    for cand in glob.glob(os.path.join(
            os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch")),
            "hub", "checkpoints", "*")):
        if os.path.basename(cand) == WEIGHTS[args.model]["file"]:
            wpath = cand
    weight_info = dict(WEIGHTS[args.model])
    if wpath and os.path.exists(wpath):
        h = hashlib.sha256()
        with open(wpath, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        weight_info["sha256_observed"] = h.hexdigest()
        weight_info["local_path"] = wpath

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
