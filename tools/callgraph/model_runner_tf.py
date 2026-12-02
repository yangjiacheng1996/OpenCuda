#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · E3 调用图采集 · **TensorFlow** 模型运行器

与 `model_runner.py`（PyTorch）**平级**的独立运行器 —— 不改 PyTorch 的任何行为。

为什么单独一个文件
------------------
三大框架的 CUDA 用法差别很大，**必须分别实测**（人类 2026-12-02 的判断：
「一口气适配三个比每次适配时返工要好」）。PyTorch 走 cuBLASLt，
**TensorFlow 走经典 cuBLAS API**（`cublasSgemm_v2` / `cublasGemmEx` …）——
而我们**已经自研实现**了那些经典 API（SA-0020 / SA-0021），
却**从未有任何实测数据证明 TF 真的调它**。本文件就是去拿这份数据。

计数口径（与 PyTorch 运行器**完全一致**，见 `tools/callgraph/README.md` §4）
------------------------------------------------------------------------
* 两份快照相减：`pre`（模型加载完、推理前）→ `post`（推理后）。
* **一次模型运行（加载 + 一次推理）= post**；**稳态单次推理 = post − pre**。
* 计数全部由 `LD_PRELOAD` 拦截器提供，本脚本不自己统计任何 CUDA 调用。

与 PyTorch 运行器的差异
----------------------
* **没有 PyTorch profiler** —— 那段（op 级 dtype / shape）对 TF 不适用，跳过；
* **用 `tf.function`**（图模式 + Grappler 融合）而不是 eager ——
  eager 会把每个逐元素算子单独发射，调用形态与真实推理服务差别很大；
* TF32 **关闭**（`enable_tensor_float_32_execution(False)`）—— 数值口径与 PyTorch 侧对齐。

产出
----
* <out-dir>/<model>-tensorflow.interposer.json      推理后快照（一次模型运行）
* <out-dir>/<model>-tensorflow.interposer.pre.json  推理前快照（模型加载）
* <out-dir>/<model>-tensorflow.run.json             本次运行的元信息
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# 复用 PyTorch 运行器里**与框架无关**的拦截器句柄获取逻辑（不 import torch）
from model_runner import _interposer  # noqa: E402


# ── 支持的模型 ────────────────────────────────────────────────────────────
# 每个条目声明：构造方式、输入形状、权重来源（URL / sha256 / 字节数）。
#
# ⚠️ **权重的可获得性**（E7 实测）：
#   `storage.googleapis.com/keras-models/...` 从本机访问返回 **403 AccessDenied**
#   （GCS 桶对匿名调用者关闭了 objects.get）→ `weights="imagenet"` **下不到**。
#   因此默认用 **固定 seed 的随机初始化**（`weights=None`）：
#   **调用图只取决于算子结构，与权重数值无关** —— 算子族、dtype、shape 完全一致。
#   权重来源在 run.json 的 `weights` 字段里如实记录（url=null 表示随机初始化）。
MODELS = {
    "resnet50": {
        "kind": "keras_application",
        "app": "ResNet50",
        "weights": "none",              # 见上面的 403 说明
        "weights_url": None,
        "input_shape": [1, 224, 224, 3],
        "note": "卷积栈（cuDNN）+ BN + FC（经典 cuBLAS）",
    },
    "transformer": {
        "kind": "handbuilt_transformer",
        "weights": "none",
        "weights_url": None,
        "input_shape": [1, 128, 256],   # (batch, seq, d_model)
        "d_model": 256,
        "n_heads": 8,
        "d_ff": 1024,
        "n_layers": 2,
        "note": "注意力（批量 GEMM）+ LayerNorm + GELU",
    },
}


def _build_transformer(tf, spec):
    """手搭一个 Keras transformer（MultiHeadAttention + Dense + LayerNorm + GELU）。

    为什么手搭而不下载预训练 transformer 权重：
    * 本机访问 keras 权重桶被拒（403）；
    * **调用图与权重数值无关**，只要结构固定即可复现。
    """
    d_model = int(spec["d_model"])
    n_heads = int(spec["n_heads"])
    d_ff = int(spec["d_ff"])
    n_layers = int(spec["n_layers"])
    seq = int(spec["input_shape"][1])

    class Block(tf.keras.layers.Layer):
        def __init__(self):
            super().__init__()
            self.mha = tf.keras.layers.MultiHeadAttention(
                num_heads=n_heads, key_dim=d_model // n_heads, dropout=0.0)
            self.ln1 = tf.keras.layers.LayerNormalization()
            self.ln2 = tf.keras.layers.LayerNormalization()
            self.ff1 = tf.keras.layers.Dense(d_ff, activation="gelu")
            self.ff2 = tf.keras.layers.Dense(d_model)

        def call(self, x):
            x = self.ln1(x + self.mha(x, x, x))
            return self.ln2(x + self.ff2(self.ff1(x)))

    inp = tf.keras.Input(shape=(seq, d_model))
    x = inp
    for _ in range(n_layers):
        x = Block()(x)
    model = tf.keras.Model(inp, x)
    return model


def build_model(name: str, seed: int):
    """按模型名构造 TensorFlow 模型，返回 (model, spec)。

    权重 / 种子都在这里固化，保证**调用图可复现**。
    """
    import tensorflow as tf

    spec = MODELS.get(name)
    if spec is None:
        raise SystemExit("暂不支持的模型: %s（可用: %s）"
                         % (name, ", ".join(sorted(MODELS))))

    # 固定种子 → 权重初始化可复现
    tf.keras.utils.set_random_seed(seed)

    if spec["kind"] == "keras_application":
        weights = spec.get("weights", "none")
        # Keras 3 的 weights 只认 None 或 "imagenet" —— "none" 要转成 None
        if weights in ("none", None):
            weights = None
        app = getattr(tf.keras.applications, spec["app"], None)
        if app is None:
            raise SystemExit("tf.keras.applications 里没有 %s" % spec["app"])
        model = app(weights=weights, include_top=True)
    elif spec["kind"] == "handbuilt_transformer":
        model = _build_transformer(tf, spec)
    else:
        raise SystemExit("未知的模型类型: %s" % spec["kind"])
    return model, spec


def _sync(tensor):
    """等 GPU 上的活干完。

    TF 2.22 里 `tf.experimental.sync_devices` 已被移除（实测 AttributeError），
    而 `.numpy()` 会**同步地**把结果拷回主机 → 等价且版本无关 ✓。
    """
    import numpy as _np
    _np.asarray(tensor)


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenCuda E3 · TensorFlow 模型运行器")
    ap.add_argument("--model", default="resnet50")
    ap.add_argument("--framework", default="tensorflow")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--profile", action="store_true",
                    help="**PyTorch 专属**，对 TF 不适用 —— 这里只提示后忽略")
    ap.add_argument("--profile-only", action="store_true", help="同上，不适用")
    ap.add_argument("--allow-no-interposer", action="store_true",
                    help="没有 LD_PRELOAD 拦截器时也继续跑（nsys 采集时用）")
    args = ap.parse_args()

    if args.profile or args.profile_only:
        print("[model_runner_tf] --profile 是 PyTorch 专属（op 级 dtype / shape），"
              "对 TensorFlow 不适用 —— 已跳过", file=sys.stderr)

    os.makedirs(args.out_dir, exist_ok=True)
    stem = "%s-%s" % (args.model, args.framework)

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("[model_runner_tf] 没有可见的 GPU —— 调用图会是空的", file=sys.stderr)
        return 3
    # TF32 关闭：与 PyTorch 侧（torch.backends.cuda.matmul.allow_tf32=False）口径对齐
    try:
        tf.config.experimental.enable_tensor_float_32_execution(False)
        tf32_off = True
    except Exception as exc:                             # noqa: BLE001
        print("[model_runner_tf] 关 TF32 失败（忽略）: %s" % exc, file=sys.stderr)
        tf32_off = False

    print("[model_runner_tf] tensorflow=%s" % tf.__version__)
    print("[model_runner_tf] gpu=%s" % gpus[0].name)

    model, spec = build_model(args.model, args.seed)
    shape = list(spec["input_shape"])
    shape[0] = args.batch
    x = tf.zeros(shape, dtype=tf.float32)

    with tf.device("/GPU:0"):
        # 图模式（Grappler 融合）—— 与真实推理服务的调用形态一致
        @tf.function(reduce_retracing=True)
        def infer(inp):
            return model(inp, training=False)

        # ── 预热：图 tracing、显存池建立、cuDNN/cuBLAS handle 创建 ──────────
        for _ in range(args.warmup):
            _sync(infer(x))

        interposer = _interposer()
        if interposer is None:
            if not args.allow_no_interposer:
                print("[model_runner_tf] 未检测到调用图拦截器（LD_PRELOAD 未生效？）",
                      file=sys.stderr)
                return 4
            print("[model_runner_tf] 无拦截器（按 --allow-no-interposer 继续）",
                  file=sys.stderr)

        # 快照 1：模型加载完成、推理开始之前
        pre_path = os.path.join(args.out_dir, stem + ".interposer.pre.json")
        if interposer is not None:
            interposer.opencuda_callgraph_dump(pre_path.encode())

        # 测量区间：一次完整推理
        t0 = time.monotonic()
        try:
            y = infer(x)
            _sync(y)
        except Exception as exc:                          # noqa: BLE001 —— 失败也留现场
            if interposer is not None:
                interposer.opencuda_callgraph_dump(
                    os.path.join(args.out_dir, stem + ".interposer.failed.json").encode())
            print("[model_runner_tf] 推理失败，已留下拦截器快照: %s" % exc, file=sys.stderr)
            raise
        elapsed = time.monotonic() - t0

        # 快照 2：一次推理结束之后（= 一次模型运行：加载 + 推理）
        post_path = os.path.join(args.out_dir, stem + ".interposer.json")
        if interposer is not None:
            rc = interposer.opencuda_callgraph_dump(post_path.encode())
            if rc != 0:
                print("[model_runner_tf] 拦截器快照写出失败 rc=%d" % rc, file=sys.stderr)
                return 5
            print("[model_runner_tf] 测量区间 %.3f s" % elapsed)
            print("[model_runner_tf] 快照: pre=%s  post=%s（一次模型运行）"
                  % (pre_path, post_path))
        else:
            print("[model_runner_tf] 测量区间 %.3f s（无拦截器）" % elapsed)

    # ── 权重指纹（权重不入库，只记录来源）──────────────────────────────────
    weight_info = dict(spec)
    weight_info["seed"] = args.seed

    run_meta = {
        "schema": "opencuda.callgraph.run/1",
        "model": args.model,
        "framework": args.framework,
        "tensorflow_version": tf.__version__,
        "gpu": gpus[0].name,
        "batch": args.batch,
        "iters": args.iters,
        "warmup": args.warmup,
        "seed": args.seed,
        "tf32_enabled": not tf32_off,
        "graph_mode": True,
        "jit_compile": False,
        "measured_seconds": elapsed,
        "weights": weight_info,
        "input_shape": shape,
        "output_shape": list(y.shape),
        "interposer_json": os.path.basename(post_path),
        "interposer_pre_json": os.path.basename(pre_path),
    }
    with open(os.path.join(args.out_dir, stem + ".run.json"), "w", encoding="utf-8") as fh:
        json.dump(run_meta, fh, indent=2, ensure_ascii=False)
    print("[model_runner_tf] 完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
