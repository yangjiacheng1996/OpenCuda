#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · E3 调用图采集 · **JAX / XLA** 模型运行器

与 `model_runner.py`（PyTorch）、`model_runner_tf.py`（TensorFlow）**平级**的独立运行器。

为什么单独一个文件
------------------
JAX / XLA 的 CUDA 用法与前两者都不同，必须实测（人类 2026-12-02 的判断）：
* **dot 算子**走 cuBLASLt（和 PyTorch 类似）；
* **卷积可能根本不用 cuDNN** —— XLA 自己生成融合 kernel
  → 「cuDNN 值不值得自研」这个决策**必须靠实测**，不能靠猜；
* 随机数走 **cuRAND**、FFT 走 cuFFT、线性方程组走 cuSOLVER、稀疏走 cuSPARSE
  → 这些库在我们的覆盖率矩阵里**一行都没有**（因为 ResNet-50 / ViT 不用）。

计数口径（与 PyTorch / TensorFlow 运行器**完全一致**）
------------------------------------------------------
* 两份快照相减：`pre`（模型加载完、推理前）→ `post`（推理后）。
* **一次模型运行（加载 + 一次推理）= post**；**稳态单次推理 = post − pre**。
* 计数全部由 `LD_PRELOAD` 拦截器提供，本脚本不自己统计任何 CUDA 调用。

确定性
------
* JAX 默认 fp32（`jax_enable_x64` 不开）；
* 固定 `PRNGKey` → 权重与输入完全可复现（**不需要下载任何权重**）。
* XLA 编译在**预热轮**完成 → 测量区间只含稳态推理。

产出
----
* <out-dir>/<model>-jax.interposer.json      推理后快照（一次模型运行）
* <out-dir>/<model>-jax.interposer.pre.json  推理前快照（模型加载）
* <out-dir>/<model>-jax.run.json             本次运行的元信息
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# 复用 PyTorch 运行器里**与框架无关**的拦截器句柄获取逻辑（不 import torch）
from model_runner import _interposer  # noqa: E402


# ── 支持的模型 ────────────────────────────────────────────────────────────
# 全部是**手搭**的纯 jax.numpy / jax.lax 模型：
#   * 不需要下载权重（**没有任何权重 URL / sha256**）；
#   * 权重与输入由固定 seed 的 PRNGKey 生成 → 完全可复现。
MODELS = {
    "cnn": {
        "kind": "cnn",
        # **NHWC**（XLA:GPU 的默认布局）：(batch, height, width, channels)
        "input_shape": [1, 64, 64, 3],
        "note": "卷积（NHWC）→ **XLA 是否用 cuDNN？实测才知道**",
        "channels": [32, 64, 128],
    },
    "transformer": {
        "kind": "transformer",
        "input_shape": [1, 128, 256],   # (batch, seq, d_model)
        "d_model": 256,
        "n_heads": 8,
        "d_ff": 1024,
        "n_layers": 2,
        "note": "dot 算子（cuBLASLt？）+ softmax + LayerNorm",
    },
}


def _make_cnn(jax, jnp, jax_lax, key, spec):
    """小 VGG 风格 CNN：3×(conv3x3 + relu)，后两层用 **stride 2** 下采样。

    为什么不用 max-pool：JAX 0.12 里 `jax.lax.reduce_window_max` 已被移除
    （实测 AttributeError，只剩 `reduce_window_max_p`）→ 用 stride-2 卷积下采样，
    同样是 CNN，且**卷积算子族更全**（stride 1 / 2 两种形态）。
    """
    c = int(spec["input_shape"][-1])          # 输入通道
    ks = list(spec["channels"])

    params = []
    keys = jax.random.split(key, len(ks))
    cin = c
    for i, ch in enumerate(ks):
        wshape = (3, 3, cin, ch)
        k = jax.random.normal(keys[i], wshape, dtype=jnp.float32) * 0.05
        params.append(k)
        cin = ch                                  # ← 下一层的输入通道

    wfc_key = jax.random.split(key, len(ks) + 1)[-1]

    def f(inp):
        h = inp
        for i, k in enumerate(params):
            stride = 1 if i == 0 else 2
            h = jax_lax.conv_general_dilated(
                h, k, window_strides=(stride, stride), padding="SAME",
                dimension_numbers=("NHWC", "HWIO", "NHWC"))
            h = jax.nn.relu(h)
        flat_dim = int(h.shape[-1]) * int(h.shape[1]) * int(h.shape[2])
        h = h.reshape(h.shape[0], flat_dim)
        return h @ wfc

    # wfc 的形状依赖输入形状（XLA 是静态形状）→ 先手工推一遍输出形状
    h_shape = list(spec["input_shape"])
    for i, ch in enumerate(ks):
        stride = 1 if i == 0 else 2
        h_shape[1] = (h_shape[1] + stride - 1) // stride   # SAME padding
        h_shape[2] = (h_shape[2] + stride - 1) // stride
        h_shape[3] = ch                                    # ← 通道数也跟着变
    flat_dim = h_shape[-1] * h_shape[1] * h_shape[2]
    wfc = jax.random.normal(wfc_key, (flat_dim, 10), dtype=jnp.float32) * 0.05
    x = jnp.zeros(spec["input_shape"], dtype=jnp.float32)
    return f, x, len(params)


def _make_transformer(jax, jnp, key, spec):
    """手搭 transformer：多头注意力（einsum → dot_general）+ FFN + LayerNorm。"""
    d_model = int(spec["d_model"])
    n_heads = int(spec["n_heads"])
    d_ff = int(spec["d_ff"])
    n_layers = int(spec["n_layers"])
    hd = d_model // n_heads

    keys = jax.random.split(key, n_layers * 6 + 2)
    blocks = []
    for i in range(n_layers):
        k = keys[i * 6:(i + 1) * 6]
        scale = 1.0 / (hd ** 0.5)
        blocks.append({
            "wq": jax.random.normal(k[0], (d_model, d_model), jnp.float32) * 0.05,
            "wk": jax.random.normal(k[1], (d_model, d_model), jnp.float32) * 0.05,
            "wv": jax.random.normal(k[2], (d_model, d_model), jnp.float32) * 0.05,
            "wo": jax.random.normal(k[3], (d_model, d_model), jnp.float32) * 0.05,
            "w1": jax.random.normal(k[4], (d_model, d_ff), jnp.float32) * 0.05,
            "w2": jax.random.normal(k[5], (d_ff, d_model), jnp.float32) * 0.05,
            "scale": scale,
        })
    g1 = jax.random.normal(keys[n_layers * 6], (d_model,), jnp.float32) + 1.0
    g2 = jax.random.normal(keys[n_layers * 6 + 1], (d_model,), jnp.float32) + 1.0

    def ln(v, g):
        mu = jnp.mean(v, axis=-1, keepdims=True)
        var = jnp.mean((v - mu) ** 2, axis=-1, keepdims=True)
        return g * (v - mu) / jnp.sqrt(var + 1e-5)

    def f(inp):
        b, t, _ = inp.shape
        h = inp
        for blk in blocks:
            q = (h @ blk["wq"]).reshape(b, t, n_heads, hd).transpose(0, 2, 1, 3)
            kk = (h @ blk["wk"]).reshape(b, t, n_heads, hd).transpose(0, 2, 1, 3)
            v = (h @ blk["wv"]).reshape(b, t, n_heads, hd).transpose(0, 2, 1, 3)
            scores = jnp.einsum("bhqd,bhkd->bhqk", q, kk) * blk["scale"]
            attn = jax.nn.softmax(scores, axis=-1)
            ctx = jnp.einsum("bhqk,bhkd->bhqd", attn, v)
            ctx = ctx.transpose(0, 2, 1, 3).reshape(b, t, d_model)
            h = ln(h + (ctx @ blk["wo"]), g1)
            ff = jax.nn.gelu(h @ blk["w1"]) @ blk["w2"]
            h = ln(h + ff, g2)
        return h

    x = jnp.zeros(spec["input_shape"], dtype=jnp.float32)
    return f, x, len(blocks)


def build_model(name: str, seed: int):
    """按模型名构造 JAX 模型，返回 (fn, input, spec)。"""
    import jax
    import jax.numpy as jnp
    import jax.lax as jax_lax

    spec = MODELS.get(name)
    if spec is None:
        raise SystemExit("暂不支持的模型: %s（可用: %s）"
                         % (name, ", ".join(sorted(MODELS))))

    key = jax.random.PRNGKey(seed)
    kx, kw = jax.random.split(key)
    if spec["kind"] == "cnn":
        f, x, nparam = _make_cnn(jax, jnp, jax_lax, kw, spec)
    elif spec["kind"] == "transformer":
        f, x, nparam = _make_transformer(jax, jnp, kw, spec)
    else:
        raise SystemExit("未知的模型类型: %s" % spec["kind"])
    # 输入用固定 key 的随机张量（不是全零 —— 避免编译器常量折叠掉整张图）
    x = jax.random.normal(kx, spec["input_shape"], dtype=jnp.float32)
    return f, x, spec


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenCuda E3 · JAX 模型运行器")
    ap.add_argument("--model", default="cnn")
    ap.add_argument("--framework", default="jax")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--profile", action="store_true",
                    help="**PyTorch 专属**，对 JAX 不适用 —— 这里只提示后忽略")
    ap.add_argument("--profile-only", action="store_true", help="同上，不适用")
    ap.add_argument("--allow-no-interposer", action="store_true",
                    help="没有 LD_PRELOAD 拦截器时也继续跑（nsys 采集时用）")
    args = ap.parse_args()

    if args.profile or args.profile_only:
        print("[model_runner_jax] --profile 是 PyTorch 专属（op 级 dtype / shape），"
              "对 JAX 不适用 —— 已跳过", file=sys.stderr)

    os.makedirs(args.out_dir, exist_ok=True)
    stem = "%s-%s" % (args.model, args.framework)

    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    import jax

    print("[model_runner_jax] jax=%s jaxlib=%s" % (jax.__version__, jax.lib.__version__))
    try:
        devices = jax.devices("gpu")
    except RuntimeError as exc:
        print("[model_runner_jax] 没有可用 GPU: %s" % exc, file=sys.stderr)
        return 3
    if not devices:
        print("[model_runner_jax] 没有可用 GPU —— 调用图会是空的", file=sys.stderr)
        return 3
    print("[model_runner_jax] gpu=%s" % devices[0].device_kind)

    fn, x, spec = build_model(args.model, args.seed)
    shape = list(x.shape)
    shape[0] = args.batch
    if args.batch != 1:
        x = jax.random.normal(jax.random.PRNGKey(args.seed + 1), shape, dtype=x.dtype)

    device = devices[0]
    jitted = jax.jit(fn, device=device)

    # ── 预热：XLA 编译、显存池建立、cuBLAS/cuDNN handle 创建 ────────────────
    for _ in range(args.warmup):
        jitted(x).block_until_ready()

    interposer = _interposer()
    if interposer is None:
        if not args.allow_no_interposer:
            print("[model_runner_jax] 未检测到调用图拦截器（LD_PRELOAD 未生效？）",
                  file=sys.stderr)
            return 4
        print("[model_runner_jax] 无拦截器（按 --allow-no-interposer 继续）", file=sys.stderr)

    # 快照 1：模型加载完成、推理开始之前
    pre_path = os.path.join(args.out_dir, stem + ".interposer.pre.json")
    if interposer is not None:
        interposer.opencuda_callgraph_dump(pre_path.encode())

    # 测量区间：一次完整推理
    t0 = time.monotonic()
    try:
        y = jitted(x)
        y.block_until_ready()
    except Exception as exc:                              # noqa: BLE001 —— 失败也留现场
        if interposer is not None:
            interposer.opencuda_callgraph_dump(
                os.path.join(args.out_dir, stem + ".interposer.failed.json").encode())
        print("[model_runner_jax] 推理失败，已留下拦截器快照: %s" % exc, file=sys.stderr)
        raise
    elapsed = time.monotonic() - t0

    # 快照 2：一次推理结束之后（= 一次模型运行：加载 + 推理）
    post_path = os.path.join(args.out_dir, stem + ".interposer.json")
    if interposer is not None:
        rc = interposer.opencuda_callgraph_dump(post_path.encode())
        if rc != 0:
            print("[model_runner_jax] 拦截器快照写出失败 rc=%d" % rc, file=sys.stderr)
            return 5
        print("[model_runner_jax] 测量区间 %.3f s" % elapsed)
        print("[model_runner_jax] 快照: pre=%s  post=%s（一次模型运行）" % (pre_path, post_path))
    else:
        print("[model_runner_jax] 测量区间 %.3f s（无拦截器）" % elapsed)

    weight_info = dict(spec)
    weight_info["seed"] = args.seed
    weight_info["url"] = None
    weight_info["note"] = "手搭模型：权重由固定 PRNGKey 生成，不需要下载"

    run_meta = {
        "schema": "opencuda.callgraph.run/1",
        "model": args.model,
        "framework": args.framework,
        "jax_version": jax.__version__,
        "jaxlib_version": jax.lib.__version__,
        "gpu": devices[0].device_kind,
        "device": str(device),
        "batch": args.batch,
        "iters": args.iters,
        "warmup": args.warmup,
        "seed": args.seed,
        "x64_enabled": bool(jax.config.jax_enable_x64),
        "measured_seconds": elapsed,
        "weights": weight_info,
        "input_shape": shape,
        "output_shape": list(y.shape),
        "interposer_json": os.path.basename(post_path),
        "interposer_pre_json": os.path.basename(pre_path),
    }
    with open(os.path.join(args.out_dir, stem + ".run.json"), "w", encoding="utf-8") as fh:
        json.dump(run_meta, fh, indent=2, ensure_ascii=False)
    print("[model_runner_jax] 完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
