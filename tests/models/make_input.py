#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""确定性输入张量生成器 —— OpenCuda · E5 官方基线复现。

为什么不用 ``numpy.random`` / ``torch.manual_seed`` 直接生成随机张量？
------------------------------------------------------------------
随机数流的**逐字节稳定性在库版本之间不保证**（NumPy 对 ``Generator`` 明确
声明过流可能变化；PyTorch 的 CPU RNG 也只承诺「同一版本内」一致）。
基线资产的价值恰恰在于「换台机器、换个库版本还能得到同一个输入」，
所以这里的像素流由 **SHA-256 计数器流**导出：

    bytes[i] = SHA256(f"{seed}:{counter}") 串接后取前 n 字节

该构造只用标准库 ``hashlib``，**与 numpy / torch / Pillow 的版本无关**，
且完全由 ``seed`` 决定。

预处理走 torchvision 官方 ``ResNet50_Weights.IMAGENET1K_V1.transforms()``
（Resize 256 → CenterCrop 224 → ToTensor → Normalize），与官方 eval 口径一致；
生成结果记录 sha256，任何漂移都能被立刻发现。

本模块既是可导入的库，也是 CLI：
    python make_input.py --input-id synthetic_noise --out /tmp/x.npy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Dict, Optional

import numpy as np
from PIL import Image

# ── 常量（与 resnet50_imagenet1k_v1.json 保持一致）──────────────────────────
DEFAULT_SEED = 20261201
DEFAULT_BASE_SIZE = (256, 256)  # 高、宽；与官方 transforms 的 resize_size 对齐
IMAGE_MODES = ("RGB",)


# ── 种子 → 字节流（与库版本无关的确定性构造）───────────────────────────────
def seeded_bytes(n: int, seed: int) -> bytes:
    """返回长度为 ``n`` 的确定性字节流，完全由 ``seed`` 决定。

    使用 SHA-256 计数器流：``SHA256(f"{seed}:{counter}")`` 依次拼接后截断。
    只依赖标准库 ``hashlib`` —— 跨 numpy / torch / Python 版本逐字节稳定。
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    out = bytearray()
    counter = 0
    seed_part = str(seed).encode("utf-8")
    while len(out) < n:
        out += hashlib.sha256(seed_part + b":" + str(counter).encode("ascii")).digest()
        counter += 1
    return bytes(out[:n])


def synthetic_image(seed: int = DEFAULT_SEED,
                    size: tuple = DEFAULT_BASE_SIZE) -> Image.Image:
    """由种子生成一张确定性的 RGB「噪声照片」（尺寸为高 x 宽）。"""
    height, width = size
    raw = seeded_bytes(height * width * 3, seed)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
    return Image.fromarray(arr, mode="RGB")


# ── 外部图片资产 ───────────────────────────────────────────────────────────
def load_image(path: str) -> Image.Image:
    """读取外部图片并转成 RGB（不改变像素，只统一通道数）。"""
    with Image.open(path) as im:
        return im.convert("RGB")


# ── 预处理（走 torchvision 官方 transforms）─────────────────────────────────
def build_transform():
    """返回 torchvision 官方 ResNet50 IMAGENET1K_V1 的预处理流水线。"""
    from torchvision.models import ResNet50_Weights

    return ResNet50_Weights.IMAGENET1K_V1.transforms()


def preprocess(image: Image.Image):
    """把 PIL Image 过一遍官方预处理，返回 ``(1,3,224,224)`` 的 float32 张量。"""
    import torch

    return build_transform()(image).unsqueeze(0).contiguous()


# ── 输入构造 ───────────────────────────────────────────────────────────────
def build_input(input_id: str, seed: int = DEFAULT_SEED,
                model_cache: Optional[str] = None) -> Image.Image:
    """按 input_id 构造原始 PIL Image。"""
    if input_id == "synthetic_noise":
        return synthetic_image(seed=seed)
    if input_id == "dog":
        cache = model_cache or os.environ.get(
            "OPENCUDA_MODEL_CACHE", os.path.expanduser("~/.cache/opencuda/models"))
        path = os.path.join(cache, "dog.jpg")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"缺少示例图 {path}\n"
                f"请先执行：bash tests/models/download_weights.sh")
        return load_image(path)
    raise ValueError(f"未知 input_id: {input_id!r}")


def build_tensor(input_id: str, seed: int = DEFAULT_SEED,
                 model_cache: Optional[str] = None):
    """构造并返回预处理后的输入张量（CPU, float32）。"""
    import torch

    img = build_input(input_id, seed=seed, model_cache=model_cache)
    return preprocess(img)


def tensor_sha256(tensor) -> str:
    """张量的 sha256（fp32 小端字节序，x86_64 上即 numpy 的原生字节序）。"""
    import torch

    if isinstance(tensor, torch.Tensor):
        arr = tensor.detach().to("cpu").contiguous().numpy()
    else:
        arr = np.ascontiguousarray(tensor)
    return hashlib.sha256(arr.astype("<f4", copy=False).tobytes()).hexdigest()


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ── CLI ─────────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    default_spec = os.path.join(here, "resnet50_imagenet1k_v1.json")

    ap = argparse.ArgumentParser(
        description="生成 OpenCuda E5 基线的确定性输入张量")
    ap.add_argument("--spec", default=default_spec, help="模型规格 JSON")
    ap.add_argument("--input-id", default=None,
                    help="输入 id（默认：规格里列的全部）")
    ap.add_argument("--seed", type=int, default=None, help="覆盖规格里的 seed")
    ap.add_argument("--model-cache", default=None, help="外部图片资产缓存目录")
    ap.add_argument("--out", default=None, help="把张量存成 .npy（可选）")
    ap.add_argument("--print-sha256", action="store_true",
                    help="只打印输入张量的 sha256")
    args = ap.parse_args(argv)

    with open(args.spec, "r", encoding="utf-8") as fh:
        spec = json.load(fh)

    seed = args.seed if args.seed is not None else int(spec.get("seed", DEFAULT_SEED))
    ids = [args.input_id] if args.input_id else [i["id"] for i in spec["inputs"]]

    for iid in ids:
        tensor = build_tensor(iid, seed=seed, model_cache=args.model_cache)
        digest = tensor_sha256(tensor)
        if args.print_sha256:
            print(f"{iid} {digest}")
        else:
            print(f"[{iid}] shape={tuple(tensor.shape)} dtype={tensor.dtype} "
                  f"seed={seed} sha256={digest}")
            print(f"    min={tensor.min().item():.6f} max={tensor.max().item():.6f} "
                  f"mean={tensor.mean().item():.6f}")
        if args.out:
            np.save(args.out, tensor.numpy())
            print(f"    saved -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
