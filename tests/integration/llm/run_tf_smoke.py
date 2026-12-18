#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase-E-F · run_tf_smoke.py —— TensorFlow 框架端到端冒烟运行器（TF-cu13 解锁后）。

背景：TF 2.22 默认 wheel = CUDA 12（.so.12 soname，与 OpenCuda CUDA 13 目标不匹配 →
E2E-F 定界报告判阻塞）；2026-12-18 官方发布 **tensorflow-cuda13**（CUDA 13.0 + cuDNN 9.12）
→ 阻塞解除。本运行器验证 TF-cu13 在 OpenCuda 产物上：
  ① 可加载可执行（CUDA 13 soname 匹配）；
  ② 钩子计数（TF 走传统 cuBLAS/cuDNN 路径 → 预期命中，vs XLA 绕过）；
  ③ 输出有限合理（sha256 落盘供 A/B 对比）。

方法论对齐 run_jax_smoke.py / run_qwen35.py（钩子快照差值 + lib_evidence + 确定性）。

用法（p0_llm_cycle.sh 标准接口；--model-dir 占位忽略）：
  python run_tf_smoke.py --phase-tag A --model-dir <ignored> --out-dir <dir> [--dtype fp32|bf16]
"""
from __future__ import annotations
import argparse, ctypes, hashlib, json, os, sys, time

SEED = 0
CARRIER_SONAMES = ["libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13", "libcudnn.so.9"]

HOOK_CANDIDATES = {
    "libcublasLt.so.13": ["opencuda_gemm_half_launch_count", "opencuda_gemm_bf16_launch_count",
        "opencuda_gemm_half_gemv_count", "opencuda_cublaslt_admit_local_count",
        "opencuda_cublaslt_admit_reject_count"],
    "libcublas.so.13": ["opencuda_cublas_gemm_half_launch_count", "opencuda_cublas_gemm_bf16_launch_count",
        "opencuda_cublas_gemm_half_gemv_count", "opencuda_cublas_gemmex_admit_local_count",
        "opencuda_cublas_gemmex_admit_reject_count"],
    "libcudnn.so.9": ["opencuda_cudnn_conv_own_count", "opencuda_cudnn_conv_forward_count",
        "opencuda_cudnn_conv_fail_count"],
}

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 22), b""): h.update(c)
    return h.hexdigest()

def _maps_paths():
    found = {s: [] for s in CARRIER_SONAMES}
    try:
        with open("/proc/self/maps") as fh:
            for line in fh:
                for s in CARRIER_SONAMES:
                    if s in line:
                        p = line.rstrip("\n").split(" ")[-1]
                        if p.startswith("/") and p not in found[s]: found[s].append(p)
    except OSError: pass
    return found

def _pick(paths):
    for p in paths:
        if "site-packages" in p: return p
    return paths[0] if paths else None

def read_observability():
    out = {"hooks_available": False, "counts": {}, "lib_evidence": {}}
    maps = _maps_paths(); out["maps_paths"] = maps
    ev = {}
    for s, paths in maps.items():
        rows = []
        for p in paths:
            try:
                h = hashlib.sha256()
                with open(p, "rb") as fh:
                    for c in iter(lambda: fh.read(1 << 22), b""): h.update(c)
                rows.append({"path": p, "sha256": h.hexdigest()})
            except OSError as e: rows.append({"path": p, "error": str(e)})
        if rows: ev[s] = rows
    out["lib_evidence"] = ev
    for soname, names in HOOK_CANDIDATES.items():
        p = _pick(maps.get(soname, []))
        if not p: continue
        try: lib = ctypes.CDLL(p, mode=os.RTLD_NOW | os.RTLD_LOCAL)
        except OSError as e: out["counts"][soname] = {"error": str(e)}; continue
        c = {}
        for nm in names:
            fn = getattr(lib, nm, None)
            if fn is None: continue
            fn.restype = ctypes.c_ulonglong
            try: c[nm.replace("opencuda_", "")] = int(fn())
            except Exception: pass
        if c: out["hooks_available"] = True
        out["counts"][soname] = c
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase-tag", required=True)
    ap.add_argument("--model-dir", required=True)   # 占位（p0_llm_cycle.sh 标准接口）
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=0)  # 占位忽略
    ap.add_argument("--images-dir", default="")                 # 占位忽略
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    args, _extra = ap.parse_known_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    import tensorflow as tf

    print(f"[{args.phase_tag}] tf {tf.__version__}")
    gpus = tf.config.list_physical_devices("GPU")
    print(f"[{args.phase_tag}] GPU devices: {gpus}")
    if not gpus:
        print(f"[{args.phase_tag}] ✗ 无 GPU —— 冒烟失败"); sys.exit(2)

    obs_s0 = read_observability()

    # ── 确定性 mini 管线（固定种子 + 固定形状）──
    # GEMM 面（Dense → TF 传统 cuBLAS/cuBLASLt 路径）+ conv 面（conv2d → cuDNN）。
    tf.random.set_seed(SEED)
    tf_dtype = tf.float32 if args.dtype == "fp32" else tf.bfloat16

    rng = np.random.RandomState(SEED)
    x_np = rng.randn(256, 512).astype(np.float32)
    img_np = rng.randn(2, 64, 64, 1).astype(np.float32)
    w_np = (rng.randn(512, 256) * 0.04).astype(np.float32)

    x = tf.constant(x_np, dtype=tf_dtype)
    img = tf.constant(img_np, dtype=tf_dtype)
    w = tf.constant(w_np, dtype=tf_dtype)

    # conv 核（cuDNN 面）：1→1 通道 8×8
    kw = (rng.randn(8, 8, 1, 1) * 0.1).astype(np.float32)
    kern = tf.constant(kw, dtype=tf_dtype)

    with tf.device("/GPU:0"):
        def pipeline():
            h = tf.matmul(x, w)                      # GEMM 256×512×256（TF cuBLAS 路径）
            h = tf.nn.gelu(h)
            c = tf.nn.conv2d(img, kern, strides=1, padding="VALID")  # conv（TF cuDNN 路径）
            return h + tf.reduce_mean(c)

        # 预热（TF 图编译 + 分配器）
        y = pipeline()
        obs_warm = read_observability()

        # 主计算 ×3 轮
        t0 = time.perf_counter()
        acc = tf.constant(0.0, dtype=tf.float32)
        for _ in range(3):
            acc = acc + tf.cast(tf.reduce_sum(pipeline()), tf.float32)
        acc = acc.numpy()
        dt = time.perf_counter() - t0

    obs_s1 = read_observability()

    # 输出落盘（原始 float32 字节 + sha256）
    out_arr = np.asarray(acc, dtype=np.float32)
    out_path = os.path.join(args.out_dir, f"{args.phase_tag}_tf_smoke_out.f32")
    with open(out_path, "wb") as fh:
        fh.write(out_arr.tobytes())
    out_sha = sha256_file(out_path)
    out_val = float(out_arr)

    result = {
        "schema": "opencuda/phase-e-f-tf-smoke/v1",
        "phase_tag": args.phase_tag,
        "wall_s": round(time.time() - t_start, 2),
        "compute_s": round(dt, 3),
        "versions": {"tf": tf.__version__, "python": sys.version.split()[0]},
        "seed": SEED,
        "dtype": args.dtype,
        "output": {"sha256": out_sha, "value": out_val, "bytes_file": out_path},
        "observability": {
            "hooks_available_s1": obs_s1["hooks_available"],
            "counts_s0": obs_s0["counts"],
            "counts_warm": obs_warm["counts"],
            "counts_s1": obs_s1["counts"],
            "lib_evidence": obs_s1["lib_evidence"],
        },
    }
    rj = os.path.join(args.out_dir, f"{args.phase_tag}_result.json")
    with open(rj, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(f"[{args.phase_tag}] output sha256={out_sha[:16]} value={out_val:.6f} compute={dt:.3f}s")
    print(f"[{args.phase_tag}] result → {rj}")
    print(f"[{args.phase_tag}] 钩子（计量区 s1）:")
    for s, c in obs_s1["counts"].items():
        print(f"  {s}: {c}")

if __name__ == "__main__":
    main()
