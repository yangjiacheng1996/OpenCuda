#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase-E-F · run_jax_smoke.py —— JAX 框架端到端冒烟运行器（E2E-F-1a）。

目的：验证 JAX（CUDA 13 soname 匹配 OpenCuda 目标）在 OpenCuda 产物上：
  ① 可加载可执行（P0 周期替换后 dlopen 成功 + 计算完成）；
  ② 钩子计数（opencuda_cublas_gemm* admit_local > 0 = 本地路径被走）；
  ③ 输出有限合理（sha256 落盘供 A/B 对比）；
  ④ lib_evidence（/proc/self/maps 实际加载路径 + sha256）。

方法论对齐 run_qwen35.py（钩子快照差值 + lib_evidence + 确定性 + 落盘）。
**冒烟定位**：A(官方库)/B(OpenCuda) 各跑 → 对比输出 sha256；
⚠ JAX venv 库 = CUDA 13.5 系 vs 基线 13.0 系（构建版本异）→ A/B 数值差
含「库构建差」混杂（干净归因 = E2E-F-1b 钉版实验，见定界报告 §三）。

用法（p0_llm_cycle.sh 标准接口；--model-dir 占位忽略）：
  python run_jax_smoke.py --phase-tag A --model-dir <ignored> --out-dir <dir>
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

def sha256_bytes(b): return hashlib.sha256(b).hexdigest()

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
            try: rows.append({"path": p, "sha256": sha256_file(p)})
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
    ap.add_argument("--model-dir", required=True)   # 占位（p0_llm_cycle.sh 标准接口），JAX 冒烟不用
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=0)  # 占位忽略
    ap.add_argument("--images-dir", default="")                 # 占位忽略
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])  # bf16 → 打 opencuda bf16 钩子（命脉判据）
    args, _extra = ap.parse_known_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    import jax
    import jax.numpy as jnp

    print(f"[{args.phase_tag}] jax {jax.__version__} backend={jax.default_backend()} devices={jax.devices()}")
    if jax.default_backend() != "gpu":
        print(f"[{args.phase_tag}] ✗ 非 GPU backend —— 冒烟失败"); sys.exit(2)

    obs_s0 = read_observability()

    # ── 确定性 mini 管线（固定 key + 固定形状）──
    # GEMM 主面（cublas/Lt）+ **conv 面（cudnnBackendExecute = SA-0138 own-conv 本地路径）**。
    # 行使面追踪关键（E2E-F-1c）：cnn-jax 调用图实证 JAX conv 走 cudnn Backend API →
    # 本 conv 打 opencuda_cudnn_conv_own_count 钩子 = 验证 JAX conv 是否落本地 own-conv。
    # JAX conv 维度约定：lhs (N,H,W,C) 空间维 (1,2)；rhs (kH,kW,C_in,C_out) 空间维 (0,1)。
    key = jax.random.PRNGKey(SEED)
    kx, kw1, kw2, kc, ki = jax.random.split(key, 5)
    dt_j = jnp.bfloat16 if args.dtype == "bf16" else jnp.float32
    x = jax.random.normal(kx, (256, 512)).astype(dt_j)
    w1 = (jax.random.normal(kw1, (512, 512)) * 0.04).astype(dt_j)
    w2 = (jax.random.normal(kw2, (512, 256)) * 0.04).astype(dt_j)
    wc = (jax.random.normal(kc, (8, 8, 1, 1)) * 0.1).astype(dt_j)   # (kH,kW,C_in,C_out)
    img = jax.random.normal(ki, (2, 64, 64, 1)).astype(dt_j)
    print(f"[{args.phase_tag}] dtype={args.dtype} ({dt_j})")

    def gelu(t):
        return 0.5 * t * (1.0 + jnp.tanh(0.7978845608 * (t + 0.044715 * t * t)))

    def pipeline():
        h = gelu(x @ w1)          # GEMM 256×512×512
        h = gelu(h @ w2)          # GEMM 256×512×256
        c = jax.lax.conv_general_dilated(
            img, wc, window_strides=(1, 1), padding="VALID",
            dimension_numbers=("NHWC", "HWIO", "NHWC"))   # JAX 0.12 字符串布局约定（实测）
        return h + c.mean()

    # 预热（JIT 编译 + 分配器）
    y = jax.jit(pipeline)()
    jax.block_until_ready(y)
    obs_warm = read_observability()

    # 主计算 ×3 轮（累加 GEMM launch 计数）
    t0 = time.perf_counter()
    acc = jnp.zeros(())
    for _ in range(3):
        acc = acc + pipeline().sum()
    jax.block_until_ready(acc)
    dt = time.perf_counter() - t0

    obs_s1 = read_observability()

    # 输出落盘（原始 float32 字节 + sha256；不手写 npy 头——脆弱）
    out_arr = jnp.array(acc, dtype=jnp.float32)
    out_path = os.path.join(args.out_dir, f"{args.phase_tag}_jax_smoke_out.f32")
    with open(out_path, "wb") as fh:
        fh.write(out_arr.tobytes())
    out_sha = sha256_file(out_path)
    out_val = float(out_arr)

    result = {
        "schema": "opencuda/phase-e-f-jax-smoke/v1",
        "phase_tag": args.phase_tag,
        "wall_s": round(time.time() - t_start, 2),
        "compute_s": round(dt, 3),
        "versions": {"jax": jax.__version__, "python": sys.version.split()[0]},
        "seed": SEED,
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
