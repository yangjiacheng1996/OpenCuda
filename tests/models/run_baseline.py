#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""官方基线运行器 —— OpenCuda · E5 官方基线复现 / E6 第二模型基线。

职责：**在未经 OpenCuda 改动的官方 CUDA 13.0 上**跑一遍选定的模型，
把「运行指纹 + 输出摘要」落盘，作为差分测试（E4）的对照侧。

本脚本**只读**官方库：不替换、不覆盖、不修改 venv 里的任何 ``.so``。

**多模型泛化**：模型的一切事实都来自「模型规格 JSON」（``--spec``）：

* ``model.arch``        → torchvision 的构造器（``torchvision.models.<fn>``）
* ``model.weights_enum``→ torchvision 的权重枚举（``<枚举类>.<成员>``），
  **预处理参数也来自它**（``enum.transforms()``）—— 不在本脚本里写死
  任何均值/方差/插值；
* ``model.feature_point``→ 取哪一层的输出当 ``features``（见下）。

默认规格仍是 ResNet-50（保持既有用法不变）。

用法：
    # 生成基线（默认 ResNet-50）
    python run_baseline.py --out baseline/resnet50_imagenet1k_v1.json

    # 换一个模型（ViT-B/16）
    python run_baseline.py --spec vit_b16_imagenet1k_v1.json \\
                           --out baseline/vit_b16_imagenet1k_v1.json

    # 自检：复跑并与已有基线比对（官方 ↔ 官方 必须逐位一致）
    python run_baseline.py --check baseline/resnet50_imagenet1k_v1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# 不要在仓库里落下 __pycache__（tests/models/ 是白名单内的受版本控制目录）
sys.dont_write_bytecode = True

import make_input  # noqa: E402  (同目录模块)


# ── 小工具 ─────────────────────────────────────────────────────────────────
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor(t) -> str:
    """张量 sha256（fp32 小端字节序）。"""
    return make_input.tensor_sha256(t)


def stats(t) -> Dict[str, float]:
    x = t.detach().to("cpu").to(torch_float32())
    return {
        "min": float(x.min()),
        "max": float(x.max()),
        "mean": float(x.mean()),
        "std": float(x.std(unbiased=False)),
    }


def torch_float32():
    import torch
    return torch.float32


def run_cmd(cmd: List[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return (out.stdout or "") + (out.stderr or "")
    except Exception as exc:  # pragma: no cover - 环境异常路径
        return f"<unavailable: {exc}>"


# ── 运行指纹 ───────────────────────────────────────────────────────────────
def nvidia_smi_fingerprint() -> Dict[str, object]:
    """从 nvidia-smi 解析驱动 / CUDA UMD / GPU 型号与显存。"""
    raw = run_cmd(["nvidia-smi"])
    head = "\n".join(raw.splitlines()[:12])
    fp: Dict[str, object] = {"raw_head": head}

    m = re.search(r"NVIDIA-SMI\s+([0-9.]+)", raw)
    if m:
        fp["nvidia_smi_version"] = m.group(1)
    m = re.search(r"KMD Version:\s*([0-9.]+)", raw)
    if m:
        fp["driver_kmd_version"] = m.group(1)
    m = re.search(r"CUDA UMD Version:\s*([0-9.]+)", raw)
    if m:
        fp["driver_cuda_umd_version"] = m.group(1)

    q = run_cmd(["nvidia-smi",
                 "--query-gpu=name,memory.total,compute_cap,driver_version",
                 "--format=csv,noheader"])
    line = q.strip().splitlines()[0] if q.strip() else ""
    if line:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            fp["gpu_name"] = parts[0]
            fp["gpu_total_memory"] = parts[1]
            fp["gpu_compute_cap"] = parts[2]
            fp["driver_version"] = parts[3]
    return fp


def loaded_cuda_libraries() -> Dict[str, List[str]]:
    """进程实际加载的 CUDA 库路径（来自 /proc/self/maps）。

    这是「替换面」的直接证据：PyTorch 真正加载的是 **pip 落位** 的
    ``site-packages/nvidia/*/lib/``，而不是 apt 的 ``/usr/local/cuda-13.0``。
    """
    import torch  # noqa: F401  确保 CUDA 栈已加载

    replaceable: List[str] = []
    driver: List[str] = []
    seen = set()
    try:
        with open("/proc/self/maps", "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = re.search(r"(/[^\s]*\.so[^\s]*)$", line)
                if not m:
                    continue
                real = os.path.realpath(m.group(1))
                if real in seen:
                    continue
                seen.add(real)
                if "/site-packages/nvidia/" in real:
                    replaceable.append(real)
                elif "/wsl/" in real and ("libcuda" in real or "nvjit" in real
                                          or "nvvm" in real):
                    driver.append(real)
    except OSError:
        pass
    return {
        "replaceable_libs_loaded": sorted(replaceable),
        "driver_libs_loaded": sorted(driver),
    }


def fingerprint(spec: Dict, weights_path: str, seed: int,
               spec_path: str) -> Dict[str, object]:
    import torch
    import torchvision

    props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    det = spec.get("runtime", {}).get("determinism", {})

    fp: Dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_vision_cuda": torch.version.cuda,
        "torchvision_version": torchvision.__version__,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": torch.cuda.device_count(),
        "seed": seed,
        "weights_path": weights_path,
        "weights_sha256": sha256_file(weights_path),
        "spec_path": os.path.basename(spec_path),
        "spec_sha256": sha256_file(spec_path),
        # 下列字段**每次运行天然不同**（时间戳 / 采样瞬间的 GPU 状态），
        # 不属于「基线数值」的一部分 —— 比对时只看 results 里的数值指纹。
        "volatile_fields": ["generated_at_utc", "raw_head"],
        "determinism_flags": {
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_conv_fp32_precision": str(torch.backends.cudnn.conv.fp32_precision),
            "declared_in_spec": det,
        },
    }
    if props is not None:
        fp["gpu_name"] = props.name
        fp["gpu_total_memory_mib"] = props.total_memory // (1024 * 1024)
        fp["gpu_compute_cap"] = f"sm_{props.major}{props.minor}"
        fp["gpu_multiprocessors"] = props.multi_processor_count
    fp.update(nvidia_smi_fingerprint())
    fp.update(loaded_cuda_libraries())
    return fp


# ── 确定性设置 ─────────────────────────────────────────────────────────────
def configure_determinism(spec: Dict) -> Dict[str, object]:
    """按规格固定数值策略，并返回实际生效的标志位（写进指纹）。"""
    import torch

    det = spec.get("runtime", {}).get("determinism", {})
    torch.manual_seed(int(spec.get("seed", 0)))
    torch.cuda.manual_seed_all(int(spec.get("seed", 0)))

    torch.backends.cudnn.benchmark = bool(det.get("cudnn_benchmark", False))
    torch.backends.cudnn.deterministic = bool(det.get("cudnn_deterministic", True))
    torch.backends.cudnn.allow_tf32 = bool(det.get("cudnn_allow_tf32", False))
    torch.backends.cuda.matmul.allow_tf32 = bool(det.get("matmul_allow_tf32", False))

    # torch ≥ 2.9 的新接口：conv 的 fp32 精度策略（"ieee" / "tf32" / "bf16"）
    precision = det.get("cudnn_conv_fp32_precision")
    applied_precision = None
    if precision is not None and hasattr(torch.backends.cudnn.conv, "fp32_precision"):
        try:
            torch.backends.cudnn.conv.fp32_precision = precision
            applied_precision = str(torch.backends.cudnn.conv.fp32_precision)
        except Exception as exc:  # pragma: no cover
            applied_precision = f"<set failed: {exc}>"

    return {
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_conv_fp32_precision": applied_precision,
    }


# ── 模型 ───────────────────────────────────────────────────────────────────
#
# 特征抽取点：每个架构取「哪一层的输出」作为 features。
#
# features 的作用是**定位首个发散层**：logits 相同不代表中间层相同。
#
#   resnet50 → avgpool 之后的 2048 维（形状 (1, 2048, 1, 1)）
#   vit_b_16 → encoder 之后的 CLS token（形状 (1, 768)）
#
# 规格里可以用 model.feature_point 显式覆盖（架构表只是默认值）。
FEATURE_POINTS = {
    "resnet50": "avgpool",
    "vit_b_16": "encoder_cls",
}


def resolve_weights_enum(spec: Dict):
    """把 ``model.weights_enum``（``<枚举类>.<成员>``）解析成 torchvision 的权重枚举。

    例：``"ViT_B_16_Weights.IMAGENET1K_V1"`` → ``ViT_B_16_Weights.IMAGENET1K_V1``。
    """
    import torchvision.models as tvm

    raw = spec.get("model", {}).get("weights_enum")
    if not raw or "." not in raw:
        raise ValueError("规格缺少 model.weights_enum（应为 <枚举类>.<成员>）")
    cls_name, _, member = raw.partition(".")
    cls = getattr(tvm, cls_name, None)
    if cls is None:
        raise ValueError("torchvision 里没有权重枚举 %s" % cls_name)
    enum = getattr(cls, member, None)
    if enum is None:
        raise ValueError("权重枚举 %s 里没有成员 %s" % (cls_name, member))
    return enum


def resolve_builder(spec: Dict):
    """把 ``model.arch``（``torchvision.models.<fn>``）解析成 torchvision 的构造器。"""
    import torchvision.models as tvm

    arch = spec.get("model", {}).get("arch", "")
    name = arch.rsplit(".", 1)[-1]
    fn = getattr(tvm, name, None)
    if fn is None:
        raise ValueError("torchvision 里没有构造器 %s（arch=%s）" % (name, arch))
    return fn


def feature_point_of(spec: Dict) -> str:
    """确定 ``features`` 的抽取点（规格优先，其次架构表）。"""
    model_spec = spec.get("model", {})
    point = model_spec.get("feature_point")
    if point:
        return point
    name = model_spec.get("arch", "").rsplit(".", 1)[-1]
    point = FEATURE_POINTS.get(name)
    if point is None:
        raise ValueError(
            "未知架构 %r —— 无法确定 features 抽取点；"
            "请在规格里显式写 model.feature_point" % model_spec.get("arch"))
    return point


def build_transform(spec: Dict):
    """返回规格对应的 torchvision 官方预处理流水线。

    参数（resize / crop / 插值 / mean / std）**全部**来自
    ``spec["model"]["weights_enum"]`` 指向的官方枚举的 ``transforms()`` ——
    本脚本不写死任何数值，避免「凭记忆写预处理参数」。
    """
    return resolve_weights_enum(spec).transforms()


def build_input_tensor(spec: Dict, input_id: str, seed: int,
                        model_cache: Optional[str] = None):
    """按规格构造输入张量（CPU, float32）。

    * 合成图：尺寸取规格里的 ``base_size``（与官方 transforms 的 resize_size 对齐）
    * 图片资产：交给 ``make_input``（它负责缓存路径与「文件缺失」的提示）
    * 预处理：走**规格对应的**官方 ``transforms()``
    """
    entry = next((i for i in spec.get("inputs", []) if i["id"] == input_id), {})
    kind = entry.get("kind")
    if kind == "synthetic":
        size = tuple(entry.get("base_size") or make_input.DEFAULT_BASE_SIZE)
        img = make_input.synthetic_image(seed=seed, size=size)
    else:
        img = make_input.build_input(input_id, seed=seed, model_cache=model_cache)
    return build_transform(spec)(img).unsqueeze(0).contiguous()


def load_model(spec: Dict, device: str, weights_path: Optional[str] = None):
    """按规格加载模型，返回 (model, categories, 权重路径)。"""
    enum = resolve_weights_enum(spec)
    builder = resolve_builder(spec)
    model = builder(weights=enum).eval().to(device)

    # 权重实际落盘位置（torchvision 会校验 hash 前缀；这里再核一次完整 sha256）
    path = weights_path
    if path is None:
        from torch.hub import get_dir
        path = os.path.join(get_dir(), "checkpoints",
                            os.path.basename(enum.url))
    return model, enum.meta["categories"], path


def forward_capture(model, x, feature_point: str):
    """前向一次，同时按特征抽取点抓取中间特征。

    * ``avgpool``      —— ResNet-50：avgpool 的输出（1, 2048, 1, 1）
    * ``encoder_cls``  —— ViT-B/16：encoder 输出 (N, 1+16*16, 768) 的 CLS token → (N, 768)
    """
    import torch

    captured = {}

    if feature_point == "avgpool":
        def hook(_module, _inp, out):
            captured["features"] = out.detach()
        handle = model.avgpool.register_forward_hook(hook)
    elif feature_point == "encoder_cls":
        def hook(_module, _inp, out):
            captured["features"] = out.detach()[:, 0, :]
        handle = model.encoder.register_forward_hook(hook)
    else:
        raise ValueError("未知的特征抽取点: %r" % feature_point)

    try:
        with torch.no_grad():
            logits = model(x)
    finally:
        handle.remove()
    return logits, captured.get("features")


def topk_summary(logits, categories, k: int = 5) -> List[Dict]:
    import torch

    probs = torch.softmax(logits.to("cpu").float(), dim=1)[0]
    vals, idx = probs.topk(k)
    out = []
    for rank, (v, i) in enumerate(zip(vals.tolist(), idx.tolist()), start=1):
        out.append({
            "rank": rank,
            "index": i,
            "class": categories[i],
            "probability": v,
            "logit": float(logits[0, i].item()),
        })
    return out


# ── 容差 ───────────────────────────────────────────────────────────────────
def _soname_of(path: str) -> str:
    """从库路径取 soname（basename）。"""
    return os.path.basename(path)


def resolve_tolerance(spec: Dict, explicit: Optional[str],
                      loaded_libs: Optional[List[str]] = None) -> Dict[str, object]:
    """容差口径：**E4 的 ``tests/differential/tolerance.json`` 是权威**。

    E4 的 schema（``opencuda/differential-tolerance/v1``）要点：
      - ``rules.numeric.mode`` = ``abs<=atol+rtol*|reference|``（本脚本的实现与此逐字一致）
      - ``defaults.numeric``     = 全局数值默认
      - ``libraries.<soname>.numeric`` / ``.symbols.<sym>.numeric`` = 逐库逐符号
      - ``rules.error_code.mode`` = ``exact``

    本函数做三件事：
      1. 优先读取 E4 的文件（``--tolerance`` 显式指定 → 仓库内默认路径 → 规格内兜底）；
      2. 用**本次运行实际加载的库**（证据来自指纹里的 ``replaceable_libs_loaded``）
         反查 E4 的逐库容差，算出「模型级」容差的上界依据；
      3. 若 E4 未来在文件里加了 ``models.<id>`` 段，则**直接采用**（前向兼容，
         届时 ``values`` 会自动以 E4 为准，无需改动本文件）。

    返回值里的 ``library_alignment`` 是「E4 的逐库容差」与「本模型的端到端容差」
    之间的**可追溯对照** —— 这是 E5 与 E4 的口径对齐凭证。
    """
    default = dict(spec.get("tolerance", {}).get("default", {}))

    candidates: List[str] = []
    if explicit:
        candidates.append(explicit)
    root = os.path.abspath(os.path.join(HERE, "..", ".."))
    candidates.append(os.path.join(root, "tests", "differential", "tolerance.json"))

    cfg = None
    source = "<spec default>"
    for path in candidates:
        if path and os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    cfg = json.load(fh)
                source = path
                break
            except (OSError, json.JSONDecodeError):
                continue

    if cfg is None:
        return {"source": source, "values": default, "library_alignment": None}

    # ① E4 若已提供模型级条目 → 直接采用
    model_entry = None
    if isinstance(cfg.get("models"), dict):
        model_entry = cfg["models"].get(spec.get("id"))
    if model_entry is None:
        model_entry = cfg.get(spec.get("id"))
    values = dict(default)
    if isinstance(model_entry, dict):
        values.update(model_entry)

    # ② 逐库容差 → 本次运行实际加载的库
    libraries = cfg.get("libraries") or {}
    involved: Dict[str, Dict] = {}
    unmapped: List[str] = []
    for lib in (loaded_libs or []):
        soname = _soname_of(lib)
        entry = libraries.get(soname)
        if entry is None:
            unmapped.append(soname)
            continue
        num = entry.get("numeric")
        if isinstance(num, dict):
            involved[soname] = {"rtol": float(num.get("rtol", 0.0)),
                                "atol": float(num.get("atol", 0.0)),
                                "level": "library"}
        # 逐符号里更宽的档位也要计入（E4 把 memcpy 放宽到 atol=1e-3）
        for sym, sym_cfg in (entry.get("symbols") or {}).items():
            snum = (sym_cfg or {}).get("numeric")
            if not isinstance(snum, dict):
                continue
            r, a = float(snum.get("rtol", 0.0)), float(snum.get("atol", 0.0))
            cur = involved.get(soname)
            if cur is None or r > cur["rtol"] or a > cur["atol"]:
                involved[soname] = {"rtol": max(r, cur["rtol"] if cur else 0.0),
                                    "atol": max(a, cur["atol"] if cur else 0.0),
                                    "level": f"symbol:{sym}"}

    effective = {"rtol": 0.0, "atol": 0.0}
    for v in involved.values():
        effective["rtol"] = max(effective["rtol"], v["rtol"])
        effective["atol"] = max(effective["atol"], v["atol"])

    return {
        "source": source,
        "values": values,
        "library_alignment": {
            "rule_numeric_mode": (cfg.get("rules") or {}).get("numeric", {}).get("mode"),
            "rule_error_code_mode": (cfg.get("rules") or {}).get("error_code", {}).get("mode"),
            "defaults_numeric": (cfg.get("defaults") or {}).get("numeric"),
            "involved_libraries": involved,
            "unmapped_sonames": sorted(set(unmapped)),
            "effective_numeric": effective,
            "note": ("模型级容差的依据：取 E4 对「本次运行实际加载的库」给出的最宽档位；"
                     "端到端模型会跨 ~50 层累积，因此模型级数值档位不严于该上界。"),
        },
    }


# ── 比对 ───────────────────────────────────────────────────────────────────
def compare_tensors(got, ref, rtol: float, atol: float):
    """返回 (通过?, 最大绝对误差, 最大相对误差, 首个越界索引)。"""
    import torch

    d = (got.to("cpu").double() - ref.to("cpu").double()).abs()
    denom = ref.to("cpu").double().abs().clamp_min(1e-12)
    rel = d / denom
    ok = bool(torch.all(d <= atol + rtol * ref.to("cpu").double().abs()))
    idx = int(torch.argmax(d)) if d.numel() else -1
    return ok, float(d.max()) if d.numel() else 0.0, float(rel.max()) if d.numel() else 0.0, idx


def check_against_baseline(new: Dict, baseline_path: str, tol: Dict) -> Dict:
    """官方 ↔ 官方 复跑自检：默认要求 **逐位一致**。"""
    with open(baseline_path, "r", encoding="utf-8") as fh:
        ref = json.load(fh)

    report: Dict[str, object] = {"baseline": baseline_path, "inputs": {}}
    all_ok = True
    for iid, cur in new["results"].items():
        old = ref.get("results", {}).get(iid)
        if old is None:
            report["inputs"][iid] = {"ok": False, "reason": "baseline 缺少该输入"}
            all_ok = False
            continue
        entry: Dict[str, object] = {}
        for key in ("logits", "features"):
            c, o = cur[key], old[key]
            same_sha = (c["sha256"] == o["sha256"])
            entry[key] = {"bit_identical": same_sha,
                          "sha256": c["sha256"],
                          "baseline_sha256": o["sha256"]}
            if not same_sha:
                all_ok = False
        c1 = cur["top5"][0] if cur.get("top5") else None
        o1 = old.get("top5", [None])[0] if old.get("top5") else None
        if c1 and o1:
            entry["top1_class"] = {"new": c1["class"], "baseline": o1["class"],
                                    "match": c1["index"] == o1["index"]}
            if c1["index"] != o1["index"]:
                all_ok = False
        report["inputs"][iid] = entry

    report["tolerance_source"] = tol.get("source")
    report["official_rerun_expects"] = "bit-exact (rtol=0, atol=0)"
    report["ok"] = all_ok
    return report


# ── 主流程 ─────────────────────────────────────────────────────────────────
def run(spec: Dict, device: str, model_cache: Optional[str],
        spec_path: str) -> Dict:
    import torch

    flags = configure_determinism(spec)
    seed = int(spec.get("seed", make_input.DEFAULT_SEED))

    model, categories, weights_path = load_model(spec, device)
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"权重不存在：{weights_path}\n请先执行：bash tests/models/download_weights.sh")

    feature_point = feature_point_of(spec)

    results: Dict[str, Dict] = {}
    input_meta: Dict[str, Dict] = {}

    for spec_input in spec["inputs"]:
        iid = spec_input["id"]
        iseed = int(spec_input.get("seed") if spec_input.get("seed") is not None else seed)
        x_cpu = build_input_tensor(spec, iid, seed=iseed, model_cache=model_cache)
        x = x_cpu.to(device)

        logits, features = forward_capture(model, x, feature_point)

        results[iid] = {
            "input_sha256": sha256_tensor(x_cpu),
            "input_shape": list(x_cpu.shape),
            "input_dtype": str(x_cpu.dtype).replace("torch.", ""),
            "input_seed": iseed,
            "input_mean": float(x_cpu.mean()),
            "input_std": float(x_cpu.std(unbiased=False)),
            "logits": {
                "shape": list(logits.shape),
                "sha256": sha256_tensor(logits),
                **stats(logits),
            },
            "features": ({
                "shape": list(features.shape),
                "sha256": sha256_tensor(features),
                **stats(features),
            } if features is not None else None),
            "top5": topk_summary(logits, categories, k=5),
        }
        input_meta[iid] = {
            "kind": spec_input.get("kind"),
            "seed": iseed,
            "purpose": spec_input.get("purpose"),
            "asset": spec_input.get("asset"),
        }
        del x, x_cpu, logits, features
        torch.cuda.empty_cache()

    fp = fingerprint(spec, weights_path, seed, spec_path)
    fp["determinism_flags"]["applied"] = flags

    return {
        "schema": "opencuda.baseline.result/1",
        "id": spec.get("id"),
        "title": spec.get("title"),
        "milestone": spec.get("milestone"),
        "side": "official",              # 对照侧 = 未被 OpenCuda 改动的官方 CUDA
        "baseline_kind": "official_cuda_13.0",
        "model": {
            "arch": spec.get("model", {}).get("arch"),
            "weights_enum": spec.get("model", {}).get("weights_enum"),
            "feature_point": feature_point,
        },
        "fingerprint": fp,
        "inputs_meta": input_meta,
        "results": results,
        "tolerance": spec.get("tolerance"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="OpenCuda E5 · 官方 CUDA 13.0 基线运行器")
    ap.add_argument("--spec", default=os.path.join(HERE, "resnet50_imagenet1k_v1.json"),
                    help="模型规格 JSON（默认 ResNet-50 那份）")
    ap.add_argument("--out", default=None, help="基线输出 JSON 路径")
    ap.add_argument("--check", default=None,
                    help="与该基线文件比对（官方 ↔ 官方，要求逐位一致）")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--model-cache", default=None)
    ap.add_argument("--tolerance", default=None,
                    help="E4 的 tolerance.json 路径（默认自动探测）")
    ap.add_argument("--print", dest="do_print", action="store_true",
                    help="把结果摘要打到 stdout")
    args = ap.parse_args(argv)

    with open(args.spec, "r", encoding="utf-8") as fh:
        spec = json.load(fh)

    import torch
    if not torch.cuda.is_available():
        print("ERROR: CUDA 不可用 —— 这不是官方基线运行环境", file=sys.stderr)
        return 2

    result = run(spec, args.device, args.model_cache, os.path.abspath(args.spec))

    # 容差要在跑完之后解析：需要「本次实际加载了哪些库」作为反查 E4 逐库容差的依据
    loaded = result["fingerprint"].get("replaceable_libs_loaded") or []
    tol = resolve_tolerance(spec, args.tolerance, loaded)
    result["tolerance_resolved"] = tol

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False, sort_keys=False)
            fh.write("\n")
        print(f"[OK] 基线已写入：{args.out}")

    if args.do_print or not args.out:
        for iid, r in result["results"].items():
            print(f"--- {iid} ---")
            print(f"  input sha256 : {r['input_sha256']}")
            print(f"  logits sha256: {r['logits']['sha256']}")
            for t in r["top5"]:
                print(f"   #{t['rank']} {t['class']:<24} p={t['probability']:.6f}")

    if args.check:
        report = check_against_baseline(result, args.check, tol)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if not report["ok"]:
            print("[FAIL] 与基线不一致（官方 ↔ 官方 本应逐位一致）", file=sys.stderr)
            return 1
        print("[OK] 与基线逐位一致")

    return 0


if __name__ == "__main__":
    sys.exit(main())
