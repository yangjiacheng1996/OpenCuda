#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenCuda · E3 · 「框架 op → CUDA 库符号」映射表

**这是启发式映射，不是官方契约。** 它的作用是把 PyTorch profiler 观测到的
op 级 dtype / shape 挂到覆盖率矩阵的**库符号**行上，让 `dtypes` / `shapes` 两列有据可依。

依据
----
* 公开文档与 PyTorch 公开实现的算子分派规则：
  * 卷积 → cuDNN；矩阵乘 → cuBLAS / cuBLASLt；张量拷贝 → CUDA Runtime memcpy；
    逐元素 / 归约类自定义 kernel → CUDA Runtime `cudaLaunchKernel`；
* 每条映射都在 `docs/callgraph/<model>-<framework>.json` 的 `op_attribution` 字段里留痕，
  PM 可以逐条复核或改写。

维护规则：改映射 → 同步更新 `docs/callgraph/README.md` 的映射表一节。
"""

from __future__ import annotations

from typing import Dict, List

# 符号 → 贡献它的框架 op 前缀（op 名以 "aten::" 开头）
SYMBOL_OPS: Dict[str, List[str]] = {
    # ---- CUDA Runtime：显存管理 ----
    "cudaMalloc": ["aten::empty", "aten::empty_strided", "aten::zeros", "aten::ones",
                   "aten::randn", "aten::rand", "aten::full", "aten::new_empty"],
    "cudaFree": ["aten::empty", "aten::zeros", "aten::empty_strided"],
    "cudaMallocHost": ["aten::pin_memory"],
    "cudaHostRegister": ["aten::pin_memory"],
    "cudaHostAlloc": ["aten::pin_memory"],
    # ---- CUDA Runtime：数据搬运 ----
    "cudaMemcpyAsync": ["aten::copy_", "aten::to", "aten::_to_copy", "aten::contiguous",
                        "aten::cat", "aten::slice", "aten::narrow", "aten::select",
                        "aten::permute", "aten::expand", "aten::view", "aten::reshape"],
    "cudaMemcpy": ["aten::copy_", "aten::to"],
    "cudaMemcpyToSymbol": ["aten::copy_"],
    "cudaMemcpyFromSymbol": ["aten::copy_"],
    "cudaMemsetAsync": ["aten::zero_", "aten::fill_", "aten::constant_"],
    "cudaMemset": ["aten::zero_", "aten::fill_"],
    # ---- CUDA Runtime：kernel 发射 ----
    "cudaLaunchKernel": ["aten::relu_", "aten::relu", "aten::add_", "aten::add",
                         "aten::sub_", "aten::mul_", "aten::div_", "aten::rsub_",
                         "aten::batch_norm", "aten::native_batch_norm",
                         "aten::max_pool2d", "aten::avg_pool2d", "aten::adaptive_avg_pool2d",
                         "aten::sum", "aten::mean", "aten::clamp", "aten::hardtanh",
                         "aten::leaky_relu_", "aten::sigmoid_", "aten::tanh_",
                         "aten::exp_", "aten::sqrt_", "aten::neg_"],
    # CUDA 12+ 的内部发射入口 —— 实测 PyTorch 真正调的是它
    "__cudaLaunchKernel": ["aten::relu_", "aten::relu", "aten::add_", "aten::add",
                           "aten::sub_", "aten::mul_", "aten::div_", "aten::rsub_",
                           "aten::batch_norm", "aten::native_batch_norm",
                           "aten::max_pool2d", "aten::avg_pool2d",
                           "aten::adaptive_avg_pool2d", "aten::sum", "aten::mean",
                           "aten::clamp", "aten::hardtanh", "aten::leaky_relu_",
                           "aten::sigmoid_", "aten::tanh_", "aten::exp_",
                           "aten::sqrt_", "aten::neg_"],
    "cudaLaunchKernelExC": ["aten::relu_", "aten::add_", "aten::mul_"],
    "cudaFuncSetAttribute": ["aten::conv2d", "aten::batch_norm", "aten::max_pool2d"],
    # ---- CUDA Runtime：流 / 事件 / 同步 ----
    "cudaStreamSynchronize": ["aten::conv2d", "aten::linear", "aten::relu_"],
    "cudaDeviceSynchronize": ["aten::conv2d"],
    "cudaEventRecord": ["aten::conv2d", "aten::linear", "aten::batch_norm"],
    "cudaEventCreate": ["aten::conv2d", "aten::linear"],
    "cudaEventDestroy": ["aten::conv2d", "aten::linear"],
    "cudaEventSynchronize": ["aten::conv2d", "aten::linear"],
    "cudaEventElapsedTime": ["aten::conv2d"],
    "cudaStreamCreate": ["aten::conv2d", "aten::linear"],
    "cudaStreamDestroy": ["aten::conv2d", "aten::linear"],
    "cudaStreamWaitEvent": ["aten::conv2d", "aten::linear"],
    # ---- CUDA Runtime：设备 / 错误 ----
    "cudaSetDevice": ["aten::conv2d", "aten::linear", "aten::empty"],
    "cudaGetDevice": ["aten::conv2d", "aten::linear", "aten::empty"],
    "cudaGetDeviceCount": ["aten::conv2d", "aten::linear"],
    "cudaDeviceGetAttribute": ["aten::conv2d", "aten::linear"],
    "cudaGetLastError": ["aten::conv2d", "aten::linear", "aten::relu_"],
    "cudaPeekAtLastError": ["aten::conv2d", "aten::linear"],
    "cudaGetErrorString": ["aten::conv2d", "aten::linear"],
    # ---- cuDNN（v9 backend API）----
    "cudnnBackendExecute": ["aten::conv2d", "aten::convolution", "aten::conv_transpose2d"],
    "cudnnBackendCreateDescriptor": ["aten::conv2d", "aten::batch_norm", "aten::relu"],
    "cudnnBackendFinalize": ["aten::conv2d", "aten::batch_norm"],
    "cudnnBackendSetAttribute": ["aten::conv2d", "aten::batch_norm", "aten::relu"],
    "cudnnBackendGetAttribute": ["aten::conv2d", "aten::batch_norm"],
    "cudnnBackendDestroyDescriptor": ["aten::conv2d", "aten::batch_norm"],
    "cudnnSetStream": ["aten::conv2d"],
    "cudnnGetStream": ["aten::conv2d"],
    # ---- cuDNN（v8 前端 API）----
    "cudnnConvolutionForward": ["aten::conv2d", "aten::convolution"],
    "cudnnConvolutionBackwardData": ["aten::convolution_backward"],
    "cudnnActivationForward": ["aten::relu", "aten::relu_"],
    "cudnnActivationBackward": ["aten::relu_backward"],
    "cudnnBatchNormalizationForwardTraining": ["aten::batch_norm"],
    "cudnnBatchNormalizationForwardInference": ["aten::batch_norm"],
    "cudnnBatchNormalizationBackward": ["aten::cudnn_batch_norm_backward"],
    "cudnnPoolingForward": ["aten::max_pool2d", "aten::avg_pool2d"],
    "cudnnPoolingBackward": ["aten::max_pool2d_backward", "aten::avg_pool2d_backward"],
    "cudnnAddTensor": ["aten::add_"],
    "cudnnScaleTensor": ["aten::batch_norm"],
    # ---- cuBLAS / cuBLASLt ----
    "cublasLtMatmul": ["aten::linear", "aten::addmm", "aten::mm", "aten::matmul",
                        "aten::bmm", "aten::mv", "aten::addmv"],
    "cublasLtMatmulAlgoGetHeuristic": ["aten::linear", "aten::addmm", "aten::mm"],
    "cublasLtCreate": ["aten::linear", "aten::addmm", "aten::mm"],
    "cublasLtDestroy": ["aten::linear", "aten::addmm", "aten::mm"],
    "cublasGemmEx": ["aten::linear", "aten::addmm", "aten::mm", "aten::matmul"],
    "cublasSgemm": ["aten::linear", "aten::addmm", "aten::mm"],
    "cublasSgemmEx": ["aten::linear", "aten::addmm", "aten::mm"],
    "cublasSetMathMode": ["aten::linear", "aten::addmm", "aten::mm"],
    "cublasSetStream": ["aten::linear", "aten::addmm", "aten::mm"],
    # ---- cuFFT / cuRAND / cuSPARSE / cuSOLVER / NCCL ----
    "cufftExecC2C": ["aten::fft", "aten::fft2"],
    "cufftPlan1d": ["aten::fft"],
    "curandGenerate": ["aten::rand", "aten::randn"],
    "cusparseSpMV": ["aten::sparse", "aten::mv"],
    "cusolverDnSgesv": ["aten::linalg_solve"],
    "ncclAllReduce": ["aten::all_reduce"],
    "ncclCommInitRank": ["aten::all_reduce"],
}

# 反向索引：op 前缀 → 符号列表（用于报告里反向可查）
OP_SYMBOLS: Dict[str, List[str]] = {}
for _sym, _ops in SYMBOL_OPS.items():
    for _op in _ops:
        OP_SYMBOLS.setdefault(_op, []).append(_sym)

# op → **主符号**：该 op 的 shape / dtype 归到谁头上。
# 一个 op 可能同时牵扯多个库符号（例：卷积既有 cuDNN 入口，也有 cudart 的
# 显存申请），但「形状」只有一份 —— 归给主符号，其余符号只记 dtype。
OP_PRIMARY_SYMBOL: Dict[str, str] = {
    # ---- 显存分配 ----
    "aten::empty": "cudaMalloc",
    "aten::empty_strided": "cudaMalloc",
    "aten::zeros": "cudaMalloc",
    "aten::ones": "cudaMalloc",
    "aten::randn": "cudaMalloc",
    "aten::rand": "cudaMalloc",
    "aten::full": "cudaMalloc",
    "aten::new_empty": "cudaMalloc",
    # ---- 数据搬运 ----
    "aten::copy_": "cudaMemcpyAsync",
    "aten::to": "cudaMemcpyAsync",
    "aten::_to_copy": "cudaMemcpyAsync",
    "aten::contiguous": "cudaMemcpyAsync",
    "aten::cat": "cudaMemcpyAsync",
    # ---- 计算 ----
    "aten::conv2d": "cudnnBackendExecute",
    "aten::convolution": "cudnnBackendExecute",
    "aten::batch_norm": "cudnnBatchNormalizationForwardInference",
    "aten::native_batch_norm": "cudnnBatchNormalizationForwardInference",
    "aten::linear": "cublasLtMatmul",
    "aten::addmm": "cublasLtMatmul",
    "aten::mm": "cublasLtMatmul",
    "aten::matmul": "cublasLtMatmul",
    "aten::bmm": "cublasLtMatmul",
    "aten::relu_": "__cudaLaunchKernel",
    "aten::relu": "__cudaLaunchKernel",
    "aten::add_": "__cudaLaunchKernel",
    "aten::add": "__cudaLaunchKernel",
    "aten::mul_": "__cudaLaunchKernel",
    "aten::max_pool2d": "cudaLaunchKernel",
    "aten::avg_pool2d": "cudaLaunchKernel",
    "aten::adaptive_avg_pool2d": "cudaLaunchKernel",
    "aten::sum": "cudaLaunchKernel",
    "aten::mean": "cudaLaunchKernel",
}

# 每个符号最多记多少个 shape（避免把整张模型的 shape 全灌进一行）
MAX_SHAPES_PER_SYMBOL = 8


def attribute_symbols(ops: List[dict]) -> Dict[str, dict]:
    """把 profiler 的 op 汇总挂到符号上。

    * `dtypes`  —— 该符号牵涉到的所有 op 的 dtype 并集；
    * `shapes`  —— 只取「主符号是该符号」的 op 的 shape（有上限），
                   这样一行 shape 才有意义，而不是整个模型的 shape 全灌进来。

    返回 {symbol: {"dtypes": [...], "shapes": [...], "ops": {op: count}}}
    """
    out: Dict[str, dict] = {}
    for op in ops:
        name = op.get("op", "")
        targets = set(OP_SYMBOLS.get(name, []))
        primary = OP_PRIMARY_SYMBOL.get(name)
        if primary:
            targets.add(primary)
        for sym in targets:
            slot = out.setdefault(sym, {"dtypes": set(), "shapes": set(), "ops": {}})
            slot["dtypes"].update(op.get("dtypes", []))
            slot["ops"][name] = slot["ops"].get(name, 0) + int(op.get("count", 0))
            if primary and sym == primary:
                slot["shapes"].update(op.get("shapes", []))
    return out


def trim_shapes(shapes: List[str], limit: int = MAX_SHAPES_PER_SYMBOL) -> List[str]:
    """把 shape 列表裁到上限（保持原有顺序，去掉空项）。"""
    out = [s for s in shapes if s]
    return out[:limit]


def normalize_shape(raw: str) -> str:
    """把 profiler 的 "Input Dims" 串压成可读的一行。

    输入形如 ``"[[1, 3, 224, 224], [1, 3, 224, 224]]"`` 或 ``"[[1, 2048], [1000, 2048]]"``，
    输出形如 ``"1x3x224x224;1x3x224x224"``（多输入用 ``;`` 分隔）。
    已经是 ``1x3x224x224`` 形态的原样返回（幂等）。
    """
    text = (raw or "").strip()
    if not text:
        return ""
    if not text.startswith("["):
        return text
    # 拆成顶层张量描述
    parts = []
    depth = 0
    cur = []
    for ch in text:
        if ch == "[":
            depth += 1
            if depth == 1:
                cur = []
                continue
        elif ch == "]":
            if depth == 1:
                parts.append("".join(cur))
                cur = []
                depth -= 1
                continue
            depth -= 1
        if depth >= 1:
            cur.append(ch)
    out = []
    for p in parts:
        dims = [d.strip() for d in p.split(",") if d.strip()]
        if dims:
            out.append("x".join(dims))
    return ";".join(out)
