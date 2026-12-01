// OpenCuda · libcudart · memory · 内存填充
//
// 任务：T-cudart-memory · SA-0009
// 本文件负责 2 个符号：cudaMemset / cudaMemsetAsync
//
// M1 阶段：**只做转发，不做本地重实现**（AGENTS.md §3.1，任务书 §2）。
// 理由与 memory_alloc.cc 相同：纯转发才可能做到「错误码原样透传」（§5.3），
// 自己加一层校验就等于预设官方行为（净室红线，§7.2）。
//
// ── 这组符号在做什么（公开文档口径）────────────────────────────────────────
//
// * cudaMemset：把设备内存的 count 个字节全部写成 value（按字节写，不是按 int）。
// * cudaMemsetAsync：同上，但挂在给定流上异步执行。
//
// 注意 value 是 **int** 但语义是「一个字节的值」—— 官方只取低 8 位。
// 这一点由官方定义，本项目不解释、不改写（§7.2）；转发时按 int 原样传下去。
//
// ── 指针一律原样透传 ─────────────────────────────────────────────────────────
//
// devPtr 不解引用、不改写、不预填默认值。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。**块注释里独占一行的签名会被误判**成已实现，
// 导致该符号不再生成弱符号兜底桩 → 产物缺符号 → 框架链接期起不来。
//
// 所以本文件**只用 // 行注释**，且**不在注释里写出完整形态的签名**。

#include <cuda_runtime_api.h>

#include "opencuda/opencuda_forward_template.h"

// 把设备内存的 count 个字节填成 value。同步执行。
extern "C" cudaError_t cudaMemset(void* devPtr, int value, size_t count) {
  return OPENCUDA_FORWARD_CUDA(cudaMemset, devPtr, value, count);
}

// 把设备内存的 count 个字节填成 value。挂在 stream 上异步执行。
extern "C" cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count,
                                        cudaStream_t stream) {
  return OPENCUDA_FORWARD_CUDA(cudaMemsetAsync, devPtr, value, count, stream);
}
