// OpenCuda · libcudart · memory · 内存拷贝
//
// 任务：T-cudart-memory · SA-0009
// 本文件负责 4 个符号：
//   cudaMemcpy / cudaMemcpyAsync /
//   cudaMemcpyToSymbol / cudaMemcpyFromSymbol
//
// M1 阶段：**只做转发，不做本地重实现**（AGENTS.md §3.1，任务书 §2）。
// 理由与 memory_alloc.cc 相同：纯转发才可能做到「错误码原样透传」（§5.3），
// 自己加一层校验就等于预设官方行为（净室红线，§7.2）。
//
// ── 这组符号在做什么（公开文档口径）────────────────────────────────────────
//
// * cudaMemcpy：同步拷贝。kind 指明方向（主机↔设备↔设备）。
// * cudaMemcpyAsync：异步拷贝，挂在给定流上执行；调用返回时拷贝**未必**已完成。
// * cudaMemcpyToSymbol / cudaMemcpyFromSymbol：与**设备端全局符号**
//   （__device__ 变量）之间拷贝，不是与普通显存地址拷贝。
//   offset 是相对该符号起点的字节偏移。
//
// 具体方向语义与错误码由官方定义，本项目不解释、不改写（§7.2）。
//
// ── 指针一律原样透传 ─────────────────────────────────────────────────────────
//
// src / dst / symbol 三个指针都**不解引用、不改写、不预填默认值**。
// 官方往哪写就让它往哪写 —— 转发层如果自己动一下出参，
// 拷贝的数据就会是错的，而且极难排查。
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

// 同步拷贝。kind 指明拷贝方向。
extern "C" cudaError_t cudaMemcpy(void* dst, const void* src, size_t count,
                                   enum cudaMemcpyKind kind) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpy, dst, src, count, kind);
}

// 异步拷贝。挂在 stream 上执行；返回时拷贝未必已完成。
extern "C" cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count,
                                        enum cudaMemcpyKind kind, cudaStream_t stream) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpyAsync, dst, src, count, kind, stream);
}

// 把主机数据拷到**设备端全局符号**。offset 是相对符号起点的字节偏移。
extern "C" cudaError_t cudaMemcpyToSymbol(const void* symbol, const void* src, size_t count,
                                           size_t offset, enum cudaMemcpyKind kind) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpyToSymbol, symbol, src, count, offset, kind);
}

// 把**设备端全局符号**的数据拷回主机。offset 是相对符号起点的字节偏移。
extern "C" cudaError_t cudaMemcpyFromSymbol(void* dst, const void* symbol, size_t count,
                                             size_t offset, enum cudaMemcpyKind kind) {
  return OPENCUDA_FORWARD_CUDA(cudaMemcpyFromSymbol, dst, symbol, count, offset, kind);
}
