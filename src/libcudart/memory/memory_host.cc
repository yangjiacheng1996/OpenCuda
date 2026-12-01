// OpenCuda · libcudart · memory · 宿主页锁定内存
//
// 任务：T-cudart-memory · SA-0009
// 本文件负责 5 个符号：
//   cudaMallocHost / cudaFreeHost /
//   cudaHostAlloc / cudaHostRegister / cudaHostUnregister
//
// M1 阶段：**只做转发，不做本地重实现**（AGENTS.md §3.1，任务书 §2）。
// 理由与 memory_alloc.cc 相同：纯转发才可能做到「错误码原样透传」（§5.3），
// 自己加一层校验就等于预设官方行为（净室红线，§7.2）。
//
// ── 这组符号在做什么（公开文档口径）────────────────────────────────────────
//
// * cudaMallocHost / cudaHostAlloc：向 CUDA 申请**页锁定**（page-locked）宿主内存，
//   让设备能以 DMA 方式直接访问，减少一次拷贝。
//   两者的区别是 flags 的来源：cudaMallocHost 用固定的默认标志，
//   cudaHostAlloc 由调用方显式给标志。
// * cudaHostRegister / cudaHostUnregister：把**已经分配好的**宿主内存
//   页锁定 / 解页锁定；指针与大小由调用方给。
//
// 具体标志位含义与错误码由官方定义，本项目不解释、不改写（§7.2）。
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

// 申请页锁定宿主内存。ptr 是出参，地址由官方写回。
extern "C" cudaError_t cudaMallocHost(void** ptr, size_t size) {
  return OPENCUDA_FORWARD_CUDA(cudaMallocHost, ptr, size);
}

// 释放页锁定宿主内存。ptr 由调用方持有，释放后不得再使用。
extern "C" cudaError_t cudaFreeHost(void* ptr) {
  return OPENCUDA_FORWARD_CUDA(cudaFreeHost, ptr);
}

// 申请页锁定宿主内存，标志由调用方指定。pHost 是出参，地址由官方写回。
extern "C" cudaError_t cudaHostAlloc(void** pHost, size_t size, unsigned int flags) {
  return OPENCUDA_FORWARD_CUDA(cudaHostAlloc, pHost, size, flags);
}

// 把已分配好的宿主内存页锁定。ptr 与 size 由调用方给。
extern "C" cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
  return OPENCUDA_FORWARD_CUDA(cudaHostRegister, ptr, size, flags);
}

// 解除宿主内存的页锁定。ptr 由调用方持有。
extern "C" cudaError_t cudaHostUnregister(void* ptr) {
  return OPENCUDA_FORWARD_CUDA(cudaHostUnregister, ptr);
}
