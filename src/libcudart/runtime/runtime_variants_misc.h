// OpenCuda · libcudart · runtime · 「默认流变体余量（19）+ 零散（7）」
//
// 任务：T-m7-variants-remainder-and-misc · SA-0059（阶段 2 批次 E6）
//
// ── 这一批是什么 ─────────────────────────────────────────────────────────────
//
// 1. 默认流变体余量 19 个（SA-0034 做过 26 个，这是剩下的）：
//      `_ptsz` 14 个：带 stream 参数 → stream == cudaStreamDefault(0) 时
//                     翻译为 **per-thread 默认流**（cudaStreamPerThread），
//                     其余原样透传 —— 翻译规则直接用
//                     runtime_default_stream_variants.h 的 TranslateDefaultStream
//                     （SA-0034 四场景实测确立，本批又逐个做了同码复核，
//                      见 docs/reports/surface/SA-0059.md）。
//      `_ptds`  5 个：**不带** stream 参数的同步函数 → **保持转发**官方同名
//                     变体（SA-0034 已决：官方 CUDA 13.0 没有公开的
//                     「per-device 默认流」句柄，其排队语义用公开 API
//                     复现不了 → 转发保证逐位一致，不要自研）。
// 2. 零散 7 个：
//      cudaDriverGetVersion / cudaMemGetInfo / cudaCtxResetPersistingL2Cache /
//      cudaMallocPitch / cudaMalloc3D → **驱动直通**（薄封装，实测依据见 .cc）
//      cudaSetValidDevices / cudaGetKernel       → **显式转发**（理由见 .cc）
//
// ── 为什么变体的声明要抄在这里 ───────────────────────────────────────────────
//
// 与 runtime_default_stream_variants.h 完全同一理由：官方头文件只在
// CUDA_API_PER_THREAD_DEFAULT_STREAM 打开时声明这些变体，而那个宏一旦打开，
// **基名**就被 #define 掉了 → 同一个 TU 里拿不到「基名 + 变体」两套声明。
// 本项目是纯 g++ 编译（AGENTS.md §8.2），不定义那个宏 → 官方头文件只给基名。
// 于是变体的声明由本文件补上：**参数列表与对应基名逐字相同**（官方的做法就是
// 用 __CUDART_API_PTSZ / __CUDART_API_PTDS 改名），并在 .cc 里用 static_assert
// 断言「变体类型 == 基名类型」—— 抄错一个字段就是编译错误，不会变成静默的
// ABI 漂移。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义，**它不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 → 产物里直接缺
// 这个符号 → 框架链接期起不来。
// 所以本项目只用 // 行注释，且**不在注释里写出完整形态的签名**。

#ifndef OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_VARIANTS_MISC_H_
#define OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_VARIANTS_MISC_H_

#include <cuda_runtime_api.h>

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本批「自研」路径（14 个 `_ptsz` + 5 个驱动直通零散符号）被调用的次数
// （**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是我们的实现路径」而不是「转发给官方」——
// 纯转发符号（5 个 `_ptds` + cudaSetValidDevices + cudaGetKernel）**不计**
// （与 SA-0043 §六 的口径一致：转发层自己打 forwarded=true 的计数，
// 混进来会让「本地路径」判据失真）。
uint64_t VariantsMiscLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

// ── 默认流变体余量：19 个声明 ────────────────────────────────────────────────
//
// 类型 = 对应基名的类型（参数列表逐字相同，官方只是改了名字）。
// 默认参数一律**不写**（官方基名上的默认值由官方头文件负责，这里不重复给）。

// ── `_ptsz`（带 stream 参数；stream == 0 → per-thread 默认流）───────────────

extern "C" cudaError_t cudaGetDriverEntryPoint_ptsz(const char* symbol, void** funcPtr, unsigned long long flags, enum cudaDriverEntryPointQueryResult* driverStatus);
extern "C" cudaError_t cudaLaunchCooperativeKernel_ptsz(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t stream);
extern "C" cudaError_t cudaLaunchHostFunc_ptsz(cudaStream_t stream, cudaHostFn_t fn, void* userData);
extern "C" cudaError_t cudaStreamAddCallback_ptsz(cudaStream_t stream, cudaStreamCallback_t callback, void* userData, unsigned int flags);
extern "C" cudaError_t cudaStreamAttachMemAsync_ptsz(cudaStream_t stream, void* devPtr, size_t length, unsigned int flags);
extern "C" cudaError_t cudaStreamCopyAttributes_ptsz(cudaStream_t dstStream, cudaStream_t srcStream);
extern "C" cudaError_t cudaStreamGetAttribute_ptsz(cudaStream_t stream, cudaStreamAttrID attr, cudaStreamAttrValue* value);
extern "C" cudaError_t cudaStreamGetDevice_ptsz(cudaStream_t hStream, int* device);
extern "C" cudaError_t cudaStreamGetId_ptsz(cudaStream_t hStream, unsigned long long* streamId);
extern "C" cudaError_t cudaStreamGetPriority_ptsz(cudaStream_t hStream, int* priority);
extern "C" cudaError_t cudaStreamSetAttribute_ptsz(cudaStream_t stream, cudaStreamAttrID attr, const cudaStreamAttrValue* param);
extern "C" cudaError_t cudaStreamWaitEvent_ptsz(cudaStream_t stream, cudaEvent_t event, unsigned int flags);
extern "C" cudaError_t cudaSignalExternalSemaphoresAsync_ptsz(const cudaExternalSemaphore_t* extSemArray, const struct cudaExternalSemaphoreSignalParams* paramsArray, unsigned int numExtSems, cudaStream_t stream);
extern "C" cudaError_t cudaWaitExternalSemaphoresAsync_ptsz(const cudaExternalSemaphore_t* extSemArray, const struct cudaExternalSemaphoreWaitParams* paramsArray, unsigned int numExtSems, cudaStream_t stream);

// ── `_ptds`（**不带** stream 参数的同步函数；保持转发，理由见 .cc）──────────

extern "C" cudaError_t cudaMemcpyToArray_ptds(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t count, enum cudaMemcpyKind kind);
extern "C" cudaError_t cudaMemcpyFromArray_ptds(void* dst, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t count, enum cudaMemcpyKind kind);
extern "C" cudaError_t cudaMemcpyArrayToArray_ptds(cudaArray_t dst, size_t wOffsetDst, size_t hOffsetDst, cudaArray_const_t src, size_t wOffsetSrc, size_t hOffsetSrc, size_t count, enum cudaMemcpyKind kind);
extern "C" cudaError_t cudaMemset2D_ptds(void* devPtr, size_t pitch, int value, size_t width, size_t height);
extern "C" cudaError_t cudaMemset3D_ptds(struct cudaPitchedPtr pitchedDevPtr, int value, struct cudaExtent extent);

#endif  // OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_VARIANTS_MISC_H_
