// OpenCuda · libcudart · runtime · 「默认流变体」这一族（26 个 `_ptsz` / `_ptds`）
//
// 任务：T-m7-runtime-default-stream-variants · SA-0034
//
// ── 这一族是什么 ─────────────────────────────────────────────────────────────
//
// CUDA 13.0 的 runtime 为每个「可能隐式用默认流」的函数导出了**两个额外变体**：
// 官方头文件（cuda_runtime_api.h:158-236）在
// `CUDA_API_PER_THREAD_DEFAULT_STREAM` 打开时把它们展开出来：
//
//   基名（无后缀）→ legacy 默认流（SA-0031 实测）
//   `_ptsz` 变体  → 带 stream 参数的函数：stream == cudaStreamDefault(0) 解释为
//                    **per-thread 默认流**（cudaStreamPerThread = 0x2）
//   `_ptds` 变体  → **不带** stream 参数的同步函数：内部用的「默认流」改成
//                    **per-device 默认流**
//
// ── 本文件提供什么 ───────────────────────────────────────────────────────────
//
// 1. `TranslateDefaultStream()` —— 默认流的翻译规则（**实测结论**，见 §C1）；
// 2. 26 个变体的**声明**（类型逐字对齐对应基名 → ABI 零变更）。
//
// ── 为什么声明要抄在这里 ─────────────────────────────────────────────────────
//
// 官方头文件只在 `CUDA_API_PER_THREAD_DEFAULT_STREAM` 打开时声明这些变体，
// 而那个宏一旦打开，**基名**就被 `#define` 掉了（cudaMemcpy → cudaMemcpy_ptds）
// → 同一个 TU 里拿不到「基名 + 变体」两套声明。
//
// 本项目是**纯 g++** 编译（AGENTS.md §8.2），不定义那个宏 → 官方头文件只给基名。
// 于是变体的声明由本文件补上：**参数列表与对应基名逐字相同**（官方的做法就是
// 用 `#define api api##_ptsz` 改名，参数列表当然不变），
// 并在 .cc 里用 `static_assert` 断言「变体类型 == 基名类型」——
// 抄错一个字段就是**编译错误**，不会变成静默的 ABI 漂移。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义，**它不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 → 产物里直接缺
// 这个符号 → 框架链接期起不来。
// 所以本项目只用 // 行注释，且**不在注释里写出完整形态的签名**。

#ifndef OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_DEFAULT_STREAM_VARIANTS_H_
#define OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_DEFAULT_STREAM_VARIANTS_H_

#include <cuda_runtime_api.h>

#include <cstdint>

namespace opencuda {
namespace cudart {

// ── 默认流的翻译规则（**实测结论**，不是按文档措辞推断）─────────────────────
//
// 无后缀的 runtime 函数用的是 **legacy** 默认流（SA-0031 实测）。
// `_ptsz` 变体把「调用方传默认流（0）」这件事解释成 **per-thread 默认流**。
//
// 实测（官方改名副本 · 2026-12-04 · 详见 docs/runtime-surface.md §C1）：
//
//   场景                       基名(stream=0)   `_ptsz`(stream=0)
//   ─────────────────────────────────────────────────────────────────
//   legacy 流上有活 → 同步      被阻塞 170 ms     **不被阻塞** 0.01 ms
//   阻塞流上有活   → 同步      被阻塞 170 ms     **不被阻塞** 0.01 ms
//   per-thread 上有活 → 同步     被阻塞 170 ms     被阻塞 170 ms
//   查询 legacy 是否有活         600(NotReady)    **0(Success)**
//
// → `_ptsz`(stream=0) 与「基名 + stream=cudaStreamPerThread」在四个场景上**逐项相同**。
//
// ⚠ **只翻译 0，不翻译 cudaStreamLegacy(0x1)**：实测
//   `_ptsz`(stream=cudaStreamLegacy) 仍然会被阻塞流拖住（170 ms）
//   → 与「基名 + stream=cudaStreamLegacy」相同 → legacy 被**原样透传**。
inline cudaStream_t TranslateDefaultStream(cudaStream_t stream) {
  return stream == cudaStreamDefault ? cudaStreamPerThread : stream;
}

// 本项目自己实现的「默认流变体」被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是我们的翻译路径」而不是「转发给官方的 `_ptsz`
// 符号」—— 这两条路径的**返回值与数据完全一样**（本地路径必须与官方一致才有
// 意义），光看结果无法区分（与 runtime_memcpy_2d3d.h 的
// Memcpy2D3DLocalCallCount() 同一思路）。
uint64_t DefaultStreamVariantLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

// ── 26 个变体的声明 ─────────────────────────────────────────────────────────
//
// 类型 = 对应基名的类型（参数列表逐字相同，官方只是改了名字）。
// 默认参数一律**不写**（官方基名上的默认值由官方头文件负责，这里不重复给）。

extern "C" cudaError_t cudaEventRecord_ptsz(cudaEvent_t event, cudaStream_t stream);
extern "C" cudaError_t cudaGetDriverEntryPointByVersion_ptsz(const char* symbol, void** funcPtr, unsigned int cudaVersion, unsigned long long flags, enum cudaDriverEntryPointQueryResult* driverStatus);
extern "C" cudaError_t cudaLaunchKernelExC_ptsz(const cudaLaunchConfig_t* config, const void* func, void** args);
extern "C" cudaError_t cudaLaunchKernel_ptsz(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t stream);
extern "C" cudaError_t cudaMemcpy2DArrayToArray_ptds(cudaArray_t dst, size_t wOffsetDst, size_t hOffsetDst, cudaArray_const_t src, size_t wOffsetSrc, size_t hOffsetSrc, size_t width, size_t height, enum cudaMemcpyKind kind);
extern "C" cudaError_t cudaMemcpy2DAsync_ptsz(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream);
extern "C" cudaError_t cudaMemcpy2DFromArrayAsync_ptsz(void* dst, size_t dpitch, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream);
extern "C" cudaError_t cudaMemcpy2DFromArray_ptds(void* dst, size_t dpitch, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t width, size_t height, enum cudaMemcpyKind kind);
extern "C" cudaError_t cudaMemcpy2DToArrayAsync_ptsz(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream);
extern "C" cudaError_t cudaMemcpy2DToArray_ptds(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind);
extern "C" cudaError_t cudaMemcpy2D_ptds(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind);
extern "C" cudaError_t cudaMemcpy3DAsync_ptsz(const struct cudaMemcpy3DParms* p, cudaStream_t stream);
extern "C" cudaError_t cudaMemcpy3DBatchAsync_ptsz(size_t numOps, struct cudaMemcpy3DBatchOp* opList, unsigned long long flags, cudaStream_t stream);
extern "C" cudaError_t cudaMemcpy3DPeerAsync_ptsz(const struct cudaMemcpy3DPeerParms* p, cudaStream_t stream);
extern "C" cudaError_t cudaMemcpy3DPeer_ptds(const struct cudaMemcpy3DPeerParms* p);
extern "C" cudaError_t cudaMemcpy3D_ptds(const struct cudaMemcpy3DParms* p);
extern "C" cudaError_t cudaMemcpyAsync_ptsz(void* dst, const void* src, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream);
extern "C" cudaError_t cudaMemcpyFromSymbol_ptds(void* dst, const void* symbol, size_t count, size_t offset, enum cudaMemcpyKind kind);
extern "C" cudaError_t cudaMemcpyToSymbol_ptds(const void* symbol, const void* src, size_t count, size_t offset, enum cudaMemcpyKind kind);
extern "C" cudaError_t cudaMemcpy_ptds(void* dst, const void* src, size_t count, enum cudaMemcpyKind kind);
extern "C" cudaError_t cudaMemsetAsync_ptsz(void* devPtr, int value, size_t count, cudaStream_t stream);
extern "C" cudaError_t cudaMemset_ptds(void* devPtr, int value, size_t count);
extern "C" cudaError_t cudaStreamGetFlags_ptsz(cudaStream_t hStream, unsigned int* flags);
extern "C" cudaError_t cudaStreamIsCapturing_ptsz(cudaStream_t stream, enum cudaStreamCaptureStatus* pCaptureStatus);
extern "C" cudaError_t cudaStreamQuery_ptsz(cudaStream_t stream);
extern "C" cudaError_t cudaStreamSynchronize_ptsz(cudaStream_t stream);

#endif  // OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_DEFAULT_STREAM_VARIANTS_H_
