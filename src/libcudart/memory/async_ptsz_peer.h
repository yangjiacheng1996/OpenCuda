// OpenCuda · libcudart · memory · 「异步 `_ptsz` 收口 + 设备全局符号拷贝 + peer 拷贝」
//
// 任务：T-m7-async-ptsz-peer-closure · SA-0043（阶段 2 批次 E2d）
//
// ── 本文件负责什么 ───────────────────────────────────────────────────────────
//
// 任务书按 A/B 两组列了 15 条，其中两个 `_ptsz` 同时出现在 A 与 B → **去重后 13 个**：
//
//   A 组 · 9 个 `_ptsz` 变体（基名早已是 `T`，本批把变体从 `W` 变 `T`）：
//     cudaMallocAsync_ptsz  cudaFreeAsync_ptsz  cudaMallocFromPoolAsync_ptsz
//     cudaMemset2DAsync_ptsz  cudaMemset3DAsync_ptsz
//     cudaMemcpyToArrayAsync_ptsz  cudaMemcpyFromArrayAsync_ptsz
//     cudaMemcpyToSymbolAsync_ptsz  cudaMemcpyFromSymbolAsync_ptsz
//   B 组 · 设备全局符号拷贝的两个**基名**（显式转发 + 记录原因，见 .cc 头注释 §四）：
//     cudaMemcpyToSymbolAsync  cudaMemcpyFromSymbolAsync
//   C 组 · peer 拷贝（驱动 API 直通）：
//     cudaMemcpyPeer  cudaMemcpyPeerAsync
//
// ── 为什么这批叫「收口」 ─────────────────────────────────────────────────────
//
// 基名是我们自己实现的强符号，但变体还挂着自动生成的弱桩 → 应用只要编译时定义
// `CUDA_API_PER_THREAD_DEFAULT_STREAM`（PyTorch 这类框架就会），拿到的就是弱桩
// → **我们的实现被静默绕过**，差分还全绿（走的是官方）。本批把这些洞堵上。
//
// ── 为什么声明要抄在本文件里 ─────────────────────────────────────────────────
//
// 官方头文件（cuda_runtime_api.h 末段的 `CUDA_API_PER_THREAD_DEFAULT_STREAM`
// 分支）只在宏打开时才声明 `_ptsz` 变体，而宏一打开就把**基名** `#define` 成变体
// → 同一个 TU 里拿不到「基名 + 变体」两套名字。本项目纯 g++ 编译
// （AGENTS.md §8.2），不定义那个宏 → 变体声明由本文件补：
// **参数列表与对应基名逐字相同**（官方本身就是用 `#define 基名 基名_ptsz` 改名的，
// 参数列表当然不变），`.cc` 里再用 `static_assert` 断言「变体类型 == 基名类型」，
// 抄错一个字段就是编译错误，不会变成静默的 ABI 漂移。
//
// 默认参数一律**不写**（官方基名声明上的 `__dv(...)` 只是文档宏，不是 C++ 默认值）。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」扫描 src/libcudart/ 下的
// **.cc / .cu**（不扫 .h），所以本头文件里的声明是安全的；但 `.cc` 里
// **注释独占一行的完整签名会被误判成已实现** → 弱桩不再生成 → 产物缺符号。
// 因此本文件只用 // 行注释，且不在注释里写完整形态的签名。

#ifndef OPENCUDA_LIBCUDART_MEMORY_ASYNC_PTSZ_PEER_H_
#define OPENCUDA_LIBCUDART_MEMORY_ASYNC_PTSZ_PEER_H_

#include <cuda_runtime_api.h>

#include <cstdint>

namespace opencuda {
namespace cudart {

// ── 观测钩子：本文件**自己实现**的符号被调用的次数（只读，不改行为）─────────
//
// 计数口径（与 runtime_default_stream_variants.h / mempool.h 同一套做法）：
//   * 9 个 `_ptsz`：走「翻译默认流 → 调我们的基名」这条本地路径时 +1；
//   * 2 个 peer 符号：走「驱动 API 直通」这条本地路径时 +1；
//   * B 组的两个基名（显式转发）**不**计入 —— 它们的计数由转发层自己打
//     （forwarded=true），混进来会让「本地路径」这个判据失真。
//
// 用途：单元测试用它证明 `_ptsz` 走的是**我们的翻译路径**，而不是
// 「把官方的 `_ptsz` 符号转发过去」—— 两条路径的返回值与数据完全一样，
// 光看结果无法区分（AGENTS.md §6.2「转发层即探针」）。
uint64_t AsyncPtszPeerLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

// ── 9 个 `_ptsz` 变体的声明（类型 = 对应基名的类型，逐字相同）────────────────

extern "C" cudaError_t cudaFreeAsync_ptsz(void* devPtr, cudaStream_t hStream);
extern "C" cudaError_t cudaMallocAsync_ptsz(void** devPtr, size_t size, cudaStream_t hStream);
extern "C" cudaError_t cudaMallocFromPoolAsync_ptsz(void** ptr, size_t size, cudaMemPool_t memPool, cudaStream_t stream);
extern "C" cudaError_t cudaMemset2DAsync_ptsz(void* devPtr, size_t pitch, int value, size_t width, size_t height, cudaStream_t stream);
extern "C" cudaError_t cudaMemset3DAsync_ptsz(struct cudaPitchedPtr pitchedDevPtr, int value, struct cudaExtent extent, cudaStream_t stream);
extern "C" cudaError_t cudaMemcpyFromArrayAsync_ptsz(void* dst, cudaArray_const_t src, size_t wOffset, size_t hOffset, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream);
extern "C" cudaError_t cudaMemcpyFromSymbolAsync_ptsz(void* dst, const void* symbol, size_t count, size_t offset, enum cudaMemcpyKind kind, cudaStream_t stream);
extern "C" cudaError_t cudaMemcpyToArrayAsync_ptsz(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream);
extern "C" cudaError_t cudaMemcpyToSymbolAsync_ptsz(const void* symbol, const void* src, size_t count, size_t offset, enum cudaMemcpyKind kind, cudaStream_t stream);

#endif  // OPENCUDA_LIBCUDART_MEMORY_ASYNC_PTSZ_PEER_H_
