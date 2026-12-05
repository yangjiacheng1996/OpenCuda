// OpenCuda · libcudart · memory · UVM / 批量内存操作族（13 个符号）
//
// 任务：T-m7-uvm-batch-memory-ops · SA-0042（阶段 2 · E2c）
//
// ── 本文件负责的 13 个符号 ───────────────────────────────────────────────────
//
//   建议与查询（3）：  cudaMemAdvise  cudaMemRangeGetAttribute
//                      cudaMemRangeGetAttributes
//   预取（2）：        cudaMemPrefetchAsync  cudaMemPrefetchBatchAsync
//   丢弃（2）：        cudaMemDiscardBatchAsync
//                      cudaMemDiscardAndPrefetchBatchAsync
//   批量拷贝（1）：    cudaMemcpyBatchAsync
//   `_ptsz` 变体（5）：上面 5 个带 stream 参数的函数的 per-thread-default-stream 版
//                      （cudaMemPrefetchAsync_ptsz / cudaMemPrefetchBatchAsync_ptsz /
//                       cudaMemDiscardBatchAsync_ptsz /
//                       cudaMemDiscardAndPrefetchBatchAsync_ptsz /
//                       cudaMemcpyBatchAsync_ptsz）
//
// 它们的官方声明在 CUDA 13.0 的 `cuda_runtime_api.h`（只抄声明，不抄实现，
// AGENTS.md §7.2 净室要求）：基名 8 个在 6435 / 7152 / 7193 / 7226 / 7274 /
// 7399 / 7481 / 7524 行（逐条抄录与语义见 uvm_batch.cc 文件头 §三）。
// 本文件**不重复抄写**那 8 条原型 —— 一来 `cuda_runtime_api.h` 已随 toolkit 提供，
// 二来避免 tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」
// 误判成「已实现的强定义」（它不区分注释与代码）。
//
// ── 为什么 5 个 `_ptsz` 原型的声明写在这里 ──────────────────────────────────
//
// 官方头文件只在 `CUDA_API_PER_THREAD_DEFAULT_STREAM` 打开时才声明这 5 个变体
// （`cuda_runtime_api.h:202` 与 `223-226` 是它们的 `__CUDART_API_PTSZ` 宏），
// 而那个宏一开，**基名**就被 `#define` 掉了 → 同一个 TU 里拿不到
// 「基名 + 变体」两套声明。本项目是**纯 g++** 编译（AGENTS.md §8.2），不定义那个宏
// → 变体的声明由本文件补上：**参数列表与对应基名逐字相同**（官方的做法就是
// `#define api api##_ptsz` 改名，参数列表当然不变），并在 .cc 里用 `static_assert`
// 断言「变体类型 == 基名类型」→ 抄错一个字段就是**编译错误**，不会变成静默的
// ABI 漂移（与 runtime_default_stream_variants.h 同一做法）。
//
// 注意：`cudaMemRangeGetAttribute` / `cudaMemRangeGetAttributes` 没有 `_ptsz`
// 变体（实测官方导出表里只有基名，没有这两个后缀变体）。
//
// ── 实现方式：驱动 API 直通（与 mempool.cc / runtime_memcpy_2d3d.cc 同一套）──
//
// 官方这 13 个都是**驱动 API 的薄封装**（实测依据见 uvm_batch.cc 文件头 §二）。
// 本文件（.cc）用**手写的函数指针类型 + dlsym** 调驱动，参数**原样透传**
// → 官方对非法参数的「第一现场」就是驱动本身 → 我们的返回码与官方逐项一致。
//
// ⚠ **驱动 API 全部 dlsym** —— 构建期绝不链接 libcuda.so.1
//    （那会给产物新增 `NEEDED libcuda.so.1` → 违反 ADR-002）。
//
// ⚠ **每个公开入口都先调 `::opencuda::common::EnsureDriverInitialized()`**
//    （声明在 src/common/driver_init.h，`inline`）—— SA-0039 立的规矩，修 ISSUE-0001。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义，**它不区分注释与代码** —— 注释里独占一行的
// 完整签名（且以 `{` 结尾）会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成
// → 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 `//` 行注释，且注释里绝不写「独占一行的完整签名 + `{`」。

#ifndef OPENCUDA_LIBCUDART_MEMORY_UVM_BATCH_H_
#define OPENCUDA_LIBCUDART_MEMORY_UVM_BATCH_H_

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的「UVM / 批量内存族」实现被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动 API 直通）」而不是
// 「转发给官方」—— 这两条路径的**返回值完全一样**（本地路径必须与
// 官方一致才有意义），光看结果无法区分（与 MempoolLocalCallCount() 同一思路）。
uint64_t UvmBatchLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

// ── 5 个 `_ptsz` 变体的声明（参数列表与对应基名逐字相同）─────────────────────
//
// 默认参数一律**不写**（官方基名上的 `__dv(0)` 默认值由官方头文件负责，这里不重复给）。
extern "C" cudaError_t cudaMemPrefetchAsync_ptsz(const void* devPtr, size_t count, struct cudaMemLocation location, unsigned int flags, cudaStream_t stream);
extern "C" cudaError_t cudaMemPrefetchBatchAsync_ptsz(void** dptrs, size_t* sizes, size_t count, struct cudaMemLocation* prefetchLocs, size_t* prefetchLocIdxs, size_t numPrefetchLocs, unsigned long long flags, cudaStream_t stream);
extern "C" cudaError_t cudaMemDiscardBatchAsync_ptsz(void** dptrs, size_t* sizes, size_t count, unsigned long long flags, cudaStream_t stream);
extern "C" cudaError_t cudaMemDiscardAndPrefetchBatchAsync_ptsz(void** dptrs, size_t* sizes, size_t count, struct cudaMemLocation* prefetchLocs, size_t* prefetchLocIdxs, size_t numPrefetchLocs, unsigned long long flags, cudaStream_t stream);
extern "C" cudaError_t cudaMemcpyBatchAsync_ptsz(void* const* dsts, const void* const* srcs, const size_t* sizes, size_t count, struct cudaMemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs, cudaStream_t stream);

#endif  // OPENCUDA_LIBCUDART_MEMORY_UVM_BATCH_H_
