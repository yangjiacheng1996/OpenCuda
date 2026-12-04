// OpenCuda · libcudart · memory · 显存池（memory pool）族（20 个符号）
//
// 任务：T-m7-runtime-mempool · SA-0038
//
// ── 本文件负责的 20 个符号 ───────────────────────────────────────────────────
//
//   异步分配（3）：  cudaMallocAsync  cudaFreeAsync  cudaMallocFromPoolAsync
//   生命周期/属性（8）：cudaMemPoolCreate  cudaMemPoolDestroy
//                      cudaMemPoolSetAttribute  cudaMemPoolGetAttribute
//                      cudaMemPoolTrimTo
//                      cudaMemSetMemPool  cudaMemGetMemPool  cudaMemGetDefaultMemPool
//   访问/导入导出（6）：cudaMemPoolSetAccess  cudaMemPoolGetAccess
//                      cudaMemPoolExportPointer  cudaMemPoolImportPointer
//                      cudaMemPoolExportToShareableHandle
//                      cudaMemPoolImportFromShareableHandle
//   设备默认池（3）：cudaDeviceGetMemPool  cudaDeviceSetMemPool
//                   cudaDeviceGetDefaultMemPool
//
// 它们的官方声明在 CUDA 13.0 的 `cuda_runtime_api.h` 里（只抄声明，不抄实现，
// AGENTS.md §7.2 净室要求）；本文件**不重复抄写**那 20 条原型 ——
// 一来 `cuda_runtime_api.h` 已经随 CUDA toolkit 提供，二来避免
// tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」
// 误判成「已实现的强定义」（它不区分注释与代码，见 runtime_vdpau.cc 的说明）。
//
// ── 实现方式：驱动 API 直通（与 graph_capture_chain.cc /
//    stream_launch_dispatch_event.cc / runtime_memcpy_2d3d.cc 同一套）──────────
//
// 官方这一族是**驱动 API 的薄封装**：runtime 的「池 / 属性 / 位置 / 句柄类型」
// 直接翻译成驱动的同款参数，然后交给驱动做。
// → 我们走**同一条路**（同一个驱动函数）→ 行为与官方**逐项一致**
//   （实测 200+ 个场景，只有 2 处官方 ≠ 驱动，见 mempool.cc 文件头 §三）。
//
// ⚠ **驱动 API 全部 dlsym** —— 构建期绝不链接 libcuda.so.1
//    （那会给产物新增 NEEDED libcuda.so.1 → 违反 ADR-002「产物不得 NEEDED
//    任何可被替换的库」）。做法与其它实现文件相同：
//    运行时 dlopen("libcuda.so.1") + dlsym，进程内缓存一次。
//
// ⚠ **每个公开入口都先调 `::opencuda::common::EnsureDriverInitialized()`**
//    （声明在 src/common/driver_init.h，`inline`）—— SA-0039 立的规矩，修 ISSUE-0001。
//    本批实测：不做初始化时 `cuMemAllocAsync` 作为进程第一个 CUDA 调用返回 **3**；
//    初始化后本批 20 个驱动入口**全部**返回业务码（0 / 1 / 801），无一返回 3 / 201。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名（且以 `{` 结尾）会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成
// → 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 `//` 行注释，且注释里绝不写「独占一行的完整签名 + `{`」。

#ifndef OPENCUDA_LIBCUDART_MEMORY_MEMPOOL_H_
#define OPENCUDA_LIBCUDART_MEMORY_MEMPOOL_H_

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的「显存池族」实现被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动 API 直通）」而不是
// 「转发给官方」—— 这两条路径的**返回值完全一样**（本地路径必须与
// 官方一致才有意义），光看结果无法区分（与
// opencuda::cudart::GraphCaptureChainLocalCallCount 同一思路）。
uint64_t MempoolLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_MEMORY_MEMPOOL_H_
