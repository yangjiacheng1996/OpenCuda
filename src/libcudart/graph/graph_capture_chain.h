// OpenCuda · libcudart · graph · 「捕获 → 实例化 → 启动」必需链（8 个符号）
//
// 任务：T-m7-runtime-graph-capture-chain · SA-0035
//
// ── 本文件负责的 8 个符号 ───────────────────────────────────────────────────
//
//   cudaStreamBeginCapture                cudaStreamEndCapture
//   cudaStreamGetCaptureInfo             cudaThreadExchangeStreamCaptureMode
//   cudaGraphGetNodes                    cudaGraphInstantiateWithFlags
//   cudaGraphDestroy                     cudaGraphLaunch
//
// 它们的官方声明在 CUDA 13.0 的 `cuda_runtime_api.h` 里（只抄声明，不抄实现，
// AGENTS.md §7.2 净室要求）；本文件**不重复抄写**那 8 条原型 ——
// 一来 `cuda_runtime_api.h` 已经随 CUDA toolkit 提供，二来避免
// tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」
// 误判成「已实现的强定义」（它不区分注释与代码，见 runtime_vdpau.cc 的说明）。
//
// ── 实现方式：驱动 API 直通（与 src/libcudart/runtime/runtime_memcpy_2d3d.cc 同一套）──
//
// 官方这一族是**驱动 API 的薄封装**：runtime 的「流 / 模式 / 状态」直接翻译成
// 驱动的同款参数，然后交给驱动做。
// → 我们走**同一条路**（同一个驱动函数）→ 行为与官方**逐项一致**
//   （实测 15 个场景 100% 一致，见 docs/runtime-surface.md 的验证表）。
//
// ⚠ **驱动 API 全部 dlsym** —— 构建期绝不链接 libcuda.so.1
//    （那会给产物新增 NEEDED libcuda.so.1 → 违反 ADR-002「产物不得 NEEDED
//    任何可被替换的库」）。做法与 runtime_memcpy_2d3d.cc 相同：
//    运行时 dlopen("libcuda.so.1") + dlsym，进程内缓存一次。
//
// ⚠ **版本后缀必须取对**（CUDA 13.0 实测 libcuda.so.1 的导出表）：
//    * cuStreamBeginCapture      —— 基名是 **v1，只收 1 个参数** → 必须取
//                                   `cuStreamBeginCapture_v2`（2 个参数）。
//    * cuStreamGetCaptureInfo    —— v1 / v2 的参数都更少 → 必须取
//                                   `cuStreamGetCaptureInfo_v3`（7 个出参）。
//    * cuGraphInstantiate        —— cuda.h 里它是 `#define` 到
//                                   `cuGraphInstantiateWithFlags` → 取后者。
//
// ⚠ **注释风格的一条硬约束（PM 已实测的坑）** ───────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 // 行注释，且注释里绝不写「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_GRAPH_GRAPH_CAPTURE_CHAIN_H_
#define OPENCUDA_LIBCUDART_GRAPH_GRAPH_CAPTURE_CHAIN_H_

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的「捕获链」实现被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动 API 直通）」而不是
// 「转发给官方」—— 这两条路径的**返回值完全一样**（本地路径必须与
// 官方一致才有意义），光看结果无法区分（与 runtime_memcpy_2d3d.cc 的
// opencuda::cudart::Memcpy2D3DLocalCallCount 同一思路）。
uint64_t GraphCaptureChainLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_GRAPH_GRAPH_CAPTURE_CHAIN_H_
