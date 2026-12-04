// OpenCuda · libcudart · ipc · 「IPC 句柄」+「P2P 对等访问」这一族（10 个符号）
//
// 任务：T-m7-runtime-ipc-p2p · SA-0037
//
// ── 本文件负责的 10 个符号 ───────────────────────────────────────────────────
//
//   ipc : cudaIpcGetMemHandle        cudaIpcOpenMemHandle
//         cudaIpcCloseMemHandle       cudaIpcGetEventHandle
//         cudaIpcOpenEventHandle
//   p2p : cudaDeviceCanAccessPeer    cudaDeviceEnablePeerAccess
//         cudaDeviceDisablePeerAccess cudaDeviceGetP2PAttribute
//         cudaDeviceGetP2PAtomicCapabilities
//
// 它们的官方声明在 CUDA 13.0 的 `cuda_runtime_api.h` 里（只抄声明，不抄实现，
// AGENTS.md §7.2 净室要求）；本文件**不重复抄写**那 10 条原型 —— 一来
// `cuda_runtime_api.h` 已经随 CUDA toolkit 提供，二来避免
// tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」误判成
// 「已实现的强定义」（它不区分注释与代码，见 runtime_vdpau.cc 的说明）。
//
// ── 实现方式：驱动 API 直通（与 src/libcudart/graph/graph_capture_chain.cc、
//    src/libcudart/stream/stream_launch_dispatch_event.cc 同一套）────────────
//
// 官方这一族是**驱动 API 的薄封装**：runtime 把参数翻译成驱动的同款参数，
// 交给驱动去做；出参再原样搬回来。
// → 我们走**同一条路**（同一个驱动函数、同样的参数）→ 行为与官方**逐项一致**。
//
// ⚠ **驱动 API 全部 dlsym** —— 构建期绝不链接 libcuda.so.1
//    （那会给产物新增 `NEEDED libcuda.so.1` → 违反 ADR-002「产物不得 NEEDED
//    任何可被替换的库」）。做法与上面两个文件相同：运行时
//    `dlopen("libcuda.so.1")`（**库名**，不是绝对路径）+ `dlsym`，进程内缓存一次。
//
// ⚠ **注释风格的一条硬约束（PM 已实测的坑）** ───────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 // 行注释，且注释里绝不写「独占一行的完整签名」。
//
// ⚠ **两个与任务书前提不同的地方**（已按头文件 + 实测修正，详见 .cc 的 §二）：
//   * `cuIpcOpenMemHandle` 在 CUDA 13.0 的 cuda.h 里被 #define 成
//     `cuIpcOpenMemHandle_v2` → 驱动侧取 **_v2**。
//   * `cuCtxEnablePeerAccess` 的第一个参数是 **peer 的 context**（不是 device），
//     而且只有 **2 个**参数 → runtime 的 device 级语义靠
//     `cuDevicePrimaryCtxRetain(peerDevice)` 落地。

#ifndef OPENCUDA_LIBCUDART_IPC_IPC_P2P_H_
#define OPENCUDA_LIBCUDART_IPC_IPC_P2P_H_

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己实现的「IPC + P2P」这一族被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动 API 直通）」而不是
// 「转发给官方」—— 这两条路径的**返回值完全一样**（本地路径必须与
// 官方一致才有意义），光看结果无法区分（与 graph_capture_chain.cc 的
// opencuda::cudart::GraphCaptureChainLocalCallCount 同一思路）。
uint64_t IpcP2PLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_IPC_IPC_P2P_H_
