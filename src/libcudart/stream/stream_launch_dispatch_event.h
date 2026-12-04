// OpenCuda · libcudart · stream · 「流 / 启动 / 分派 / 事件」这一族（19 个符号）
//
// 任务：T-m7-runtime-stream-launch-dispatch-event · SA-0036
//
// ── 本文件负责的 19 个符号 ──────────────────────────────────────────────────
//
//   stream   : cudaStreamCreateWithFlags    cudaStreamCreateWithPriority
//              cudaStreamGetAttribute        cudaStreamSetAttribute
//              cudaStreamCopyAttributes      cudaStreamGetDevice
//              cudaStreamGetId               cudaStreamGetPriority
//              cudaStreamWaitEvent           cudaStreamAddCallback
//              cudaStreamAttachMemAsync
//   launch   : cudaLaunchCooperativeKernel   cudaKernelSetAttributeForDevice
//              cudaLaunchHostFunc
//   dispatch : cudaGetDriverEntryPoint       cudaGetExportTable
//   event    : cudaEventCreateWithFlags      cudaEventCreateFromEGLSync
//              cudaEventRecordWithFlags
//
// 它们的官方声明在 CUDA 13.0 的 `cuda_runtime_api.h` / `cuda_egl_interop.h` 里
// （只抄声明，不抄实现，AGENTS.md §7.2 净室要求）；本文件**不重复抄写**那 19 条
// 原型 —— 一来 `cuda_runtime_api.h` 已经随 CUDA toolkit 提供，二来避免
// tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」误判成
// 「已实现的强定义」（它不区分注释与代码，见 runtime_vdpau.cc 的说明）。
//
// ── 实现方式：驱动 API 直通（与 src/libcudart/graph/graph_capture_chain.cc 同一套）──
//
// 官方这一族大部分是**驱动 API 的薄封装**：runtime 的「流 / 属性 / 事件」
// 翻译成驱动的同款参数，然后交给驱动做；出参再原样搬回来。
// → 我们走**同一条路**（同一个驱动函数）→ 行为与官方**逐项一致**。
//
// ⚠ **驱动 API 全部 dlsym** —— 构建期绝不链接 libcuda.so.1
//    （那会给产物新增 NEEDED libcuda.so.1 → 违反 ADR-002「产物不得 NEEDED
//    任何可被替换的库」）。做法与 graph_capture_chain.cc 相同：
//    运行时 dlopen("libcuda.so.1") + dlsym，进程内缓存一次。
//
// ⚠ **注释风格的一条硬约束（PM 已实测的坑）** ───────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 // 行注释，且注释里绝不写「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_STREAM_STREAM_LAUNCH_DISPATCH_EVENT_H_
#define OPENCUDA_LIBCUDART_STREAM_STREAM_LAUNCH_DISPATCH_EVENT_H_

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己实现的「流 / 启动 / 分派 / 事件」这一族被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动 API 直通）」而不是
// 「转发给官方」—— 这两条路径的**返回值完全一样**（本地路径必须与
// 官方一致才有意义），光看结果无法区分（与 graph_capture_chain.cc 的
// opencuda::cudart::GraphCaptureChainLocalCallCount 同一思路）。
//
// ⚠ **只统计「驱动 API 直通」的那 16 个符号**；另外 3 个（见 .cc 的说明）
//   走的是**转发层**（`OPENCUDA_FORWARD_CUDA`），它们由转发层自己的计数器
//   统计（`forwarded=true`），**不**计入本钩子。
uint64_t StreamLaunchDispatchEventLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_STREAM_STREAM_LAUNCH_DISPATCH_EVENT_H_
