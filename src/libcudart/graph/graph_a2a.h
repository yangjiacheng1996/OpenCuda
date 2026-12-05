// OpenCuda · libcudart · graph · 「图族 A2a：薄封装」（14 个符号）
//
// 任务：T-m7-graph-a2a-thin-wrappers · SA-0061 · 阶段 2 批次 **图族 A2a**
//
// ── 本文件负责的 14 个符号 ───────────────────────────────────────────────────
//
// 捕获链的 `_ptsz` 变体（3）：
//   cudaStreamBeginCapture_ptsz   cudaStreamEndCapture_ptsz
//   cudaStreamGetCaptureInfo_ptsz
//
// 纯 getter/setter 与句柄直通（11）：
//   cudaGraphExecGetFlags         cudaGraphNodeGetEnabled
//   cudaGraphNodeSetEnabled       cudaGraphConditionalHandleCreate
//   cudaGraphDebugDotPrint        cudaGraphAddChildGraphNode
//   cudaGraphChildGraphNodeGetGraph   cudaGraphExecChildGraphNodeSetParams
//   cudaGraphAddEventRecordNode   cudaGraphAddEventWaitNode
//   cudaGraphEventRecordNodeGetEvent
//
// 它们的官方声明在 CUDA 13.0 的 `cuda_runtime_api.h` 里（只抄声明，不抄实现，
// AGENTS.md §7.2 净室要求）。11 个基名的原型**不在本文件复写**（头文件已随
// toolkit 提供，且避免 tools/forward/gen_forwarders.py 的行扫描把「注释里的
// 完整签名」误判成「已实现的强定义」—— 见 graph_capture_chain.h 的说明）。
//
// ── 为什么 3 个 `_ptsz` 的声明要写在本文件 ─────────────────────────────────
//
// 官方头文件只在 `CUDA_API_PER_THREAD_DEFAULT_STREAM` 打开时声明这些变体
// （cuda_runtime_api.h:158-236 的 #define 区），而那个宏一旦打开基名就被
// #define 掉 → 同一 TU 拿不到「基名 + 变体」两套声明。本项目是**纯 g++**
// 编译（AGENTS.md §8.2），不定义那个宏 → 官方头文件只给基名。于是变体的声明
// 由本文件补上：**参数列表与对应基名逐字相同**（官方的做法就是用
// `#define api api##_ptsz` 改名，参数列表当然不变），并在 .cc 里用
// `static_assert` 断言「变体类型 == 官方基名类型」—— 抄错一个字段就是
// **编译错误**，不会变成静默的 ABI 漂移（与 graph_lifecycle.h / SA-0034 的
// runtime_default_stream_variants.h 同一手法）。
//
// ── 实现方式（实测表见 docs/reports/surface/SA-0061.md）────────────────────
//
// A · 11 个 → **驱动 API 直通**（与 graph_lifecycle.cc 同一套范式）：官方这
//   一族是驱动 API 的薄封装 → 走同一条路（同一个驱动函数、同样的参数）→
//   行为与官方逐项一致。驱动符号**全部 dlsym**（产物不得 NEEDED
//   libcuda.so.1，ADR-002）；版本后缀已对 cuda.h 重命名表 + libcuda.so.1
//   导出表双重核对：**11 个全部是基名形态，无 _v2**（导出表实测）。
//   唯一的参数差异：cudaGraphConditionalHandleCreate 的驱动形态多一个
//   CUcontext 参数 → 传调用时的当前上下文（cuCtxGetCurrent；实测官方在
//   可达场景下与「当前上下文」行为一致，NULL 上下文驱动回 201）。
//
// B · 3 个 `_ptsz` → **翻译默认流 → 调其它文件的基名**（基名已是 T，
//   SA-0035 的 graph_capture_chain.cc）：stream == cudaStreamDefault(0) →
//   cudaStreamPerThread(0x2)，其余（尤其 cudaStreamLegacy(0x1)）原样透传
//   （SA-0034 实测规则，TranslateDefaultStream）。**逐个实测无例外**：
//   `_ptsz`(0) 与基名(per-thread) 在捕获/结束/查询三类操作上全部同码
//   （不存在 cudaMemcpy3DBatchAsync_ptsz 那类「`_ptsz` 仍拒绝默认流」的
//   例外，实测表见 SA-0061.md §四.1）。
//
// ⚠ 计数口径：3 个 `_ptsz` 的实现是「翻译 → 调 SA-0035 的基名」→ 一次调用
//   本文件的计数 **+1**（变体入口），同时 SA-0035 的
//   GraphCaptureChainLocalCallCount **+1**（基名入口，两个入口都真实执行，
//   各自计数诚实）。其余 11 个入口一次调用 +1。
//
// ⚠ **注释风格的一条硬约束（PM 已实测的坑）** ───────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。所以本文件只用 // 行注释，
// 且注释里绝不写「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_GRAPH_GRAPH_A2A_H_
#define OPENCUDA_LIBCUDART_GRAPH_GRAPH_A2A_H_

#include <cuda_runtime_api.h>

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的「图族 A2a」实现被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动 API 直通 / 翻译后调基名）」
// 而不是「转发给官方」—— 这两条路径的**返回值完全一样**（本地路径必须与
// 官方一致才有意义），光看结果无法区分（与 graph_lifecycle.h 的
// GraphLifecycleLocalCallCount 同一思路）。
//
// ⚠ 计数口径见文件头：11 个直通入口各 +1；3 个 `_ptsz` 入口各 +1
//   （基名入口的 +1 记在 SA-0035 的计数上）。
uint64_t GraphA2aLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

// ── 3 个 `_ptsz` 变体的声明（参数列表与对应基名逐字相同）───────────────────
//
// 默认参数一律**不写**（官方基名上的 __dv 默认值由官方头文件负责，
// 这里不重复给 —— 默认值不影响函数指针类型）。

extern "C" cudaError_t cudaStreamBeginCapture_ptsz(cudaStream_t stream, enum cudaStreamCaptureMode mode);
extern "C" cudaError_t cudaStreamEndCapture_ptsz(cudaStream_t stream, cudaGraph_t *pGraph);
extern "C" cudaError_t cudaStreamGetCaptureInfo_ptsz(cudaStream_t stream, enum cudaStreamCaptureStatus *captureStatus_out, unsigned long long *id_out, cudaGraph_t *graph_out, const cudaGraphNode_t **dependencies_out, const cudaGraphEdgeData **edgeData_out, size_t *numDependencies_out);

#endif  // OPENCUDA_LIBCUDART_GRAPH_GRAPH_A2A_H_
