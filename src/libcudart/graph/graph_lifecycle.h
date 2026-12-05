// OpenCuda · libcudart · graph · 「生命周期 + 捕获入图 + 最简节点与拓扑」（25 个符号）
//
// 任务：T-m7-graph-a1-lifecycle · SA-0056 · 阶段 2 批次 **图族 A1**
//
// ── 本文件负责的 25 个符号 ───────────────────────────────────────────────────
//
// 生命周期与实例化（9）：
//   cudaGraphCreate                 cudaGraphInstantiate
//   cudaGraphInstantiateWithParams  cudaGraphInstantiateWithParams_ptsz
//   cudaGraphLaunch_ptsz            cudaGraphUpload
//   cudaGraphUpload_ptsz            cudaGraphExecDestroy
//   cudaGraphClone
//
// 捕获入图与依赖更新（5）：
//   cudaStreamBeginCaptureToGraph         cudaStreamBeginCaptureToGraph_ptsz
//   cudaStreamUpdateCaptureDependencies   cudaStreamUpdateCaptureDependencies_ptsz
//   cudaEventRecordWithFlags_ptsz
//
// 节点与拓扑（最简的）（11）：
//   cudaGraphAddEmptyNode   cudaGraphAddNode        cudaGraphDestroyNode
//   cudaGraphNodeGetType    cudaGraphNodeGetDependencies
//   cudaGraphNodeGetDependentNodes  cudaGraphAddDependencies
//   cudaGraphRemoveDependencies     cudaGraphGetEdges
//   cudaGraphGetRootNodes           cudaGraphNodeFindInClone
//
// 它们的官方声明在 CUDA 13.0 的 `cuda_runtime_api.h` / `driver_types.h` 里
// （只抄声明，不抄实现，AGENTS.md §7.2 净室要求）。19 个基名的原型**不在本文件
// 重复抄写**（头文件已随 toolkit 提供，且避免 tools/forward/gen_forwarders.py
// 的行扫描把「注释里的完整签名」误判成「已实现的强定义」—— 它不区分注释与
// 代码，见 graph_capture_chain.h 的说明）。
//
// ── 为什么 6 个 `_ptsz` 的声明要写在本文件 ─────────────────────────────────
//
// 官方头文件只在 `CUDA_API_PER_THREAD_DEFAULT_STREAM` 打开时声明这些变体，
// 而那个宏一旦打开基名就被 #define 掉 → 同一 TU 拿不到「基名 + 变体」两套声明。
// 本项目是**纯 g++** 编译（AGENTS.md §8.2），不定义那个宏 → 官方头文件只给基名。
// 于是变体的声明由本文件补上：**参数列表与对应基名逐字相同**（官方的做法就是用
// `#define api api##_ptsz` 改名，参数列表当然不变；gen_forwarders.py 对变体桩
// 的签名生成也是同一规则「签名与基础名完全相同」），并在 .cc 里用
// `static_assert` 断言「变体类型 == 官方基名类型」—— 抄错一个字段就是**编译
// 错误**，不会变成静默的 ABI 漂移（与 SA-0034 的 runtime_default_stream_variants.h
// 同一手法）。
//
// ── 实现方式：驱动 API 直通（与 graph_capture_chain.cc 同一套范式）──────────
//
// 官方这一族是**驱动 API 的薄封装** → 我们走同一条路（同一个驱动函数、同样的
// 参数）→ 行为与官方逐项一致（实测表见 docs/reports/surface/SA-0056.md）。
// 驱动符号**全部 dlsym**，且**版本后缀必须取对**（cuda.h:156-181 的重命名表 +
// libcuda.so.1 实测导出表双重核对）：
//   cuGraphAddNode                → 取 `cuGraphAddNode_v2`（基名是旧 5 参形态）
//   cuGraphGetEdges               → 取 `cuGraphGetEdges_v2`（基名是旧 4 参形态）
//   cuGraphNodeGetDependencies    → 取 `cuGraphNodeGetDependencies_v2`（基名旧 3 参）
//   cuGraphNodeGetDependentNodes  → 取 `cuGraphNodeGetDependentNodes_v2`（基名旧 3 参）
//   cuGraphAddDependencies        → 取 `cuGraphAddDependencies_v2`（基名旧 4 参）
//   cuGraphRemoveDependencies     → 取 `cuGraphRemoveDependencies_v2`（基名旧 4 参）
//   cuStreamUpdateCaptureDependencies → 取 `cuStreamUpdateCaptureDependencies_v2`
//                                        （基名是旧 4 参形态，cuda.h:181 重命名到 _v2）
//   cuGraphInstantiate            → cuda.h:156 重命名到 `cuGraphInstantiateWithFlags`
//
// ⚠ **注释风格的一条硬约束（PM 已实测的坑）** ───────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 // 行注释，且注释里绝不写「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_GRAPH_GRAPH_LIFECYCLE_H_
#define OPENCUDA_LIBCUDART_GRAPH_GRAPH_LIFECYCLE_H_

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的「图生命周期」实现被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动 API 直通 / 翻译后调我们的基名）」
// 而不是「转发给官方」—— 这两条路径的**返回值完全一样**（本地路径必须与
// 官方一致才有意义），光看结果无法区分（与 graph_capture_chain.h 的
// GraphCaptureChainLocalCallCount 同一思路）。
//
// ⚠ 计数口径：3 个 `_ptsz`（cudaGraphUpload_ptsz /
//   cudaStreamBeginCaptureToGraph_ptsz / cudaStreamUpdateCaptureDependencies_ptsz）
//   的实现是「翻译默认流 → 调**本文件内**的基名」→ 一次调用会让本计数 **+2**
//   （变体入口 +1、基名入口 +1，两个入口都真实执行了，计数诚实）；
//   其余 22 个入口一次调用 +1。
uint64_t GraphLifecycleLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

// ── 6 个 `_ptsz` 变体的声明（参数列表与对应基名逐字相同）───────────────────
//
// 默认参数一律**不写**（官方基名上的默认值由官方头文件负责，这里不重复给）。

extern "C" cudaError_t cudaGraphInstantiateWithParams_ptsz(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, cudaGraphInstantiateParams *instantiateParams);
extern "C" cudaError_t cudaGraphLaunch_ptsz(cudaGraphExec_t graphExec, cudaStream_t stream);
extern "C" cudaError_t cudaGraphUpload_ptsz(cudaGraphExec_t graphExec, cudaStream_t stream);
extern "C" cudaError_t cudaStreamBeginCaptureToGraph_ptsz(cudaStream_t stream, cudaGraph_t graph, const cudaGraphNode_t *dependencies, const cudaGraphEdgeData *dependencyData, size_t numDependencies, enum cudaStreamCaptureMode mode);
extern "C" cudaError_t cudaStreamUpdateCaptureDependencies_ptsz(cudaStream_t stream, cudaGraphNode_t *dependencies, const cudaGraphEdgeData *dependencyData, size_t numDependencies, unsigned int flags);
extern "C" cudaError_t cudaEventRecordWithFlags_ptsz(cudaEvent_t event, cudaStream_t stream, unsigned int flags);

#endif  // OPENCUDA_LIBCUDART_GRAPH_GRAPH_LIFECYCLE_H_
