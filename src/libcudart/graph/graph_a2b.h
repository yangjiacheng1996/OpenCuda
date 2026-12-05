// OpenCuda · libcudart · graph · 「事件 / host / memset 节点的 Get/Set」（13 个符号）
//
// 任务：T-m7-graph-a2b-node-params · SA-0062 · 阶段 2 批次 **图族 A2b**
//
// ── 本文件负责的 13 个符号 ───────────────────────────────────────────────────
//
// 事件节点收尾（5）：
//   cudaGraphEventRecordNodeSetEvent      cudaGraphEventWaitNodeGetEvent
//   cudaGraphEventWaitNodeSetEvent        cudaGraphExecEventRecordNodeSetEvent
//   cudaGraphExecEventWaitNodeSetEvent
//
// host 节点（4）：
//   cudaGraphAddHostNode        cudaGraphHostNodeGetParams
//   cudaGraphHostNodeSetParams  cudaGraphExecHostNodeSetParams
//
// memset 节点（4）：
//   cudaGraphAddMemsetNode        cudaGraphMemsetNodeGetParams
//   cudaGraphMemsetNodeSetParams  cudaGraphExecMemsetNodeSetParams
//
// 它们的官方声明在 CUDA 13.0 的 `cuda_runtime_api.h` 里（只抄声明，不抄实现，
// AGENTS.md §7.2 净室要求）。13 个符号的原型**不在本文件重复抄写**（头文件已随
// toolkit 提供，且避免 tools/forward/gen_forwarders.py 的行扫描把「注释里的完整
// 签名」误判成「已实现的强定义」—— 它不区分注释与代码，见 graph_capture_chain.h
// 与 graph_lifecycle.h 的说明）。
//
// ── 实现方式：驱动 API 直通（与 graph_lifecycle.cc 同一套范式）──────────────
//
// 官方这一族是**驱动 API 的薄封装** → 我们走同一条路（同一个驱动函数、同样的
// 参数）→ 行为与官方逐项一致（实测表见 docs/reports/surface/SA-0062.md）。
// 驱动符号**全部 dlsym**，且版本后缀已三方核对（cuda.h 重命名表 + libcuda.so.1
// 实测导出表 + SA-0062.md §三）：**13 个全部取基名**（无 _v2 重命名）。
// 唯一的参数差异：驱动的 cuGraphAddMemsetNode / cuGraphExecMemsetNodeSetParams
// 比 runtime 多一个 `CUcontext ctx` 尾参 → 传 **NULL**（= current context，
// 驱动文档语义；runtime 的入参结构体里没有 ctx 字段，官方只能同样按当前
// 上下文解释 —— 见 SA-0062.md §五.2 的实测与论证）。
//
// ── 本批开始碰结构体（任务书 §一 的提醒）────────────────────────────────────
//
// cudaHostNodeParams ↔ CUDA_HOST_NODE_PARAMS（fn 指针 + userData，**直通不转换**，
// 回调在 launch 时才被调用）；cudaMemsetParams ↔ CUDA_MEMSET_NODE_PARAMS（dst /
// value / extent 等 6 字段）。两对的布局都用 `static_assert` 逐字段钉死
// （SA-0056 坑 #3 的版本陷阱：runtime 与驱动的结构体可能不同版本 —— 实测结论
// 与「runtime 的 V2 结构体与 v1 逐字节相同、驱动的 v2 多一个 ctx」的记录见
// SA-0062.md §五.1）。

#ifndef OPENCUDA_LIBCUDART_GRAPH_GRAPH_A2B_H_
#define OPENCUDA_LIBCUDART_GRAPH_GRAPH_A2B_H_

#include <cuda_runtime_api.h>

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的「图 A2b（事件/host/memset 节点 Get/Set）」实现被调用的次数
// （**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动 API 直通）」而不是「转发给官方」
// —— 这两条路径的**返回值完全一样**（本地路径必须与官方一致才有意义），光看
// 结果无法区分（与 graph_lifecycle.h 的 GraphLifecycleLocalCallCount 同一思路）。
//
// ⚠ 计数口径：13 个入口都是一次调用 +1（本批没有 _ptsz / 没有「调本文件内基名」
// 的二次入口，不存在 +2 的情形）。
uint64_t GraphA2bLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_GRAPH_GRAPH_A2B_H_
