// OpenCuda · libcudart · graph · 「exec 更新 + 通用 setter + 内存节点」（7 个符号）
//
// 任务：T-m7-graph-a3c-exec-update-mem-nodes · SA-0065 · 阶段 2 批次 **图族 A3c**
//
// ── 本文件负责的 7 个符号 ───────────────────────────────────────────────────
//
// exec 更新与通用 setter（3）：
//   cudaGraphExecUpdate        cudaGraphNodeSetParams
//   cudaGraphExecNodeSetParams
//
// 内存节点（4）：
//   cudaGraphAddMemAllocNode        cudaGraphMemAllocNodeGetParams
//   cudaGraphAddMemFreeNode         cudaGraphMemFreeNodeGetParams
//
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（只抄声明，不抄实现）。7 个原型
// **不在本文件复写**（头文件已随 toolkit 提供，且避免 tools/forward/gen_forwarders.py
// 的行扫描误判 —— 见 graph_capture_chain.h / graph_lifecycle.h / graph_a2b.h 的说明）。
//
// ── 实现方式：驱动 API 直通（与 graph_a2b.cc 同一套范式）────────────────────
//
// 官方这一族是**驱动 API 的薄封装** → 我们走同一条路（同一个驱动函数、同样的
// 参数）→ 行为与官方逐项一致（实测表见 docs/reports/surface/SA-0065.md）。
// 驱动符号**全部 dlsym**。版本后缀三方核对（cuda.h:130-250 重命名表 +
// libcuda.so.1 导出表 + SA-0065.md §三）：
//   cudaGraphExecUpdate → 取 **`cuGraphExecUpdate_v2`**（cuda.h:158 重命名；
//                         基名是旧 4 参形态 hErrorNode_out/updateResult_out）；
//   其余 6 个取**基名**（重命名表里没有它们，导出表实测也只有基名）。
// 本批**没有** ctx 尾参差异（与 A2b 的 memset 不同）→ 参数逐位对齐。
//
// ── 本批的结构体（任务书 §四 的重点）────────────────────────────────────────
//
// cudaMemAllocNodeParams ↔ CUDA_MEM_ALLOC_NODE_PARAMS（v1 别名；**v1 与 v2 逐字节
// 相同**，都是 120 字节）：poolProps（内含 CUmemPoolProps 的 reserved[54]）/
// accessDescs / accessDescCount / bytesize / dptr 五字段同偏移 → 指针直传。
// cudaMemFreeNodeParams ↔ CUDA_MEM_FREE_NODE_PARAMS：单字段 dptr（void* 与
// CUdeviceptr 同尺寸）→ 值直传 / 出参指针 reinterpret_cast。
// cudaGraphExecUpdateResultInfo ↔ CUgraphExecUpdateResultInfo：result + 两个节点
// 指针（24 字节）同偏移；两侧枚举值逐个相同（含错误码 910）→ 指针直传。
// cudaGraphNodeParams ↔ CUgraphNodeParams（tagged-union，256 字节）：type /
// reserved0 / 联合体 / reserved2 同布局 → 指针直传，分派由驱动做（我们不分派）。
// 全部用 `static_assert` 逐字段钉死（SA-0056 坑 #3 / SA-0062 §五.1 的教训：
// runtime 与驱动的版本/布局预设不能想当然）。

#ifndef OPENCUDA_LIBCUDART_GRAPH_GRAPH_A3C_H_
#define OPENCUDA_LIBCUDART_GRAPH_GRAPH_A3C_H_

#include <cuda_runtime_api.h>

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的「图 A3c（exec 更新 + 通用 setter + 内存节点）」实现被调用的次数
// （**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动 API 直通）」而不是「转发给官方」
// —— 这两条路径的**返回值完全一样**（本地路径必须与官方一致才有意义），光看
// 结果无法区分（与 graph_a2b.h 的 GraphA2bLocalCallCount 同一思路）。
//
// ⚠ 计数口径：7 个入口都是一次调用 +1（本批没有 _ptsz / 没有「调本文件内基名」
// 的二次入口，不存在 +2 的情形）。
uint64_t GraphA3cLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_GRAPH_GRAPH_A3C_H_