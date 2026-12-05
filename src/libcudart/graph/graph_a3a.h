// OpenCuda · libcudart · graph · 「memcpy 节点家族」（13 个符号）
//
// 任务：T-m7-graph-a3a-memcpy-nodes · SA-0063 · 阶段 2 批次 **图族 A3a**
//
// ── 本文件负责的 13 个符号 ───────────────────────────────────────────────────
//
// 结构体形态（5）：
//   cudaGraphAddMemcpyNode        cudaGraphMemcpyNodeGetParams
//   cudaGraphMemcpyNodeSetParams
//
// 1D 便利封装（2）：
//   cudaGraphAddMemcpyNode1D      cudaGraphMemcpyNodeSetParams1D
//
// 可执行图更新（2）：
//   cudaGraphExecMemcpyNodeSetParams   cudaGraphExecMemcpyNodeSetParams1D
//
// 符号便利封装（6，**显式转发** —— 见 graph_a3a.cc 头注释的完整论证）：
//   cudaGraphAddMemcpyNodeFromSymbol    cudaGraphAddMemcpyNodeToSymbol
//   cudaGraphMemcpyNodeSetParamsFromSymbol  cudaGraphMemcpyNodeSetParamsToSymbol
//   cudaGraphExecMemcpyNodeSetParamsFromSymbol
//   cudaGraphExecMemcpyNodeSetParamsToSymbol
//
// 官方声明在 CUDA 13.0 的 cuda_runtime_api.h（9785/9844/9913/9978/10013/
// 10040/10079/10125/10171/11925/11980/12043/12104 行）—— **只抄声明，不抄
// 实现**（AGENTS.md §7.2 净室要求）。13 条原型不在本文件复写（头文件已随
// toolkit 提供，且避免 tools/forward/gen_forwarders.py 的行扫描把「注释里的
// 完整签名」误判成「已实现的强定义」—— 它不区分注释与代码，见
// graph_capture_chain.h 的说明）。
//
// ── ⚠ 任务书的结构体对与实测不符（本批的第一个发现）─────────────────────────
//
// 任务书 §核心 写的是「cudaMemcpyNodeParams ↔ CUDA_MEMCPY_NODE_PARAMS」。
// **实测（CUDA 13.0 头文件 + 运行行为）：这 13 个符号的官方声明用的是
// cudaMemcpy3DParms（cuda_runtime_api.h:9785/10013/10040/11925），不是
// cudaMemcpyNodeParams。** cudaMemcpyNodeParams 只出现在 cudaGraphNodeParams
// 联合体的 memcpy 成员里（driver_types.h:3478，即 cudaGraphAddNode 那条泛型
// 路径 —— SA-0056 已钉死那对）。
// → 本批实际钉死并直通的是 **cudaMemcpy3DParms ↔ CUDA_MEMCPY3D** 这一对
//   （两者布局**不同**，必须逐字段转换，不能 reinterpret_cast —— 转换规则
//   全部实测，见 graph_a3a.cc §二）；cudaMemcpyNodeParams ↔
//   CUDA_MEMCPY_NODE_PARAMS 也按要求一并钉死（作为文档化上下文，两对结构体
//   的 copyParams 都在偏移 16）。详见 docs/reports/surface/SA-0063.md §1。
//
// ── 实现方式（两条路，按符号分）─────────────────────────────────────────────
//
// A · 7 个非符号符号 → **驱动直通 + 实测校验**（graph_a3a.cc 的 DriverGraphA3aApi）：
//   官方这一族是驱动 API 的薄封装：把 runtime 的「kind + 指针 + pitch/extent」
//   翻译成驱动的「memorytype + 指针 + pitch/height」，再交给驱动建节点/改参数。
//   我们走同一条路（同一个驱动函数、同样的翻译）→ 返回码与校验顺序天然跟随
//   实测（完整实测表见 docs/reports/surface/SA-0063.md）。
//   驱动符号全部 dlsym（cuGraphAddMemcpyNode / cuGraphMemcpyNodeGetParams /
//   cuGraphMemcpyNodeSetParams / cuGraphExecMemcpyNodeSetParams —— 导出表实测
//   **都没有 _v2**，基名即当前形态；cuda.h:140-245 的重命名表里也没有它们）。
//
// B · 6 个 FromSymbol/ToSymbol → **显式转发**（强定义 T + 实现体 = 转发）：
//   symbol → 设备地址的翻译需要 runtime **内部**的 fat-binary 登记表
//   （__cudaRegisterFatBinary / __cudaRegisterVar 建立）—— 与
//   cudaGetSymbolAddress / cudaMemcpyToSymbol / cudaMemcpyFromSymbol 是**同一
//   个依赖**（device_props_misc.cc 入口 10 的三条路判定：复刻登记表 ❌ /
//   驱动侧反查 ❌（cuModuleGetGlobal 要模块句柄+名字，没有「地址→名字」反查）/
//   自己解 ❌（循环依赖））。实测（SA-0063 探针 D 系列）：未注册符号一律 13
//   （cudaErrorInvalidSymbol），且**符号解析先于一切其它校验**（kind 非法 /
//   graph=NULL / node=NULL 都压不住它 —— R41/R42/R44）。
//   → 成功路径在纯 g++ 单测里造不出夹具（PM 决策，任务书 §五）；显式转发
//     保证错误路径与成功路径都**逐码一致**（我们就是官方那份在算）。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）───────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 → 产物里直接
// 缺这个符号 → 框架链接期起不来。所以本文件只用 // 行注释，且注释里绝不写
// 「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_GRAPH_GRAPH_A3A_H_
#define OPENCUDA_LIBCUDART_GRAPH_GRAPH_A3A_H_

#include <cuda_runtime_api.h>

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的「memcpy 节点家族·驱动直通侧」实现被调用的次数（**只读**观测
// 钩子 —— 与 graph_lifecycle.h 的 GraphLifecycleLocalCallCount 同一思路）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动直通）」而不是「转发给官方」。
//
// ⚠ 计数口径：**只有 7 个驱动直通的入口计数**（AddMemcpyNode /
//   AddMemcpyNode1D / GetParams / SetParams / SetParams1D /
//   ExecMemcpyNodeSetParams / ExecMemcpyNodeSetParams1D）。6 个
//   FromSymbol/ToSymbol 是显式转发 —— 它们的打点由转发层自动完成
//   （OPENCUDA_FORWARD_CUDA 内部 RecordCall(forwarded=true)），**不**计入
//   本钩子（本地路径计数必须诚实：转发不是本地实现）。
uint64_t GraphA3aLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_GRAPH_GRAPH_A3A_H_
