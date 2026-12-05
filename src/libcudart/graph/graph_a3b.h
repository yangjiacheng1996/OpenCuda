// OpenCuda · libcudart · graph · 「图族 A3b：kernel 节点家族」（7 个符号）
//
// 任务：T-m7-graph-a3b-kernel-nodes · SA-0064 · 阶段 2 批次 **图族 A3b**
//
// ── 本文件负责的 7 个符号 ─────────────────────────────────────────────────────
//
//   cudaGraphAddKernelNode             cudaGraphKernelNodeGetParams
//   cudaGraphKernelNodeSetParams       cudaGraphExecKernelNodeSetParams
//   cudaGraphKernelNodeGetAttribute    cudaGraphKernelNodeSetAttribute
//   cudaGraphKernelNodeCopyAttributes
//
// 它们的官方声明在 CUDA 13.0 的 `cuda_runtime_api.h` 里（只抄声明，不抄实现，
// AGENTS.md §7.2 净室要求）。7 个原型**不在本文件复写**（头文件已随 toolkit
// 提供，且避免 tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」
// 误判成「已实现的强定义」—— 见 graph_a2a.h 的说明）。
//
// ── 实现方式（实测表见 docs/reports/surface/SA-0064.md）──────────────────────
//
// A · 4 个带 params 结构体的 → **驱动直通 + 56B↔72B 结构体转换**：
//   cudaGraphAddKernelNode           → cuGraphAddKernelNode_v2
//   cudaGraphKernelNodeGetParams     → cuGraphKernelNodeGetParams_v2
//   cudaGraphKernelNodeSetParams     → cuGraphKernelNodeSetParams_v2
//   cudaGraphExecKernelNodeSetParams → cuGraphExecKernelNodeSetParams_v2
//   ⚠ 版本后缀来自 cuda.h:160-163 的重命名表 + libcuda.so.1 导出表双重核对
//     （基名是旧 v1 56B 形态；_v2 是 72B：尾部多 kern/ctx 两个字段）。
//   ⚠ **版本陷阱**（SA-0056 坑 #3 的实锤）：runtime 的 cudaKernelNodeParams
//     是 **56B**，驱动 CUDA_KERNEL_NODE_PARAMS(_v2/v3) 是 **72B** —— 前 56B
//     逐字段同偏移（func/gridDimX..Z/blockDimX..Z/sharedMemBytes/kernelParams/
//     extra），驱动多出的 kern@56 / ctx@64 是 runtime 结构体**没有的字段**。
//     → 不能指针直传，必须逐字段转换（本文件的 GraphA3bKernelParamsTo/FromDriver，
//       转换方向各一个，static_assert 在 .cc 里钉死全部偏移）。
//   ⚠ **官方对 func 的校验顺序**（实测，SA-0064.md §四）：
//       params == NULL            → 1  （cudaErrorInvalidValue）
//       params->func == NULL      → 98 （cudaErrorInvalidDeviceFunction ——
//                                        **驱动没有这个码**，是 runtime 自校验）
//     这两个守卫必须在调驱动**之前**做，否则驱动回 400/1 与官方不一致。
//     func 非 NULL 但非法（伪造指针 / 未注册句柄）→ 官方**段错误**或 400
//     （内部 cuKernelGetFunction 路径），属「伪造句柄」类（§9.2.1 第 4 条），
//     不进单测/差分，只留探针证据。
//
// B · 3 个 attribute 的 → **纯驱动直通**（无转换）：
//   cudaGraphKernelNodeGetAttribute  → cuGraphKernelNodeGetAttribute
//   cudaGraphKernelNodeSetAttribute  → cuGraphKernelNodeSetAttribute
//   cudaGraphKernelNodeCopyAttributes → cuGraphKernelNodeCopyAttributes
//   （这 3 个驱动侧**无 _v2**，导出表实测基名即当前形态。）
//   attr 枚举：cudaKernelNodeAttrID(=cudaLaunchAttributeID) 与
//   CUkernelNodeAttrID(=CUlaunchAttributeID) **逐值相同**（0..14 与 16，
//   static_assert 钉死）→ 原样 static_cast 直传。
//   值联合体：cudaLaunchAttributeValue 与 CUlaunchAttributeValue 同为 64B、
//   成员布局同源（static_assert 钉死 sizeof 与 pad）→ 指针 reinterpret_cast 直传。
//   错误路径实测全部 → 1，与驱动逐项一致 → 纯直通天然同码。
//
// ⚠ **成功路径的已知限制**（任务书 §四 的 PM 决策 + SA-0064.md §五的实测）：
//   官方 runtime 对 func 做**内部 stub→句柄转换**（实测：合法的原始 CUfunction
//   喂官方 cudaGraphAddKernelNode 也回 **400** —— 转换表在官方 runtime 内部，
//   净室约束下不可复刻）。纯 g++ 单测造不出「官方认可的 func」→ AddKernelNode /
//   ExecKernelNodeSetParams 的成功路径**不进单测**；Get/SetParams 与 attribute
//   的 round-trip 用**结构体转换层**（下方两个函数）+ 错误路径矩阵覆盖。
//   驱动层的成功路径已用「手写 PTX + cuModuleLoadData」夹具在**探针**里验证
//   （SA-0064.md §六：add/get/set/attr 全 0、读回逐字段一致）—— 夹具不进单测
//   （官方侧无法参与对照，见上）。
//
// ⚠ **注释风格的一条硬约束（PM 已实测的坑）** ───────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。所以本文件只用 // 行注释，
// 且注释里绝不写「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_GRAPH_GRAPH_A3B_H_
#define OPENCUDA_LIBCUDART_GRAPH_GRAPH_A3B_H_

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的「图族 A3b」实现被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动直通 + 转换）」而不是
// 「转发给官方」—— 这两条路径的返回值在错误路径上完全一样，光看结果无法
// 区分（与 graph_a2a.h 的 GraphA2aLocalCallCount 同一思路）。
//
// ⚠ 计数口径：7 个入口各 +1（一次调用只经过一个入口，无变体叠加）。
uint64_t GraphA3bLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

// ── 结构体转换钩子（任务书 §四「结构体 round-trip」的测试面）───────────────
//
// runtime 的 56B cudaKernelNodeParams ↔ 驱动的 72B CUDA_KERNEL_NODE_PARAMS_v2。
// 这两个钩子是 .cc 里 4 个直通实现**真正使用**的转换本体（不是为测试另写的
// 副本）—— 单测 dlsym 它们做 round-trip（runtime → driver → runtime 逐字段
// 相等 + kern/ctx 置 NULL），即任务书 §四 的「结构体 round-trip（不 launch）」。
//
// ⚠ 为什么是 extern "C" + `opencuda_` 前缀而不是命名空间函数：单测可执行
//   文件链接的是 opencuda_core（显式清单，**不含** src/libcudart/** 的实现
//   源）→ 命名空间函数在单测里链接不到；`opencuda_` 前缀命中版本脚本的
//   hook_patterns → 从产物导出、单测可 dlsym（与计数钩子同一手法）。
//   它们**不以 cuda 开头** → gen_forwarders.py 不会误判（见文件头说明）。
//
// 布局事实全部由 .cc 里的 static_assert 钉死（sizeof / 逐字段偏移 / 枚举值）：
// 前 56B 逐字段同偏移；驱动的 kern/ctx 在尾部（56/64），runtime 结构体没有
// 对应字段 → 入向置 NULL（驱动文档：kern 仅 func==NULL 时引用；ctx NULL =
// 当前上下文），出向丢弃（调用方永远看不到）。
extern "C" void opencuda_cudart_graph_a3b_params_to_driver(const struct cudaKernelNodeParams *src, CUDA_KERNEL_NODE_PARAMS_v2 *dst);
extern "C" void opencuda_cudart_graph_a3b_params_from_driver(const CUDA_KERNEL_NODE_PARAMS_v2 *src, struct cudaKernelNodeParams *dst);

#endif  // OPENCUDA_LIBCUDART_GRAPH_GRAPH_A3B_H_
