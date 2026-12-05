// OpenCuda · libcudart · graph · 「外部信号量节点 + 图上 user object」（10 个符号）
//
// 任务：T-m7-graph-a3d-ext-sem-user-obj · SA-0066 · 阶段 2 批次 **图族 A3d**
// （图族最后一批；上游 SA-0056 §八）
//
// ── 本文件负责的 10 个符号 ───────────────────────────────────────────────────
//
// 外部信号量节点（8，全部**驱动直通**）：
//   cudaGraphAddExternalSemaphoresSignalNode      cudaGraphAddExternalSemaphoresWaitNode
//   cudaGraphExternalSemaphoresSignalNodeGetParams
//   cudaGraphExternalSemaphoresSignalNodeSetParams
//   cudaGraphExternalSemaphoresWaitNodeGetParams
//   cudaGraphExternalSemaphoresWaitNodeSetParams
//   cudaGraphExecExternalSemaphoresSignalNodeSetParams
//   cudaGraphExecExternalSemaphoresWaitNodeSetParams
//
// 图上的 user object（2，全部**驱动直通**；基名 cudaUserObject* 已由 SA-0060 直通）：
//   cudaGraphRetainUserObject   cudaGraphReleaseUserObject
//
// 官方声明在 CUDA 13.0 的 cuda_runtime_api.h（10713/10746/10774/10824/10857/
// 10885/12388/12436/12839/12864 行）—— **只抄声明，不抄实现**（AGENTS.md §7.2
// 净室要求）。10 条原型不在本文件复写（头文件已随 toolkit 提供，且避免
// tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」误判成
// 「已实现的强定义」—— 它不区分注释与代码，见 graph_capture_chain.h 的说明）。
//
// ── 实现方式：10 个符号全部驱动直通（实测论证）──────────────────────────────
//
// 官方这一族是驱动 API 的**薄封装**：SA-0066 探针（每场景独立进程，官方改名
// 副本 vs 驱动直调并排比对，60+ 个非法点）**逐点同码**（全 1；合法点全 0；
// 唯一的段错误路径两侧对称）→ 我们走同一条路（同一个驱动函数、同样的参数），
// 返回码与校验顺序天然跟随实测。**我们侧不加任何自产校验**（SA-0060 的先例：
// 加了反而会漂）。完整实测表见 docs/reports/surface/SA-0066.md。
//
// 驱动符号全部 dlsym（构建期绝不引用 cuGraph*ExtSem* / cuGraph*UserObject* →
// 不产生 NEEDED libcuda.so.1，ADR-002）。版本后缀双重核对：libcuda.so.1 导出表
// （nm -D）**只有基名、没有 _v2**；cuda.h:140-245 的重命名表里也没有这 10 个
// → 基名即当前形态（与 SA-0063 的 Memcpy 4 符号同一结论）。
//
// ── 结构体对（任务书 §四 的 _v2 说法与实际声明不符 —— 本批实测发现）────────
//
// 任务书写 params 结构体是 CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v2 /
// CUDA_EXT_SEM_WAIT_NODE_PARAMS_v2。**实测（CUDA 13.0 cuda.h:19416/19447/
// 19473/19522/19553/19579/20903/20947）**：这 8 个驱动函数的声明用的是
// CUDA_EXT_SEM_SIGNAL_NODE_PARAMS / CUDA_EXT_SEM_WAIT_NODE_PARAMS —— 它们是
// **_v1 的 typedef**（cuda.h:4099/4118）。但 CUDA 13.0 里 v1 与 v2 布局**逐
// 字段相同**（都是 extSemArray@0 + paramsArray@8 + numExtSems@16，sizeof 24）
// → 钉死全部四个（v1/v2 × signal/wait）+ runtime 侧 V1/V2 共 8 个结构体，
// 版本比对锚点 = 三字段同偏移同大小（graph_a3d.cc §五）。
// runtime 侧对应 cudaExternalSemaphoreSignalNodeParams /
// cudaExternalSemaphoreWaitNodeParams（cuda_runtime_api.h:10713 等实测抄录；
// V1/V2 同样布局相同）→ 逐字段搬（3 个字段；数组指针 reinterpret —— 两侧
// 元素结构体布局相同，SA-0052 的【SP】/【WP】结论）。
//
// ── 夹具结论（任务书 §七.1；实测表见 SA-0066.md §2/§3）─────────────────────
//
// 1. **真实信号量节点：本机造不出** → 已知限制。导入路径全部不可观测：
//    cudaImportExternalSemaphore(OPAQUE_FD, fd=-1) → 官方 801 == 驱动 801；
//    Timeline 类型 fd=-1 → 1；本机无 /dev/dma_heap；/dev/dri/renderD128 是
//    faux_driver（造不出 sync_file）；NvSci 未装（与 SA-0052 的结论一致）。
//    **不伪造句柄**（§9.2.1 第 4 条）。
// 2. **退化节点（numExtSems=0 + 数组 NULL）：两侧都合法（实测 rc=0）** →
//    这是本批可用的成功路径夹具：Add → GetParams/SetParams/ExecSetParams
//    round-trip 全部可测（节点类型实测 8=Signal / 9=Wait；含退化节点的图
//    可实例化，exec_rc=0）。**不实例化、不 launch**（全链不进差分，
//    ISSUE-0007；执行语义不在本批范围）。
// 3. **numExtSems=1 + 数组 NULL：两侧都段错误**（实测 EXIT=139 对称）→
//    不进测试（§9.2.1 第 3 条），记录在案。
// 4. 图上 user object：基名已由 SA-0060 直通 → 本批 round-trip 用
//    「创建(initialRefcount=1) → 图 retain → 用户 release（对象仍活 = 图持有
//    引用）→ 图 release → 析构回调触发」观测引用计数（NO_DESTRUCTOR_SYNC 下
//    析构**异步**，只断言 rc + 析构事件，不断言时序 —— SA-0060 同款纪律）。
//    ⚠ **超释放（图释放从未持有的引用）是 UB 区**：rc=0 但计数真减、析构可
//    能触发、**随后 graph_destroy 段错误**（两侧对称，uo_seq1/2/3 实测）→
//    不进测试（§9.2.1 第 3 条），证据在 SA-0066.md §5。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）───────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 → 产物里直接
// 缺这个符号 → 框架链接期起不来。所以本文件只用 // 行注释，且注释里绝不写
// 「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_GRAPH_GRAPH_A3D_H_
#define OPENCUDA_LIBCUDART_GRAPH_GRAPH_A3D_H_

#include <cuda_runtime_api.h>

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的「外部信号量节点 + 图上 user object」实现被调用的次数（**只读**
// 观测钩子 —— 与 graph_lifecycle.h 的 GraphLifecycleLocalCallCount 同一思路）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动直通）」而不是「转发给官方」。
//
// ⚠ 计数口径：10 个入口全部是驱动直通 → 一次公开调用 +1（本批没有转发符号，
// 也没有「变体 → 基名」的二次计数）。
uint64_t GraphA3dLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_GRAPH_GRAPH_A3D_H_
