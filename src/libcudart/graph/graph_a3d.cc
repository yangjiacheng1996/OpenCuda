// OpenCuda · libcudart · graph · 「外部信号量节点 + 图上 user object」（10 个符号）
// —— 自研实现（全部驱动直通）
//
// 任务：T-m7-graph-a3d-ext-sem-user-obj · SA-0066 · 阶段 2 批次 **图族 A3d**
//
// ── 本文件负责的 10 个符号（路由：10/10 驱动直通，0 转发）──────────────────
//
// 外部信号量节点（8）→ 驱动直通：
//   cudaGraphAddExternalSemaphoresSignalNode        → cuGraphAddExternalSemaphoresSignalNode
//   cudaGraphAddExternalSemaphoresWaitNode          → cuGraphAddExternalSemaphoresWaitNode
//   cudaGraphExternalSemaphoresSignalNodeGetParams  → cuGraphExternalSemaphoresSignalNodeGetParams
//   cudaGraphExternalSemaphoresSignalNodeSetParams  → cuGraphExternalSemaphoresSignalNodeSetParams
//   cudaGraphExternalSemaphoresWaitNodeGetParams    → cuGraphExternalSemaphoresWaitNodeGetParams
//   cudaGraphExternalSemaphoresWaitNodeSetParams    → cuGraphExternalSemaphoresWaitNodeSetParams
//   cudaGraphExecExternalSemaphoresSignalNodeSetParams → cuGraphExecExternalSemaphoresSignalNodeSetParams
//   cudaGraphExecExternalSemaphoresWaitNodeSetParams   → cuGraphExecExternalSemaphoresWaitNodeSetParams
//
// 图上的 user object（2）→ 驱动直通：
//   cudaGraphRetainUserObject   → cuGraphRetainUserObject
//   cudaGraphReleaseUserObject  → cuGraphReleaseUserObject
//
// ── 为什么全部可以直通（实测论证，不是猜测）────────────────────────────────
//
// SA-0066 探针（2026-12-05 · CUDA 13.0 · RTX 4070 Laptop sm_89 · 每场景独立
// 进程 · 官方改名副本 vs 驱动直调并排比对）：**60+ 个非法点逐点同码**（全 1），
// 合法点全 0（退化节点 Add/Get/Set/ExecSet、user object retain/release 的
// 成功路径、Move 标志、count=2），唯一的段错误路径（numExtSems=1 + 数组 NULL）
// **两侧对称**。完整实测表：docs/reports/surface/SA-0066.md。
// → 官方 runtime 对这一族就是驱动的薄封装（零自产校验）→ 我们走同一条路，
//   行为天然一致；**我们侧不加任何检查**（SA-0060 的先例：加了反而会漂）。
//
// 驱动符号的版本后缀双重核对（与 SA-0063 的 Memcpy 4 符号同一结论）：
//   * libcuda.so.1 导出表（nm -D --defined-only）：10 个符号**只有基名、
//     没有 _v2**；
//   * cuda.h:140-245 的重命名表（#define cuXxx cuXxx_vN）：这 10 个**都不在**。
//   → dlsym 用基名即当前形态。
//
// ── 结构体对与转换（逐字段搬，不 reinterpret 整块）─────────────────────────
//
// runtime 侧 cudaExternalSemaphoreSignalNodeParams /
// cudaExternalSemaphoreWaitNodeParams（cuda_runtime_api.h:10713 等 10 处实测
// 抄录）↔ 驱动侧 CUDA_EXT_SEM_SIGNAL_NODE_PARAMS / CUDA_EXT_SEM_WAIT_NODE_PARAMS
// （cuda.h:19416 等 8 处实测抄录）。
//
// ⚠ **任务书说的 _v2 与实测不符**：cuda.h 里这 8 个驱动函数的声明用的是
// CUDA_EXT_SEM_SIGNAL_NODE_PARAMS / CUDA_EXT_SEM_WAIT_NODE_PARAMS —— 它们是
// **_v1 的 typedef**（cuda.h:4099/4118）。但 CUDA 13.0 的 v1 与 v2 布局逐
// 字段相同（extSemArray@0 + paramsArray@8 + numExtSems@16，sizeof 24；
// 探针 LAYOUT 行实测 8 个结构体全部一致）→ 本文件把 **v1/v2 × signal/wait ×
// runtime/driver 共 8 个结构体全部钉死**，转换按基名（= v1）走，版本比对锚点
// 见 §五的 static_assert 区。
//
// 三个字段全部实测同布局（sizeof 24；偏移 0/8/16）：
//   extSemArray  ：cudaExternalSemaphore_t*（struct CUexternalSemaphore_st*）
//                  ↔ CUexternalSemaphore*（struct CUextSemaphore_st*）——
//                  **不同的不完整结构体标签**、都是不透明指针 → reinterpret
//                  （SA-0052 的同一结论：官方 runtime 传的就是同一个指针对象）；
//   paramsArray  ：const cudaExternalSemaphore{Signal,Wait}Params* ↔
//                  const CUDA_EXTERNAL_SEMAPHORE_{SIGNAL,WAIT}_PARAMS* ——
//                  两侧元素结构体布局相同（SA-0052 的【SP】/【WP】实测）→
//                  reinterpret + sizeof 相等断言钉死；
//   numExtSems   ：unsigned int 原样。
//
// GetParams 的读回：驱动写驱动结构体 → **成功才**逐字段重建 runtime 结构体；
// 失败不写出参（§9.2.1 第 5 条「原样透传」—— 官方失败路径同样不写）。
// 读回的数组指针是**驱动内部分配**的存储（实测：Add 传 NULL 数组 → GetParams
// 读回非 NULL 指针、numExtSems=0）→ round-trip 断言只钉 rc 与 numExtSems，
// 不钉指针值（进程/分配相关，两侧都非 NULL 即可）。
//
// ── 校验顺序（实测：全部落在驱动，runtime 零前置校验）──────────────────────
//
// 这一族与 Memcpy 族（SA-0063 有 7 级 runtime 自产校验）**不同**：runtime 对
// NULL/非法参数一律透传给驱动，驱动回 1 → 官方回 1（逐点实测同码）。所以
// 本文件**没有校验顺序表** —— 顺序就是驱动内部的顺序，直通天然一致。
// 「两个参数同时非法」的场景（all_null / outnull_gnull_pzero / ur_all0 等）
// 实测两侧都是 1 → 同码达标（顺序经返回码不可分辨，记录在案）。
//
// ── 驱动 API 全部 dlsym（硬约束，与 graph_a3a.cc 相同）──────────────────────
//
// 构建期**绝不**引用 cuGraph*ExtSem* / cuGraph*UserObject* —— 那会给产物新增
// NEEDED libcuda.so.1 → 违反 ADR-002。运行时 dlopen("libcuda.so.1") + dlsym，
// 进程内只解析一次。**api.ok 要求 10 个符号全部可解析**（缺任何一个 → 整族
// 返回 cudaErrorInitializationError，不半成品上线）。
//
// ── 错误码映射 ─────────────────────────────────────────────────────────────
//
// 与 graph_a3a.cc 的 ToCudaError 同一套（数值逐个相同 → static_assert 钉死）。
// 本族实测只出现 0/1（外加对称段错误路径，不进测试）；default 分支按「两套
// 枚举刻意对齐」原样透传（801 之类出现在 import 族，不在本批）。

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

#include "common/driver_init.h"
#include "common/last_error.h"
#include "libcudart/graph/graph_a3d.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// 实测这 10 个入口**不在** cuda.h 的重命名表里、libcuda.so.1 导出表里也没有
// _v2（nm -D 实测）→ dlsym 用基名。我们仍自己写类型 + 字符串 dlsym，完全不受
// 宏影响。声明抄录自 cuda.h:19416/19447/19473/19522/19553/19579/20903/20947/
// 21412/21437（只抄声明，AGENTS.md §7.2）。
using DriverGraphAddExtSemSignalFn =
    CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t,
                 const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS*);
using DriverGraphAddExtSemWaitFn =
    CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t,
                 const CUDA_EXT_SEM_WAIT_NODE_PARAMS*);
using DriverGraphExtSemSignalGetParamsFn = CUresult (*)(CUgraphNode, CUDA_EXT_SEM_SIGNAL_NODE_PARAMS*);
using DriverGraphExtSemSignalSetParamsFn = CUresult (*)(CUgraphNode, const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS*);
using DriverGraphExtSemWaitGetParamsFn = CUresult (*)(CUgraphNode, CUDA_EXT_SEM_WAIT_NODE_PARAMS*);
using DriverGraphExtSemWaitSetParamsFn = CUresult (*)(CUgraphNode, const CUDA_EXT_SEM_WAIT_NODE_PARAMS*);
using DriverGraphExecExtSemSignalSetParamsFn =
    CUresult (*)(CUgraphExec, CUgraphNode, const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS*);
using DriverGraphExecExtSemWaitSetParamsFn =
    CUresult (*)(CUgraphExec, CUgraphNode, const CUDA_EXT_SEM_WAIT_NODE_PARAMS*);
using DriverGraphRetainUserObjectFn = CUresult (*)(CUgraph, CUuserObject, unsigned int, unsigned int);
using DriverGraphReleaseUserObjectFn = CUresult (*)(CUgraph, CUuserObject, unsigned int);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverGraphA3dApi {
  DriverGraphAddExtSemSignalFn graph_add_ext_sem_signal = nullptr;
  DriverGraphAddExtSemWaitFn graph_add_ext_sem_wait = nullptr;
  DriverGraphExtSemSignalGetParamsFn graph_ext_sem_signal_get_params = nullptr;
  DriverGraphExtSemSignalSetParamsFn graph_ext_sem_signal_set_params = nullptr;
  DriverGraphExtSemWaitGetParamsFn graph_ext_sem_wait_get_params = nullptr;
  DriverGraphExtSemWaitSetParamsFn graph_ext_sem_wait_set_params = nullptr;
  DriverGraphExecExtSemSignalSetParamsFn graph_exec_ext_sem_signal_set_params = nullptr;
  DriverGraphExecExtSemWaitSetParamsFn graph_exec_ext_sem_wait_set_params = nullptr;
  DriverGraphRetainUserObjectFn graph_retain_user_object = nullptr;
  DriverGraphReleaseUserObjectFn graph_release_user_object = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。库名不是绝对路径（AGENTS.md §8.2；
// 与 graph_a3a.cc 的 DriverHandle 同一做法与理由）。
void* DriverHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// 取驱动 API（进程内只解析一次）。
const DriverGraphA3dApi& GetDriverApi() {
  static DriverGraphA3dApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.graph_add_ext_sem_signal = reinterpret_cast<DriverGraphAddExtSemSignalFn>(
        dlsym(handle, "cuGraphAddExternalSemaphoresSignalNode"));
    api.graph_add_ext_sem_wait = reinterpret_cast<DriverGraphAddExtSemWaitFn>(
        dlsym(handle, "cuGraphAddExternalSemaphoresWaitNode"));
    api.graph_ext_sem_signal_get_params =
        reinterpret_cast<DriverGraphExtSemSignalGetParamsFn>(
            dlsym(handle, "cuGraphExternalSemaphoresSignalNodeGetParams"));
    api.graph_ext_sem_signal_set_params =
        reinterpret_cast<DriverGraphExtSemSignalSetParamsFn>(
            dlsym(handle, "cuGraphExternalSemaphoresSignalNodeSetParams"));
    api.graph_ext_sem_wait_get_params =
        reinterpret_cast<DriverGraphExtSemWaitGetParamsFn>(
            dlsym(handle, "cuGraphExternalSemaphoresWaitNodeGetParams"));
    api.graph_ext_sem_wait_set_params =
        reinterpret_cast<DriverGraphExtSemWaitSetParamsFn>(
            dlsym(handle, "cuGraphExternalSemaphoresWaitNodeSetParams"));
    api.graph_exec_ext_sem_signal_set_params =
        reinterpret_cast<DriverGraphExecExtSemSignalSetParamsFn>(
            dlsym(handle, "cuGraphExecExternalSemaphoresSignalNodeSetParams"));
    api.graph_exec_ext_sem_wait_set_params =
        reinterpret_cast<DriverGraphExecExtSemWaitSetParamsFn>(
            dlsym(handle, "cuGraphExecExternalSemaphoresWaitNodeSetParams"));
    api.graph_retain_user_object = reinterpret_cast<DriverGraphRetainUserObjectFn>(
        dlsym(handle, "cuGraphRetainUserObject"));
    api.graph_release_user_object = reinterpret_cast<DriverGraphReleaseUserObjectFn>(
        dlsym(handle, "cuGraphReleaseUserObject"));
    // 10 个全部可解析才算 ok（缺一个 → 整族返回 3，不半成品上线）。
    api.ok = api.graph_add_ext_sem_signal != nullptr && api.graph_add_ext_sem_wait != nullptr &&
             api.graph_ext_sem_signal_get_params != nullptr &&
             api.graph_ext_sem_signal_set_params != nullptr &&
             api.graph_ext_sem_wait_get_params != nullptr &&
             api.graph_ext_sem_wait_set_params != nullptr &&
             api.graph_exec_ext_sem_signal_set_params != nullptr &&
             api.graph_exec_ext_sem_wait_set_params != nullptr &&
             api.graph_retain_user_object != nullptr && api.graph_release_user_object != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 与 graph_a3a.cc 的 ToCudaError 同一套（数值逐个相同 → static_assert 钉死）。
// last-error 写点：S2 一切同步失败都写 / S3 成功 no-op。
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) ==
                  static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) ==
                  static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CONTEXT) ==
                  static_cast<int>(cudaErrorDeviceUninitialized),
              "CUDA_ERROR_INVALID_CONTEXT 必须与 cudaErrorDeviceUninitialized 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) ==
                  static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");
// 本族实测只出现 0/1；1 的数值契约钉死（错误路径的验收基准）。
static_assert(static_cast<int>(cudaErrorInvalidValue) == 1, "cudaErrorInvalidValue == 1");

cudaError_t ToCudaError(CUresult result) {
  // last-error 写点（S2：一切同步失败都写；S3：成功 no-op）。
  const cudaError_t oc_mapped_ = [result] {
    switch (result) {
      case CUDA_SUCCESS:
        return cudaSuccess;
      case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;
      case CUDA_ERROR_NOT_INITIALIZED:
        return cudaErrorInitializationError;
      case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorDeviceUninitialized;
      case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
      default:
        // 其余的码：驱动的 CUresult 与 runtime 的 cudaError_t 数值逐个相同
        // （两套枚举是刻意对齐的）。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// ════════════════════════════════════════════════════════════════════════════
// 五、布局钉死（换 CUDA 版本时若布局漂了，编译期就报错）
//
// 数值来源：CUDA 13.0 头文件 + 编译期 offsetof 实测转储
// （docs/reports/surface/SA-0066.md §2 有完整转储，8 个结构体全部 sizeof=24、
//  偏移 0/8/16）。
// ════════════════════════════════════════════════════════════════════════════

// 不透明句柄：runtime 与 driver 必须是**同一个类型** → 可以直接互传
// （static_assert 跨 TU 不可见，每个 TU 各自钉 —— 与 graph_a3a.cc 同一做法）。
static_assert(std::is_same<cudaGraph_t, CUgraph>::value,
              "cudaGraph_t 必须就是 CUgraph（同一个不透明指针类型）");
static_assert(std::is_same<cudaGraphExec_t, CUgraphExec>::value,
              "cudaGraphExec_t 必须就是 CUgraphExec（同一个不透明指针类型）");
static_assert(std::is_same<cudaGraphNode_t, CUgraphNode>::value,
              "cudaGraphNode_t 必须就是 CUgraphNode（同一个不透明指针类型）");
// user object：两侧 typedef 都指向 struct CUuserObject_st（driver_types.h:3033 /
// cuda.h:304 实测抄录）→ 同一个类型，直接互传。
static_assert(std::is_same<cudaUserObject_t, CUuserObject>::value,
              "cudaUserObject_t 必须就是 CUuserObject（同一个不透明指针类型）");

// ── runtime 侧：cudaExternalSemaphoreSignalNodeParams（本批 8 个直通符号的
//    入参/出参；cuda_runtime_api.h:10713/10746/10774/12388 实测抄录）─────────
static_assert(sizeof(struct cudaExternalSemaphoreSignalNodeParams) == 24,
              "cudaExternalSemaphoreSignalNodeParams 必须 24 字节");
static_assert(offsetof(struct cudaExternalSemaphoreSignalNodeParams, extSemArray) == 0,
              "extSemArray 偏移必须为 0");
static_assert(offsetof(struct cudaExternalSemaphoreSignalNodeParams, paramsArray) == 8,
              "paramsArray 偏移必须为 8");
static_assert(offsetof(struct cudaExternalSemaphoreSignalNodeParams, numExtSems) == 16,
              "numExtSems 偏移必须为 16");

// V2（cudaGraphNodeParams 联合体的成员用 V2；本批 8 个函数的声明用 V1 ——
// 两者 CUDA 13.0 布局相同，都钉死做版本比对）。
static_assert(sizeof(struct cudaExternalSemaphoreSignalNodeParamsV2) == 24,
              "cudaExternalSemaphoreSignalNodeParamsV2 必须 24 字节");
static_assert(offsetof(struct cudaExternalSemaphoreSignalNodeParamsV2, extSemArray) == 0 &&
                  offsetof(struct cudaExternalSemaphoreSignalNodeParamsV2, paramsArray) == 8 &&
                  offsetof(struct cudaExternalSemaphoreSignalNodeParamsV2, numExtSems) == 16,
              "V2 字段偏移必须为 0/8/16");

// ── runtime 侧：cudaExternalSemaphoreWaitNodeParams（10824/10857/10885/12436）──
static_assert(sizeof(struct cudaExternalSemaphoreWaitNodeParams) == 24,
              "cudaExternalSemaphoreWaitNodeParams 必须 24 字节");
static_assert(offsetof(struct cudaExternalSemaphoreWaitNodeParams, extSemArray) == 0,
              "wait extSemArray 偏移必须为 0");
static_assert(offsetof(struct cudaExternalSemaphoreWaitNodeParams, paramsArray) == 8,
              "wait paramsArray 偏移必须为 8");
static_assert(offsetof(struct cudaExternalSemaphoreWaitNodeParams, numExtSems) == 16,
              "wait numExtSems 偏移必须为 16");
static_assert(sizeof(struct cudaExternalSemaphoreWaitNodeParamsV2) == 24,
              "cudaExternalSemaphoreWaitNodeParamsV2 必须 24 字节");
static_assert(offsetof(struct cudaExternalSemaphoreWaitNodeParamsV2, extSemArray) == 0 &&
                  offsetof(struct cudaExternalSemaphoreWaitNodeParamsV2, paramsArray) == 8 &&
                  offsetof(struct cudaExternalSemaphoreWaitNodeParamsV2, numExtSems) == 16,
              "wait V2 字段偏移必须为 0/8/16");

// ── 驱动侧：CUDA_EXT_SEM_SIGNAL_NODE_PARAMS（= _v1 的 typedef，cuda.h:4099；
//    8 个驱动函数声明实测用的就是它，**不是** _v2 —— 任务书 §四 的说法与
//    CUDA 13.0 实际声明不符，v1/v2 布局相同，四个都钉）─────────────────────
static_assert(sizeof(CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v1) == 24,
              "CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v1 必须 24 字节");
static_assert(offsetof(CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v1, extSemArray) == 0 &&
                  offsetof(CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v1, paramsArray) == 8 &&
                  offsetof(CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v1, numExtSems) == 16,
              "drv sig v1 字段偏移必须为 0/8/16");
static_assert(sizeof(CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v2) == 24,
              "CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v2 必须 24 字节");
static_assert(offsetof(CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v2, extSemArray) == 0 &&
                  offsetof(CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v2, paramsArray) == 8 &&
                  offsetof(CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v2, numExtSems) == 16,
              "drv sig v2 字段偏移必须为 0/8/16");

// ── 驱动侧：CUDA_EXT_SEM_WAIT_NODE_PARAMS（= _v1 的 typedef，cuda.h:4118）────
static_assert(sizeof(CUDA_EXT_SEM_WAIT_NODE_PARAMS_v1) == 24,
              "CUDA_EXT_SEM_WAIT_NODE_PARAMS_v1 必须 24 字节");
static_assert(offsetof(CUDA_EXT_SEM_WAIT_NODE_PARAMS_v1, extSemArray) == 0 &&
                  offsetof(CUDA_EXT_SEM_WAIT_NODE_PARAMS_v1, paramsArray) == 8 &&
                  offsetof(CUDA_EXT_SEM_WAIT_NODE_PARAMS_v1, numExtSems) == 16,
              "drv wait v1 字段偏移必须为 0/8/16");
static_assert(sizeof(CUDA_EXT_SEM_WAIT_NODE_PARAMS_v2) == 24,
              "CUDA_EXT_SEM_WAIT_NODE_PARAMS_v2 必须 24 字节");
static_assert(offsetof(CUDA_EXT_SEM_WAIT_NODE_PARAMS_v2, extSemArray) == 0 &&
                  offsetof(CUDA_EXT_SEM_WAIT_NODE_PARAMS_v2, paramsArray) == 8 &&
                  offsetof(CUDA_EXT_SEM_WAIT_NODE_PARAMS_v2, numExtSems) == 16,
              "drv wait v2 字段偏移必须为 0/8/16");

// ── 版本比对（任务书 §六.3 的第二半）────────────────────────────────────────
// runtime V1/V2 与驱动 v1/v2 的三字段必须**同偏移同大小** —— 若未来某个版本
// 只动一侧的布局，上面的逐字段断言会先炸；这组锚点保证「逐字段搬」在任何
// 一侧漂版时都不会静默搬错。
static_assert(sizeof(struct cudaExternalSemaphoreSignalNodeParams) ==
                  sizeof(CUDA_EXT_SEM_SIGNAL_NODE_PARAMS),
              "signal 节点参数：runtime 与驱动（基名=v1）必须同大小");
static_assert(offsetof(struct cudaExternalSemaphoreSignalNodeParams, extSemArray) ==
                  offsetof(CUDA_EXT_SEM_SIGNAL_NODE_PARAMS, extSemArray) &&
                  offsetof(struct cudaExternalSemaphoreSignalNodeParams, paramsArray) ==
                      offsetof(CUDA_EXT_SEM_SIGNAL_NODE_PARAMS, paramsArray) &&
                  offsetof(struct cudaExternalSemaphoreSignalNodeParams, numExtSems) ==
                      offsetof(CUDA_EXT_SEM_SIGNAL_NODE_PARAMS, numExtSems),
              "signal 节点参数：三字段必须同偏移（版本比对锚点）");
static_assert(sizeof(struct cudaExternalSemaphoreWaitNodeParams) ==
                  sizeof(CUDA_EXT_SEM_WAIT_NODE_PARAMS),
              "wait 节点参数：runtime 与驱动（基名=v1）必须同大小");
static_assert(offsetof(struct cudaExternalSemaphoreWaitNodeParams, extSemArray) ==
                  offsetof(CUDA_EXT_SEM_WAIT_NODE_PARAMS, extSemArray) &&
                  offsetof(struct cudaExternalSemaphoreWaitNodeParams, paramsArray) ==
                      offsetof(CUDA_EXT_SEM_WAIT_NODE_PARAMS, paramsArray) &&
                  offsetof(struct cudaExternalSemaphoreWaitNodeParams, numExtSems) ==
                      offsetof(CUDA_EXT_SEM_WAIT_NODE_PARAMS, numExtSems),
              "wait 节点参数：三字段必须同偏移（版本比对锚点）");
// V1 == V2（runtime 侧与驱动侧各自）：CUDA 13.0 实测布局相同。
static_assert(sizeof(struct cudaExternalSemaphoreSignalNodeParams) ==
                  sizeof(struct cudaExternalSemaphoreSignalNodeParamsV2) &&
                  sizeof(CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v1) ==
                  sizeof(CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v2) &&
                  sizeof(struct cudaExternalSemaphoreWaitNodeParams) ==
                  sizeof(struct cudaExternalSemaphoreWaitNodeParamsV2) &&
                  sizeof(CUDA_EXT_SEM_WAIT_NODE_PARAMS_v1) ==
                  sizeof(CUDA_EXT_SEM_WAIT_NODE_PARAMS_v2),
              "V1 与 V2 必须同大小（CUDA 13.0 实测）");

// ── paramsArray 元素结构体：两侧布局必须相同（reinterpret 的前提；SA-0052 的
//    【SP】/【WP】结论 —— 逐元素逐字段相同的实测）。只钉 sizeof 相等：元素
//    内部布局由 SA-0052 的逐字段表覆盖，本批只搬指针不搬元素。
static_assert(sizeof(struct cudaExternalSemaphoreSignalParams) ==
                  sizeof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS),
              "signal params 元素：runtime 与驱动必须同大小（SA-0052【SP】）");
static_assert(sizeof(struct cudaExternalSemaphoreWaitParams) ==
                  sizeof(CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS),
              "wait params 元素：runtime 与驱动必须同大小（SA-0052【WP】）");

// ── 枚举值契约 ─────────────────────────────────────────────────────────────
static_assert(static_cast<int>(cudaGraphUserObjectMove) == 1, "cudaGraphUserObjectMove == 1");
static_assert(static_cast<int>(CU_GRAPH_USER_OBJECT_MOVE) == 1, "CU_GRAPH_USER_OBJECT_MOVE == 1");
static_assert(static_cast<int>(cudaGraphUserObjectMove) ==
                  static_cast<int>(CU_GRAPH_USER_OBJECT_MOVE),
              "Move 标志两侧必须同值（直通按整数透传，不丢信息）");
// 节点类型（读回断言用；driver_types.h:3399/3400 实测抄录）。
static_assert(static_cast<int>(cudaGraphNodeTypeExtSemaphoreSignal) == 8,
              "cudaGraphNodeTypeExtSemaphoreSignal == 8");
static_assert(static_cast<int>(cudaGraphNodeTypeExtSemaphoreWait) == 9,
              "cudaGraphNodeTypeExtSemaphoreWait == 9");

// ── ABI 守卫：10 个入口的**参数类型**必须与官方声明逐字一致 ────────────────
//
// 抄错字段就是**编译错误**，不会变成静默的 ABI 漂移。原型抄录自
// cuda_runtime_api.h:10713/10824/10746/10774/10857/10885/12388/12436/12839/
// 12864（CUDA 13.0 实测）。
static_assert(std::is_same<decltype(&::cudaGraphAddExternalSemaphoresSignalNode),
                            cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                            const cudaGraphNode_t*, size_t,
                                            const struct cudaExternalSemaphoreSignalNodeParams*)>::value,
              "cudaGraphAddExternalSemaphoresSignalNode 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphAddExternalSemaphoresWaitNode),
                            cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                            const cudaGraphNode_t*, size_t,
                                            const struct cudaExternalSemaphoreWaitNodeParams*)>::value,
              "cudaGraphAddExternalSemaphoresWaitNode 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExternalSemaphoresSignalNodeGetParams),
                            cudaError_t (*)(cudaGraphNode_t,
                                            struct cudaExternalSemaphoreSignalNodeParams*)>::value,
              "cudaGraphExternalSemaphoresSignalNodeGetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExternalSemaphoresSignalNodeSetParams),
                            cudaError_t (*)(cudaGraphNode_t,
                                            const struct cudaExternalSemaphoreSignalNodeParams*)>::value,
              "cudaGraphExternalSemaphoresSignalNodeSetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExternalSemaphoresWaitNodeGetParams),
                            cudaError_t (*)(cudaGraphNode_t,
                                            struct cudaExternalSemaphoreWaitNodeParams*)>::value,
              "cudaGraphExternalSemaphoresWaitNodeGetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExternalSemaphoresWaitNodeSetParams),
                            cudaError_t (*)(cudaGraphNode_t,
                                            const struct cudaExternalSemaphoreWaitNodeParams*)>::value,
              "cudaGraphExternalSemaphoresWaitNodeSetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExecExternalSemaphoresSignalNodeSetParams),
                            cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t,
                                            const struct cudaExternalSemaphoreSignalNodeParams*)>::value,
              "cudaGraphExecExternalSemaphoresSignalNodeSetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExecExternalSemaphoresWaitNodeSetParams),
                            cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t,
                                            const struct cudaExternalSemaphoreWaitNodeParams*)>::value,
              "cudaGraphExecExternalSemaphoresWaitNodeSetParams 的参数类型必须与官方声明逐字一致");
// ⚠ 这两个官方声明带默认实参（__dv(1)/__dv(0)，C++ 下展开为 = 1/= 0）——
//   默认实参**不是**函数类型的一部分 → decltype 比对不受影响；本文件的定义
//   按 C++ 规则**不得**重复默认实参（声明已给）。
static_assert(std::is_same<decltype(&::cudaGraphRetainUserObject),
                            cudaError_t (*)(cudaGraph_t, cudaUserObject_t, unsigned int,
                                            unsigned int)>::value,
              "cudaGraphRetainUserObject 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphReleaseUserObject),
                            cudaError_t (*)(cudaGraph_t, cudaUserObject_t,
                                            unsigned int)>::value,
              "cudaGraphReleaseUserObject 的参数类型必须与官方声明逐字一致");

// ── 跨侧转换（逐字段搬；数组指针 reinterpret —— 依据见文件头「结构体对」）──

CUDA_EXT_SEM_SIGNAL_NODE_PARAMS ToDriverSigParams(
    const struct cudaExternalSemaphoreSignalNodeParams& p) {
  CUDA_EXT_SEM_SIGNAL_NODE_PARAMS c = {};
  c.extSemArray = reinterpret_cast<CUexternalSemaphore*>(p.extSemArray);
  c.paramsArray =
      reinterpret_cast<const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*>(p.paramsArray);
  c.numExtSems = p.numExtSems;
  return c;
}

void FromDriverSigParams(const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS& c,
                         struct cudaExternalSemaphoreSignalNodeParams* out) {
  out->extSemArray = reinterpret_cast<cudaExternalSemaphore_t*>(c.extSemArray);
  out->paramsArray =
      reinterpret_cast<const struct cudaExternalSemaphoreSignalParams*>(c.paramsArray);
  out->numExtSems = c.numExtSems;
}

CUDA_EXT_SEM_WAIT_NODE_PARAMS ToDriverWaitParams(
    const struct cudaExternalSemaphoreWaitNodeParams& p) {
  CUDA_EXT_SEM_WAIT_NODE_PARAMS c = {};
  c.extSemArray = reinterpret_cast<CUexternalSemaphore*>(p.extSemArray);
  c.paramsArray =
      reinterpret_cast<const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS*>(p.paramsArray);
  c.numExtSems = p.numExtSems;
  return c;
}

void FromDriverWaitParams(const CUDA_EXT_SEM_WAIT_NODE_PARAMS& c,
                          struct cudaExternalSemaphoreWaitNodeParams* out) {
  out->extSemArray = reinterpret_cast<cudaExternalSemaphore_t*>(c.extSemArray);
  out->paramsArray =
      reinterpret_cast<const struct cudaExternalSemaphoreWaitParams*>(c.paramsArray);
  out->numExtSems = c.numExtSems;
}

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t GraphA3dLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// A 组 · 外部信号量节点（8 个）：驱动直通
//
// 校验全部在驱动（实测：runtime 零前置校验，非法点逐点同码）→ 本文件只做
// 「结构体逐字段搬 + 透传」。NULL params 透传 NULL（不解引用）。
// ════════════════════════════════════════════════════════════════════════════

// ── cudaGraphAddExternalSemaphoresSignalNode ────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10713）：按 signal 节点参数往图里加节点。
// 实测锚点（SA-0066.md §3）：全 NULL/双 NULL/graph NULL/params NULL/out NULL
// → 1；退化参数（numExtSems=0 + 数组 NULL）→ **0**（合法夹具）；
// numExtSems=1 + 数组 NULL → **两侧对称段错误**（不进测试，§9.2.1 第 3 条）。
extern "C" cudaError_t cudaGraphAddExternalSemaphoresSignalNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, const struct cudaExternalSemaphoreSignalNodeParams *nodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphAddExternalSemaphoresSignalNode);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3dApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS* dp = nullptr;
  CUDA_EXT_SEM_SIGNAL_NODE_PARAMS conv = {};
  if (nodeParams != nullptr) {
    conv = ToDriverSigParams(*nodeParams);
    dp = &conv;
  }
  // deps/numDeps 原样透传（deps=NULL && numDeps>0 由驱动拒为 1，实测）。
  return ToCudaError(api.graph_add_ext_sem_signal(
      reinterpret_cast<CUgraphNode*>(pGraphNode), reinterpret_cast<CUgraph>(graph),
      reinterpret_cast<const CUgraphNode*>(pDependencies), numDependencies, dp));
}

// ── cudaGraphAddExternalSemaphoresWaitNode ──────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10824）：wait 节点版。实测与 signal 版逐点
// 同码（SA-0066.md §3 的 aw_ 系列）。
extern "C" cudaError_t cudaGraphAddExternalSemaphoresWaitNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, const struct cudaExternalSemaphoreWaitNodeParams *nodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphAddExternalSemaphoresWaitNode);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3dApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const CUDA_EXT_SEM_WAIT_NODE_PARAMS* dp = nullptr;
  CUDA_EXT_SEM_WAIT_NODE_PARAMS conv = {};
  if (nodeParams != nullptr) {
    conv = ToDriverWaitParams(*nodeParams);
    dp = &conv;
  }
  return ToCudaError(api.graph_add_ext_sem_wait(
      reinterpret_cast<CUgraphNode*>(pGraphNode), reinterpret_cast<CUgraph>(graph),
      reinterpret_cast<const CUgraphNode*>(pDependencies), numDependencies, dp));
}

// ── cudaGraphExternalSemaphoresSignalNodeGetParams ──────────────────────────
//
// 官方声明（cuda_runtime_api.h:10746）：读回 signal 节点的参数。
// 实测：node NULL → 1（出参 NULL 也 1）；退化节点 + 合法出参 → 0，读回
// numExtSems=0、**数组指针非 NULL**（驱动内部分配的存储 —— Add 时传的是
// NULL，读回不是 NULL → round-trip 只钉 rc 与 numExtSems，不钉指针值）。
// 失败不写出参（§9.2.1 第 5 条）。
// ⚠ 出参 NULL 必须**提前拒**（单测抓到的真分歧）：官方与驱动对「合法节点 +
// NULL 出参」都回 1（nd_get_onull 实测）—— 我们若用本地驱动结构体调驱动，
// 驱动看不到 NULL 出参 → 会回 0 → 分歧。a3a 的 GetParams 同款显式检查。
extern "C" cudaError_t cudaGraphExternalSemaphoresSignalNodeGetParams(cudaGraphNode_t hNode, struct cudaExternalSemaphoreSignalNodeParams *params_out) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExternalSemaphoresSignalNodeGetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3dApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 出参 NULL → 1（镜像驱动/官方实测行为；node NULL 不用查 —— 驱动自己拒，
  // 透传天然同码）。
  if (params_out == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  CUDA_EXT_SEM_SIGNAL_NODE_PARAMS c = {};
  const CUresult rc =
      api.graph_ext_sem_signal_get_params(reinterpret_cast<CUgraphNode>(hNode), &c);
  if (rc != CUDA_SUCCESS) {
    return ToCudaError(rc);
  }
  FromDriverSigParams(c, params_out);
  return ToCudaError(rc);
}

// ── cudaGraphExternalSemaphoresSignalNodeSetParams ──────────────────────────
//
// 官方声明（cuda_runtime_api.h:10774）：改 signal 节点的参数。
// 实测：node NULL → 1（params NULL 或零值都 1）；退化节点 + 零值参数 → 0。
extern "C" cudaError_t cudaGraphExternalSemaphoresSignalNodeSetParams(cudaGraphNode_t hNode, const struct cudaExternalSemaphoreSignalNodeParams *nodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExternalSemaphoresSignalNodeSetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3dApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS* dp = nullptr;
  CUDA_EXT_SEM_SIGNAL_NODE_PARAMS conv = {};
  if (nodeParams != nullptr) {
    conv = ToDriverSigParams(*nodeParams);
    dp = &conv;
  }
  return ToCudaError(
      api.graph_ext_sem_signal_set_params(reinterpret_cast<CUgraphNode>(hNode), dp));
}

// ── cudaGraphExternalSemaphoresWaitNodeGetParams ────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10857）：wait 版读回。实测与 signal 版逐点同码
// （含「合法节点 + NULL 出参 → 1」—— signal 版同款提前拒的理由见上）。
extern "C" cudaError_t cudaGraphExternalSemaphoresWaitNodeGetParams(cudaGraphNode_t hNode, struct cudaExternalSemaphoreWaitNodeParams *params_out) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExternalSemaphoresWaitNodeGetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3dApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (params_out == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  CUDA_EXT_SEM_WAIT_NODE_PARAMS c = {};
  const CUresult rc =
      api.graph_ext_sem_wait_get_params(reinterpret_cast<CUgraphNode>(hNode), &c);
  if (rc != CUDA_SUCCESS) {
    return ToCudaError(rc);
  }
  FromDriverWaitParams(c, params_out);
  return ToCudaError(rc);
}

// ── cudaGraphExternalSemaphoresWaitNodeSetParams ────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10885）：wait 版改参数。实测与 signal 版逐点同码。
extern "C" cudaError_t cudaGraphExternalSemaphoresWaitNodeSetParams(cudaGraphNode_t hNode, const struct cudaExternalSemaphoreWaitNodeParams *nodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExternalSemaphoresWaitNodeSetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3dApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const CUDA_EXT_SEM_WAIT_NODE_PARAMS* dp = nullptr;
  CUDA_EXT_SEM_WAIT_NODE_PARAMS conv = {};
  if (nodeParams != nullptr) {
    conv = ToDriverWaitParams(*nodeParams);
    dp = &conv;
  }
  return ToCudaError(
      api.graph_ext_sem_wait_set_params(reinterpret_cast<CUgraphNode>(hNode), dp));
}

// ── cudaGraphExecExternalSemaphoresSignalNodeSetParams ──────────────────────
//
// 官方声明（cuda_runtime_api.h:12388）：改**可执行图**里 signal 节点的参数。
// 实测：exec/node/params 全 NULL → 1；exec NULL + params 零值 → 1；合法
// exec（空图实例化）+ node NULL → 1；退化节点入图后实例化（exec rc=0）+
// 零值参数 → **0**；合法 exec + node + NULL 参数 → 1。
// ⚠ 本批**不实例化含真实信号量的图、不 launch**（全链不进差分，ISSUE-0007；
//   退化节点的实例化实测安全，exec_set 场景已覆盖）。
extern "C" cudaError_t cudaGraphExecExternalSemaphoresSignalNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t hNode, const struct cudaExternalSemaphoreSignalNodeParams *nodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExecExternalSemaphoresSignalNodeSetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3dApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS* dp = nullptr;
  CUDA_EXT_SEM_SIGNAL_NODE_PARAMS conv = {};
  if (nodeParams != nullptr) {
    conv = ToDriverSigParams(*nodeParams);
    dp = &conv;
  }
  return ToCudaError(api.graph_exec_ext_sem_signal_set_params(
      reinterpret_cast<CUgraphExec>(hGraphExec), reinterpret_cast<CUgraphNode>(hNode), dp));
}

// ── cudaGraphExecExternalSemaphoresWaitNodeSetParams ────────────────────────
//
// 官方声明（cuda_runtime_api.h:12436）：wait 版。实测与 signal 版逐点同码。
extern "C" cudaError_t cudaGraphExecExternalSemaphoresWaitNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t hNode, const struct cudaExternalSemaphoreWaitNodeParams *nodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExecExternalSemaphoresWaitNodeSetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3dApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const CUDA_EXT_SEM_WAIT_NODE_PARAMS* dp = nullptr;
  CUDA_EXT_SEM_WAIT_NODE_PARAMS conv = {};
  if (nodeParams != nullptr) {
    conv = ToDriverWaitParams(*nodeParams);
    dp = &conv;
  }
  return ToCudaError(api.graph_exec_ext_sem_wait_set_params(
      reinterpret_cast<CUgraphExec>(hGraphExec), reinterpret_cast<CUgraphNode>(hNode), dp));
}

// ════════════════════════════════════════════════════════════════════════════
// B 组 · 图上的 user object（2 个）：驱动直通
//
// 与 SA-0060 的基名三件套（cudaUserObjectCreate/Retain/Release）同一判定：
// 校验全在驱动（实测：graph/object NULL、count=0、flags=99、count=UINT_MAX
// → 官方与驱动逐点同码 1；Move/count=2/超释放 → 两侧同码 0，超释放**饱和
// 不崩**）。我们侧零自产校验。
//
// 引用计数语义（实测，SA-0066.md §4）：
//   * retain(count, 0)  ：图新增 count 个引用（引用计数 +count）；
//   * retain(count, Move)：**移动**调用方的 count 个引用给图（不新增）；
//   * release(count)    ：图释放 count 个引用；计数归零 → 析构回调触发
//                         （NO_DESTRUCTOR_SYNC 下**异步**，只断言事件不断言时序）；
//   * cudaGraphDestroy  ：**释放图持有的全部引用**（实测 dtor 触发）。
// ════════════════════════════════════════════════════════════════════════════

// ── cudaGraphRetainUserObject ───────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12839）：给图保留 user object 引用。
// ⚠ 官方声明带默认实参（count=1、flags=0）→ 本定义按 C++ 规则**不重复**
//   默认实参（重复给会编译错误）；ABI 由上面的 decltype 守卫钉死。
// 实测：graph/object 任一 NULL → 1；count=0 → 1；flags=99 → 1；
// count=UINT_MAX → 1；合法 + Move / count=2 → 0。
extern "C" cudaError_t cudaGraphRetainUserObject(cudaGraph_t graph, cudaUserObject_t object, unsigned int count, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaGraphRetainUserObject);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3dApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // graph/object 都是不透明指针且两侧同类型（static_assert 已钉）→ 直传。
  return ToCudaError(api.graph_retain_user_object(reinterpret_cast<CUgraph>(graph),
                                                  reinterpret_cast<CUuserObject>(object), count,
                                                  flags));
}

// ── cudaGraphReleaseUserObject ──────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12864）：图释放 user object 引用。
// 实测：graph/object 任一 NULL → 1；count=0 → 1。
// ⚠ **超释放（图释放它从未持有的引用）是 UB 区路径，不进测试**（2026-12-05
//   uo_seq1/2/3 探针，两侧对称）：rc=0，但引用计数**真的减了**（create(2) →
//   图超释放 → 2→1）且析构可能触发（1→0 → dtor）；此后再 graph_destroy →
//   **段错误**。文档明说「释放不持有的引用是 undefined behavior」→ §9.2.1
//   第 3 条排除；证据在 SA-0066.md §5。实现侧无需配合（直通天然同码）。
extern "C" cudaError_t cudaGraphReleaseUserObject(cudaGraph_t graph, cudaUserObject_t object, unsigned int count) {
  OPENCUDA_RECORD_LOCAL(cudaGraphReleaseUserObject);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA3dApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_release_user_object(reinterpret_cast<CUgraph>(graph),
                                                   reinterpret_cast<CUuserObject>(object), count));
}

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是本地路径」而不是「转发给官方」。
// 这个名字不以 `cuda` / `__cuda` 开头 → gen_forwarders.py 不会把它当成
// 「已实现的 CUDA 符号」（与 graph_a3a.cc 的钩子同一做法）。
extern "C" unsigned long long opencuda_cudart_graph_a3d_local_count(void) {
  return static_cast<unsigned long long>(::opencuda::cudart::GraphA3dLocalCallCount());
}
