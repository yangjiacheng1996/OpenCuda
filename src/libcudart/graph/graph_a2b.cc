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
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（只抄声明，不抄实现）。13 个原型
// **不在本文件复写**（头文件已随 toolkit 提供，且避免 tools/forward/gen_forwarders.py
// 的行扫描误判 —— 见 graph_capture_chain.h / graph_lifecycle.h 的说明）。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、路由表：13 个符号全部走「驱动直通」（依据 = cuda.h 重命名表 + libcuda.so.1
//     实测导出表 + SA-0062.md §三，三方核对）
// ════════════════════════════════════════════════════════════════════════════
//
//   cudaGraphEventRecordNodeSetEvent    → cuGraphEventRecordNodeSetEvent（基名）
//   cudaGraphEventWaitNodeGetEvent      → cuGraphEventWaitNodeGetEvent（基名）
//   cudaGraphEventWaitNodeSetEvent      → cuGraphEventWaitNodeSetEvent（基名）
//   cudaGraphExecEventRecordNodeSetEvent→ cuGraphExecEventRecordNodeSetEvent（基名）
//   cudaGraphExecEventWaitNodeSetEvent  → cuGraphExecEventWaitNodeSetEvent（基名）
//   cudaGraphAddHostNode                → cuGraphAddHostNode（基名）
//   cudaGraphHostNodeGetParams          → cuGraphHostNodeGetParams（基名）
//   cudaGraphHostNodeSetParams          → cuGraphHostNodeSetParams（基名）
//   cudaGraphExecHostNodeSetParams      → cuGraphExecHostNodeSetParams（基名）
//   cudaGraphAddMemsetNode              → cuGraphAddMemsetNode（基名，**多一个
//                                         CUcontext ctx 尾参 → 传 NULL**，见 §三）
//   cudaGraphMemsetNodeGetParams        → cuGraphMemsetNodeGetParams（基名）
//   cudaGraphMemsetNodeSetParams        → cuGraphMemsetNodeSetParams（基名）
//   cudaGraphExecMemsetNodeSetParams    → cuGraphExecMemsetNodeSetParams（基名，
//                                         同样多 ctx 尾参 → 传 NULL）
//
//   ⚠ 与 A1（SA-0056）不同：**这 13 个驱动函数全都没有版本后缀重命名**
//   （cuda.h:140-240 的重命名表里没有它们；libcuda.so.1 导出表实测也只有基名）。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、结构体 ABI 钉死（本批新增的两对 —— 任务书 §一 的重点）
// ════════════════════════════════════════════════════════════════════════════
//
// 1. cudaHostNodeParams ↔ CUDA_HOST_NODE_PARAMS（driver 侧别名 = v1）：
//    fn（宿主回调指针）+ userData，两个字段同偏移同尺寸（实测都是 16 字节，
//    SA-0062.md §五.1）→ 指针 reinterpret_cast 直传，**直通不转换**。
//    回调在 **launch 时**才被调用（不是 Add/Set 时）→ 单测用静态函数计数验证。
//    ⚠ 版本陷阱核对（SA-0056 坑 #3）：runtime 的 cudaHostNodeParamsV2 与
//    cudaHostNodeParams **逐字节相同**（driver_types.h 里两个结构体字段一致）；
//    驱动的 CUDA_HOST_NODE_PARAMS_v2 与 v1 也逐字节相同 → 四方同布局，直传安全。
// 2. cudaMemsetParams ↔ CUDA_MEMSET_NODE_PARAMS（driver 侧别名 = v1）：
//    dst / pitch / value / elementSize / width / height 六个字段同偏移同尺寸
//    （实测都是 40 字节，SA-0062.md §五.1）→ 指针直传。
//    ⚠ 版本陷阱的实测结论（与任务书 §二的预设**不同**，详见 SA-0062.md §五.1）：
//      * runtime 的 cudaMemsetParamsV2 与 cudaMemsetParams **逐字节相同**
//        （都没有 ctx 字段）——「V2」只是前向兼容的占位名；
//      * 驱动的 CUDA_MEMSET_NODE_PARAMS_**v2** 比 v1 **多一个 CUcontext ctx**
//        （48 vs 40 字节）—— 它只用在 CUgraphNodeParams 联合体里（AddNode 路径）；
//      * 独立的 cuGraphAddMemsetNode / cuGraphExecMemsetNodeSetParams 收的是
//        **v1 结构体 + 单独的 ctx 尾参**（cuda.h:18936 / 20695）→ 本批走的就是
//        这条：结构体 40 字节直传，ctx 传 NULL（= current context）。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、memset 的 ctx 尾参为什么传 NULL
// ════════════════════════════════════════════════════════════════════════════
//
// 驱动文档语义：ctx == NULL 表示「用当前上下文」。runtime 的入参结构体里
// **没有** ctx 字段（cudaMemsetParams 六字段，实测见上）→ 官方 runtime 只能
// 按「调用时的当前上下文」解释；本文件的入口先 EnsureDriverInitialized()
// 保证有 current context（SA-0039 范式），再传 NULL → 与官方同语义。
// 行为证据（单测 + 探针，SA-0062.md §四/§五.3）：memset 节点 launch 后目的区
// 逐字节置位（1D 与 2D pitch 两种形态）—— 与官方改名副本逐项一致。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、驱动 API 全部 dlsym（硬约束，与 graph_lifecycle.cc 相同）
// ════════════════════════════════════════════════════════════════════════════
//
// 构建期**绝不**引用 cuGraph* —— 那会给产物新增 `NEEDED libcuda.so.1` →
// 违反 ADR-002。运行时 dlopen("libcuda.so.1") + dlsym，进程内只解析一次。
// **每个驱动入口单独判空**（猜名字会静默拿到 nullptr）。
//
// ════════════════════════════════════════════════════════════════════════════
// 五、官方行为实测（2026-12-05 · CUDA 13.0 · RTX 4070 Laptop sm_89）
// ════════════════════════════════════════════════════════════════════════════
//
// 完整实测表（含全部错误路径与校验顺序）见 docs/reports/surface/SA-0062.md。
// 本文件是**纯直通**：不做任何入参改写（唯一的「改写」是 memset 两个驱动入口
// 补 NULL ctx 尾参 —— 见 §三）→ 返回码与校验顺序天然跟随驱动。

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
#include "libcudart/graph/graph_a2b.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠ cuda.h 里 cuGraph* 一批入口会被版本重命名宏改写（cuda.h:140-240）。我们
//    **自己写类型 + 用字符串 dlsym**，就完全不受那些宏影响。
//    这 13 个驱动函数实测**都没有** _v2 变体（导出表核对，SA-0062.md §三）。
using DriverEventRecordNodeSetEventFn = CUresult (*)(CUgraphNode, CUevent);
using DriverEventWaitNodeGetEventFn = CUresult (*)(CUgraphNode, CUevent*);
using DriverEventWaitNodeSetEventFn = CUresult (*)(CUgraphNode, CUevent);
using DriverExecEventRecordNodeSetEventFn = CUresult (*)(CUgraphExec, CUgraphNode, CUevent);
using DriverExecEventWaitNodeSetEventFn = CUresult (*)(CUgraphExec, CUgraphNode, CUevent);
using DriverGraphAddHostNodeFn =
    CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t,
                 const CUDA_HOST_NODE_PARAMS*);
using DriverGraphHostNodeGetParamsFn = CUresult (*)(CUgraphNode, CUDA_HOST_NODE_PARAMS*);
using DriverGraphHostNodeSetParamsFn = CUresult (*)(CUgraphNode, const CUDA_HOST_NODE_PARAMS*);
using DriverGraphExecHostNodeSetParamsFn =
    CUresult (*)(CUgraphExec, CUgraphNode, const CUDA_HOST_NODE_PARAMS*);
using DriverGraphAddMemsetNodeFn = CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*,
                                                size_t, const CUDA_MEMSET_NODE_PARAMS*,
                                                CUcontext);
using DriverGraphMemsetNodeGetParamsFn = CUresult (*)(CUgraphNode, CUDA_MEMSET_NODE_PARAMS*);
using DriverGraphMemsetNodeSetParamsFn = CUresult (*)(CUgraphNode, const CUDA_MEMSET_NODE_PARAMS*);
using DriverGraphExecMemsetNodeSetParamsFn =
    CUresult (*)(CUgraphExec, CUgraphNode, const CUDA_MEMSET_NODE_PARAMS*, CUcontext);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverGraphA2bApi {
  DriverEventRecordNodeSetEventFn event_record_node_set_event = nullptr;
  DriverEventWaitNodeGetEventFn event_wait_node_get_event = nullptr;
  DriverEventWaitNodeSetEventFn event_wait_node_set_event = nullptr;
  DriverExecEventRecordNodeSetEventFn exec_event_record_node_set_event = nullptr;
  DriverExecEventWaitNodeSetEventFn exec_event_wait_node_set_event = nullptr;
  DriverGraphAddHostNodeFn graph_add_host_node = nullptr;
  DriverGraphHostNodeGetParamsFn graph_host_node_get_params = nullptr;
  DriverGraphHostNodeSetParamsFn graph_host_node_set_params = nullptr;
  DriverGraphExecHostNodeSetParamsFn graph_exec_host_node_set_params = nullptr;
  DriverGraphAddMemsetNodeFn graph_add_memset_node = nullptr;
  DriverGraphMemsetNodeGetParamsFn graph_memset_node_get_params = nullptr;
  DriverGraphMemsetNodeSetParamsFn graph_memset_node_set_params = nullptr;
  DriverGraphExecMemsetNodeSetParamsFn graph_exec_memset_node_set_params = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。库名不是绝对路径（AGENTS.md §8.2；
// 与 graph_lifecycle.cc 的 DriverHandle 同一做法与理由）。
void* DriverHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// 取驱动 API（进程内只解析一次）。13 个入口逐个判空（§四）。
const DriverGraphA2bApi& GetDriverApi() {
  static DriverGraphA2bApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.event_record_node_set_event = reinterpret_cast<DriverEventRecordNodeSetEventFn>(
        dlsym(handle, "cuGraphEventRecordNodeSetEvent"));
    api.event_wait_node_get_event = reinterpret_cast<DriverEventWaitNodeGetEventFn>(
        dlsym(handle, "cuGraphEventWaitNodeGetEvent"));
    api.event_wait_node_set_event = reinterpret_cast<DriverEventWaitNodeSetEventFn>(
        dlsym(handle, "cuGraphEventWaitNodeSetEvent"));
    api.exec_event_record_node_set_event = reinterpret_cast<DriverExecEventRecordNodeSetEventFn>(
        dlsym(handle, "cuGraphExecEventRecordNodeSetEvent"));
    api.exec_event_wait_node_set_event = reinterpret_cast<DriverExecEventWaitNodeSetEventFn>(
        dlsym(handle, "cuGraphExecEventWaitNodeSetEvent"));
    api.graph_add_host_node = reinterpret_cast<DriverGraphAddHostNodeFn>(
        dlsym(handle, "cuGraphAddHostNode"));
    api.graph_host_node_get_params = reinterpret_cast<DriverGraphHostNodeGetParamsFn>(
        dlsym(handle, "cuGraphHostNodeGetParams"));
    api.graph_host_node_set_params = reinterpret_cast<DriverGraphHostNodeSetParamsFn>(
        dlsym(handle, "cuGraphHostNodeSetParams"));
    api.graph_exec_host_node_set_params = reinterpret_cast<DriverGraphExecHostNodeSetParamsFn>(
        dlsym(handle, "cuGraphExecHostNodeSetParams"));
    api.graph_add_memset_node = reinterpret_cast<DriverGraphAddMemsetNodeFn>(
        dlsym(handle, "cuGraphAddMemsetNode"));
    api.graph_memset_node_get_params = reinterpret_cast<DriverGraphMemsetNodeGetParamsFn>(
        dlsym(handle, "cuGraphMemsetNodeGetParams"));
    api.graph_memset_node_set_params = reinterpret_cast<DriverGraphMemsetNodeSetParamsFn>(
        dlsym(handle, "cuGraphMemsetNodeSetParams"));
    api.graph_exec_memset_node_set_params = reinterpret_cast<DriverGraphExecMemsetNodeSetParamsFn>(
        dlsym(handle, "cuGraphExecMemsetNodeSetParams"));
    api.ok = api.event_record_node_set_event != nullptr &&
             api.event_wait_node_get_event != nullptr && api.event_wait_node_set_event != nullptr &&
             api.exec_event_record_node_set_event != nullptr &&
             api.exec_event_wait_node_set_event != nullptr && api.graph_add_host_node != nullptr &&
             api.graph_host_node_get_params != nullptr &&
             api.graph_host_node_set_params != nullptr &&
             api.graph_exec_host_node_set_params != nullptr && api.graph_add_memset_node != nullptr &&
             api.graph_memset_node_get_params != nullptr &&
             api.graph_memset_node_set_params != nullptr &&
             api.graph_exec_memset_node_set_params != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 与 graph_lifecycle.cc 的 ToCudaError 同一套（这一族实测可能返回的码逐个
// static_assert 钉死同值）。last-error 写点：S2 一切同步失败都写 / S3 成功 no-op。
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) == static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_OUT_OF_MEMORY) == static_cast<int>(cudaErrorMemoryAllocation),
              "CUDA_ERROR_OUT_OF_MEMORY 必须与 cudaErrorMemoryAllocation 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) ==
                  static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CONTEXT) ==
                  static_cast<int>(cudaErrorDeviceUninitialized),
              "CUDA_ERROR_INVALID_CONTEXT 必须与 cudaErrorDeviceUninitialized 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) ==
                  static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");
static_assert(static_cast<int>(CUDA_ERROR_DEINITIALIZED) == static_cast<int>(cudaErrorCudartUnloading),
              "CUDA_ERROR_DEINITIALIZED 必须与 cudaErrorCudartUnloading 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_SUPPORTED) == static_cast<int>(cudaErrorNotSupported),
              "CUDA_ERROR_NOT_SUPPORTED 必须与 cudaErrorNotSupported 同值");
static_assert(static_cast<int>(CUDA_ERROR_UNKNOWN) == static_cast<int>(cudaErrorUnknown),
              "CUDA_ERROR_UNKNOWN 必须与 cudaErrorUnknown 同值");

cudaError_t ToCudaError(CUresult result) {
  // last-error 写点（S2：一切同步失败都写；S3：成功 no-op）。
  const cudaError_t oc_mapped_ = [result] {
    switch (result) {
      case CUDA_SUCCESS:
        return cudaSuccess;
      case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;
      case CUDA_ERROR_OUT_OF_MEMORY:
        return cudaErrorMemoryAllocation;
      case CUDA_ERROR_NOT_INITIALIZED:
        return cudaErrorInitializationError;
      case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorDeviceUninitialized;
      case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
      case CUDA_ERROR_DEINITIALIZED:
        return cudaErrorCudartUnloading;
      case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
      case CUDA_ERROR_UNKNOWN:
        return cudaErrorUnknown;
      default:
        // 其余的码：驱动的 CUresult 与 runtime 的 cudaError_t 数值逐个相同
        // （两套枚举是刻意对齐的；graph_lifecycle.cc 已实测 900/901/906 等）。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// ════════════════════════════════════════════════════════════════════════════
// 布局钉死（换 CUDA 版本时若布局漂了，编译期就报错）
// ════════════════════════════════════════════════════════════════════════════

// 不透明句柄：runtime 与 driver 必须是**同一个类型** → 可以直接互传。
static_assert(std::is_same<cudaGraph_t, CUgraph>::value,
              "cudaGraph_t 必须就是 CUgraph（同一个不透明指针类型）");
static_assert(std::is_same<cudaGraphExec_t, CUgraphExec>::value,
              "cudaGraphExec_t 必须就是 CUgraphExec（同一个不透明指针类型）");
static_assert(std::is_same<cudaGraphNode_t, CUgraphNode>::value,
              "cudaGraphNode_t 必须就是 CUgraphNode（同一个不透明指针类型）");
static_assert(std::is_same<cudaEvent_t, CUevent>::value,
              "cudaEvent_t 必须就是 CUevent（同一个不透明指针类型）");

// ── host 节点参数（本批第一对结构体）────────────────────────────────────────
//
// runtime 的 cudaHostNodeParams ↔ 驱动的 CUDA_HOST_NODE_PARAMS（= v1 别名）：
// 逐字段钉死（fn / userData 同偏移；整体同尺寸）→ 指针可直传。
static_assert(sizeof(cudaHostNodeParams) == sizeof(CUDA_HOST_NODE_PARAMS),
              "cudaHostNodeParams 与 CUDA_HOST_NODE_PARAMS 必须同尺寸");
static_assert(offsetof(cudaHostNodeParams, fn) == offsetof(CUDA_HOST_NODE_PARAMS, fn),
              "fn 偏移必须一致");
static_assert(offsetof(cudaHostNodeParams, userData) == offsetof(CUDA_HOST_NODE_PARAMS, userData),
              "userData 偏移必须一致");

// 版本陷阱核对（SA-0056 坑 #3）：runtime 的 V2 与 v1、驱动的 v2 与 v1 四方
// 同布局（实测都是 16 字节 / fn@0 / userData@8，SA-0062.md §五.1）。
static_assert(sizeof(cudaHostNodeParamsV2) == sizeof(cudaHostNodeParams),
              "cudaHostNodeParamsV2 必须与 cudaHostNodeParams 同尺寸（实测逐字节相同）");
static_assert(sizeof(CUDA_HOST_NODE_PARAMS_v2) == sizeof(CUDA_HOST_NODE_PARAMS),
              "CUDA_HOST_NODE_PARAMS_v2 必须与 v1 同尺寸（实测逐字节相同）");

// 回调指针的 ABI：两侧的 fn 都必须是**普通函数指针**（Linux 上 CUDART_CB 与
// CUDA_CB 都是空 → 同一调用约定）→ 指针值可直传，launch 时驱动调用它。
static_assert(std::is_same<decltype(cudaHostNodeParams::fn), void (*)(void*)>::value,
              "cudaHostNodeParams::fn 必须是普通函数指针（Linux 无 stdcall 后缀）");
static_assert(std::is_same<decltype(CUDA_HOST_NODE_PARAMS::fn), void (*)(void*)>::value,
              "CUDA_HOST_NODE_PARAMS::fn 必须是普通函数指针（Linux 无 stdcall 后缀）");

// ── memset 节点参数（本批第二对结构体）──────────────────────────────────────
//
// runtime 的 cudaMemsetParams ↔ 驱动的 CUDA_MEMSET_NODE_PARAMS（= v1 别名）：
// 六个字段逐一同偏移；整体同尺寸（实测都是 40 字节）→ 指针可直传。
static_assert(sizeof(cudaMemsetParams) == sizeof(CUDA_MEMSET_NODE_PARAMS),
              "cudaMemsetParams 与 CUDA_MEMSET_NODE_PARAMS(v1) 必须同尺寸");
static_assert(offsetof(cudaMemsetParams, dst) == offsetof(CUDA_MEMSET_NODE_PARAMS, dst),
              "dst 偏移必须一致");
static_assert(offsetof(cudaMemsetParams, pitch) == offsetof(CUDA_MEMSET_NODE_PARAMS, pitch),
              "pitch 偏移必须一致");
static_assert(offsetof(cudaMemsetParams, value) == offsetof(CUDA_MEMSET_NODE_PARAMS, value),
              "value 偏移必须一致");
static_assert(offsetof(cudaMemsetParams, elementSize) ==
                  offsetof(CUDA_MEMSET_NODE_PARAMS, elementSize),
              "elementSize 偏移必须一致");
static_assert(offsetof(cudaMemsetParams, width) == offsetof(CUDA_MEMSET_NODE_PARAMS, width),
              "width 偏移必须一致");
static_assert(offsetof(cudaMemsetParams, height) == offsetof(CUDA_MEMSET_NODE_PARAMS, height),
              "height 偏移必须一致");
// dst 的类型不同（void* vs CUdeviceptr=unsigned long long）→ 尺寸必须一致
// 才能直传（x86_64 上都是 8 字节）。
static_assert(sizeof(cudaMemsetParams::dst) == sizeof(CUDA_MEMSET_NODE_PARAMS::dst),
              "dst 字段尺寸必须一致（void* vs CUdeviceptr）");

// 版本陷阱核对（任务书 §二 的预设与实测**不同**，SA-0062.md §五.1）：
//   * runtime 的 cudaMemsetParamsV2 与 cudaMemsetParams 逐字节相同（都没有 ctx）；
//   * 驱动的 CUDA_MEMSET_NODE_PARAMS_v2 = v1 的六字段 + 尾部追加 ctx（48 字节）。
// 本批的驱动入口收 **v1** 结构体 + 单独 ctx 尾参 → 下面两条钉死「v2 = v1 + ctx」
// 的关系（ctx 恰好在 v1 尺寸的偏移上 → 即使将来有代码拿 v2 当 v1 用，前 40
// 字节也一致；但本文件**不做**这种转换，只走 v1 + NULL ctx 的官方形态）。
static_assert(sizeof(cudaMemsetParamsV2) == sizeof(cudaMemsetParams),
              "cudaMemsetParamsV2 必须与 cudaMemsetParams 同尺寸（实测逐字节相同）");
static_assert(offsetof(CUDA_MEMSET_NODE_PARAMS_v2, ctx) == sizeof(CUDA_MEMSET_NODE_PARAMS),
              "驱动的 v2 必须是 v1 六字段 + 尾部 ctx（ctx 偏移 == v1 尺寸）");

// ── ABI 守卫：13 个入口的**参数类型**必须与官方声明逐字一致 ────────────────
//
// 抄错字段就是**编译错误**，不会变成静默的 ABI 漂移（任务书 §七）。
static_assert(std::is_same<decltype(&::cudaGraphEventRecordNodeSetEvent),
                           cudaError_t (*)(cudaGraphNode_t, cudaEvent_t)>::value,
              "cudaGraphEventRecordNodeSetEvent 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphEventWaitNodeGetEvent),
                           cudaError_t (*)(cudaGraphNode_t, cudaEvent_t*)>::value,
              "cudaGraphEventWaitNodeGetEvent 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphEventWaitNodeSetEvent),
                           cudaError_t (*)(cudaGraphNode_t, cudaEvent_t)>::value,
              "cudaGraphEventWaitNodeSetEvent 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExecEventRecordNodeSetEvent),
                           cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t,
                                           cudaEvent_t)>::value,
              "cudaGraphExecEventRecordNodeSetEvent 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExecEventWaitNodeSetEvent),
                           cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t,
                                           cudaEvent_t)>::value,
              "cudaGraphExecEventWaitNodeSetEvent 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphAddHostNode),
                           cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                           const cudaGraphNode_t*, size_t,
                                           const struct cudaHostNodeParams*)>::value,
              "cudaGraphAddHostNode 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphHostNodeGetParams),
                           cudaError_t (*)(cudaGraphNode_t,
                                           struct cudaHostNodeParams*)>::value,
              "cudaGraphHostNodeGetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphHostNodeSetParams),
                           cudaError_t (*)(cudaGraphNode_t,
                                           const struct cudaHostNodeParams*)>::value,
              "cudaGraphHostNodeSetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExecHostNodeSetParams),
                           cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t,
                                           const struct cudaHostNodeParams*)>::value,
              "cudaGraphExecHostNodeSetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphAddMemsetNode),
                           cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                           const cudaGraphNode_t*, size_t,
                                           const struct cudaMemsetParams*)>::value,
              "cudaGraphAddMemsetNode 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphMemsetNodeGetParams),
                           cudaError_t (*)(cudaGraphNode_t,
                                           struct cudaMemsetParams*)>::value,
              "cudaGraphMemsetNodeGetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphMemsetNodeSetParams),
                           cudaError_t (*)(cudaGraphNode_t,
                                           const struct cudaMemsetParams*)>::value,
              "cudaGraphMemsetNodeSetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExecMemsetNodeSetParams),
                           cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t,
                                           const struct cudaMemsetParams*)>::value,
              "cudaGraphExecMemsetNodeSetParams 的参数类型必须与官方声明逐字一致");

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t GraphA2bLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 13 个符号：驱动直通（纯透传 —— 不做任何入参改写 / 本地校验，
// 校验顺序与返回码天然跟随驱动；实测表见 SA-0062.md §四/§五）
// ════════════════════════════════════════════════════════════════════════════

// ── cudaGraphEventRecordNodeSetEvent ────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10561）：改 event record 节点要记录的事件。
// ⚠ 实测（SA-0062.md §四.1）：实例化**后**调用也返回 0（官方不拒绝）；
// 但 exec 是否跟着变是另一回事（单测 host-callback 场景实测：图级 Set 不影响
// 已实例化的 exec —— exec 持有快照）。
extern "C" cudaError_t cudaGraphEventRecordNodeSetEvent(cudaGraphNode_t node, cudaEvent_t event) {
  OPENCUDA_RECORD_LOCAL(cudaGraphEventRecordNodeSetEvent);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(
      api.event_record_node_set_event(reinterpret_cast<CUgraphNode>(node),
                                      reinterpret_cast<CUevent>(event)));
}

// ── cudaGraphEventWaitNodeGetEvent ──────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10635）：读 event wait 节点等待的事件。
// 出参**原样透传**（§9.2.1 第 5 条：驱动不写时保持调用方原值）。
extern "C" cudaError_t cudaGraphEventWaitNodeGetEvent(cudaGraphNode_t node, cudaEvent_t *event_out) {
  OPENCUDA_RECORD_LOCAL(cudaGraphEventWaitNodeGetEvent);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.event_wait_node_get_event(reinterpret_cast<CUgraphNode>(node),
                                                   reinterpret_cast<CUevent*>(event_out)));
}

// ── cudaGraphEventWaitNodeSetEvent ──────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10663）：改 event wait 节点等待的事件。
extern "C" cudaError_t cudaGraphEventWaitNodeSetEvent(cudaGraphNode_t node, cudaEvent_t event) {
  OPENCUDA_RECORD_LOCAL(cudaGraphEventWaitNodeSetEvent);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.event_wait_node_set_event(reinterpret_cast<CUgraphNode>(node),
                                                   reinterpret_cast<CUevent>(event)));
}

// ── cudaGraphExecEventRecordNodeSetEvent ────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12295）：改**已实例化**图里 record 节点的事件。
// ⚠ 实测（SA-0062.md §四.1）：launch **后**调用也返回 0（官方不拒绝），且对
// 后续 launch 生效（与 ExecHostNodeSetParams / ExecMemsetNodeSetParams 一致）。
extern "C" cudaError_t cudaGraphExecEventRecordNodeSetEvent(cudaGraphExec_t hGraphExec, cudaGraphNode_t hNode, cudaEvent_t event) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExecEventRecordNodeSetEvent);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.exec_event_record_node_set_event(reinterpret_cast<CUgraphExec>(hGraphExec),
                                                          reinterpret_cast<CUgraphNode>(hNode),
                                                          reinterpret_cast<CUevent>(event)));
}

// ── cudaGraphExecEventWaitNodeSetEvent ──────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12340）：改**已实例化**图里 wait 节点的事件。
extern "C" cudaError_t cudaGraphExecEventWaitNodeSetEvent(cudaGraphExec_t hGraphExec, cudaGraphNode_t hNode, cudaEvent_t event) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExecEventWaitNodeSetEvent);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.exec_event_wait_node_set_event(reinterpret_cast<CUgraphExec>(hGraphExec),
                                                        reinterpret_cast<CUgraphNode>(hNode),
                                                        reinterpret_cast<CUevent>(event)));
}

// ── cudaGraphAddHostNode ────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10308）：往图里加一个 host（回调）节点。
// nodeParams 指针**原样直传**（布局已钉死；fn/userData 直通不转换 —— 回调在
// launch 时才被调用）。驱动的 cuGraphAddHostNode **没有** ctx 尾参（与 memset
// 不同，cuda.h:19025）→ 参数逐位对齐。
extern "C" cudaError_t cudaGraphAddHostNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, const struct cudaHostNodeParams *pNodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphAddHostNode);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_add_host_node(reinterpret_cast<CUgraphNode*>(pGraphNode),
                                             reinterpret_cast<CUgraph>(graph),
                                             reinterpret_cast<const CUgraphNode*>(pDependencies),
                                             numDependencies,
                                             reinterpret_cast<const CUDA_HOST_NODE_PARAMS*>(
                                                 pNodeParams)));
}

// ── cudaGraphHostNodeGetParams ──────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10331）：读 host 节点的 fn/userData。
// 出参**原样透传**（§9.2.1 第 5 条）。
extern "C" cudaError_t cudaGraphHostNodeGetParams(cudaGraphNode_t node, struct cudaHostNodeParams *pNodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphHostNodeGetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_host_node_get_params(reinterpret_cast<CUgraphNode>(node),
                                                    reinterpret_cast<CUDA_HOST_NODE_PARAMS*>(
                                                        pNodeParams)));
}

// ── cudaGraphHostNodeSetParams ──────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10355）：改 host 节点的 fn/userData。
// ⚠ 实测（SA-0062.md §四.2）：实例化**后**调用返回 0（官方不拒绝），但**不影响**
// 已实例化的 exec（exec 持快照；host-callback 场景实测第三次 launch 仍调旧 fn）。
extern "C" cudaError_t cudaGraphHostNodeSetParams(cudaGraphNode_t node, const struct cudaHostNodeParams *pNodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphHostNodeSetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_host_node_set_params(
      reinterpret_cast<CUgraphNode>(node),
      reinterpret_cast<const CUDA_HOST_NODE_PARAMS*>(pNodeParams)));
}

// ── cudaGraphExecHostNodeSetParams ──────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12203）：改**已实例化**图里 host 节点的参数。
// ⚠ 实测（SA-0062.md §四.2）：launch **前**改 → 新 fn 在 launch 时生效；
// launch **后**改也返回 0 且对后续 launch 生效（官方不拒绝）。
extern "C" cudaError_t cudaGraphExecHostNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t node, const struct cudaHostNodeParams *pNodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExecHostNodeSetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_exec_host_node_set_params(
      reinterpret_cast<CUgraphExec>(hGraphExec), reinterpret_cast<CUgraphNode>(node),
      reinterpret_cast<const CUDA_HOST_NODE_PARAMS*>(pNodeParams)));
}

// ── cudaGraphAddMemsetNode ──────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10219）：往图里加一个 memset 节点。
// memsetParams 指针**原样直传**（v1 六字段，40 字节，布局已钉死）。
// ⚠ 驱动的 cuGraphAddMemsetNode 多一个 `CUcontext ctx` 尾参（cuda.h:18936）→
// 传 NULL（= current context；runtime 入参里没有 ctx 字段，官方只能按当前上下文
// 解释 —— 论证与行为证据见文件头 §三 与 SA-0062.md §五.2）。
// ⚠ 实测（SA-0062.md §四.3）：Add 时**不校验** pitch 与 width*elementSize 的
// 关系（pitch=4 < width*es=16 也返回 0）→ 我们不本地补校验（补了反而与官方
// 不同码），校验顺序天然跟随驱动。
extern "C" cudaError_t cudaGraphAddMemsetNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, const struct cudaMemsetParams *pMemsetParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphAddMemsetNode);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_add_memset_node(
      reinterpret_cast<CUgraphNode*>(pGraphNode), reinterpret_cast<CUgraph>(graph),
      reinterpret_cast<const CUgraphNode*>(pDependencies), numDependencies,
      reinterpret_cast<const CUDA_MEMSET_NODE_PARAMS*>(pMemsetParams),
      /*ctx=*/nullptr));
}

// ── cudaGraphMemsetNodeGetParams ────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10242）：读 memset 节点的六字段参数。
// 出参**原样透传**（§9.2.1 第 5 条）。
extern "C" cudaError_t cudaGraphMemsetNodeGetParams(cudaGraphNode_t node, struct cudaMemsetParams *pNodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphMemsetNodeGetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_memset_node_get_params(reinterpret_cast<CUgraphNode>(node),
                                                      reinterpret_cast<CUDA_MEMSET_NODE_PARAMS*>(
                                                          pNodeParams)));
}

// ── cudaGraphMemsetNodeSetParams ────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10266）：改 memset 节点的参数。
// ⚠ 实测（SA-0062.md §四.3）：实例化**后**调用返回 0（官方不拒绝），且与
// host 节点一样**不影响**已实例化的 exec（exec 持快照）。
extern "C" cudaError_t cudaGraphMemsetNodeSetParams(cudaGraphNode_t node, const struct cudaMemsetParams *pNodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphMemsetNodeSetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_memset_node_set_params(
      reinterpret_cast<CUgraphNode>(node),
      reinterpret_cast<const CUDA_MEMSET_NODE_PARAMS*>(pNodeParams)));
}

// ── cudaGraphExecMemsetNodeSetParams ────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12163）：改**已实例化**图里 memset 节点的参数。
// ⚠ 驱动同样多 ctx 尾参（cuda.h:20695）→ 传 NULL（同 AddMemsetNode 的论证）。
// ⚠ 实测（SA-0062.md §四.3）：launch **前**改 → 新值在 launch 时生效；
// launch **后**改也返回 0 且对后续 launch 生效（官方不拒绝）。
extern "C" cudaError_t cudaGraphExecMemsetNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t node, const struct cudaMemsetParams *pNodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExecMemsetNodeSetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2bApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_exec_memset_node_set_params(
      reinterpret_cast<CUgraphExec>(hGraphExec), reinterpret_cast<CUgraphNode>(node),
      reinterpret_cast<const CUDA_MEMSET_NODE_PARAMS*>(pNodeParams), /*ctx=*/nullptr));
}

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是本地路径」而不是「转发给官方」。
// 这个名字不以 `cuda` / `__cuda` 开头 → gen_forwarders.py 不会把它当成
// 「已实现的 CUDA 符号」（与 graph_lifecycle.cc 的钩子同一做法）。
extern "C" unsigned long long opencuda_cudart_graph_a2b_local_count(void) {
  return static_cast<unsigned long long>(::opencuda::cudart::GraphA2bLocalCallCount());
}
