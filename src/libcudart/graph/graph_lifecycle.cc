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
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h` / `driver_types.h`（只抄声明，
// 不抄实现）。19 个基名的原型**不在本文件复写**（头文件已随 toolkit 提供，
// 且避免 tools/forward/gen_forwarders.py 的行扫描误判 —— 见 graph_capture_chain.h）。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、路由表：25 个符号各走哪条路（依据 = cuda.h:140-240 的重命名表 +
//     libcuda.so.1 实测导出表 + SA-0033 调研报告 §3.1，三方核对）
// ════════════════════════════════════════════════════════════════════════════
//
// A · 19 个基名 → **驱动直通**（本文件的 DriverGraphLifecycleApi）：
//   cudaGraphCreate                 → cuGraphCreate
//   cudaGraphInstantiate            → cuGraphInstantiateWithFlags
//                                     （cuda.h:156 把 cuGraphInstantiate 重命名到它）
//   cudaGraphInstantiateWithParams  → cuGraphInstantiateWithParams
//   cudaGraphUpload                 → cuGraphUpload
//   cudaGraphExecDestroy            → cuGraphExecDestroy
//   cudaGraphClone                  → cuGraphClone
//   cudaStreamBeginCaptureToGraph   → cuStreamBeginCaptureToGraph（无 _v2，基名即当前形态）
//   cudaStreamUpdateCaptureDependencies → cuStreamUpdateCaptureDependencies_v2
//                                     （⚠ 基名是旧 4 参形态！cuda.h:181 重命名到 _v2）
//   cudaGraphAddEmptyNode           → cuGraphAddEmptyNode
//   cudaGraphAddNode                → cuGraphAddNode_v2（⚠ 基名是旧 5 参形态）
//   cudaGraphDestroyNode            → cuGraphDestroyNode
//   cudaGraphNodeGetType            → cuGraphNodeGetType
//   cudaGraphNodeGetDependencies    → cuGraphNodeGetDependencies_v2（⚠ 基名旧 3 参）
//   cudaGraphNodeGetDependentNodes  → cuGraphNodeGetDependentNodes_v2（⚠ 基名旧 3 参）
//   cudaGraphAddDependencies        → cuGraphAddDependencies_v2（⚠ 基名旧 4 参）
//   cudaGraphRemoveDependencies     → cuGraphRemoveDependencies_v2（⚠ 基名旧 4 参）
//   cudaGraphGetEdges               → cuGraphGetEdges_v2（⚠ 基名旧 4 参）
//   cudaGraphGetRootNodes           → cuGraphGetRootNodes（无 _v2）
//   cudaGraphNodeFindInClone        → cuGraphNodeFindInClone
//
// B · 3 个 `_ptsz` → **翻译默认流 → 调本文件内的基名**（SA-0034 的范式）：
//   cudaGraphUpload_ptsz               → cudaGraphUpload
//   cudaStreamBeginCaptureToGraph_ptsz → cudaStreamBeginCaptureToGraph
//   cudaStreamUpdateCaptureDependencies_ptsz → cudaStreamUpdateCaptureDependencies
//   规则（SA-0034 实测）：stream == cudaStreamDefault(0) → cudaStreamPerThread(0x2)，
//   其余（尤其 cudaStreamLegacy(0x1)）原样透传。
//   ⚠ 计数口径：这 3 个走「变体 +1、基名 +1」→ 一次调用 GraphLifecycle 计数 +2。
//
// C · 2 个 `_ptsz` → **翻译默认流 → 调其它文件的基名**（基名已是 T）：
//   cudaGraphLaunch_ptsz          → cudaGraphLaunch（SA-0035，graph_capture_chain.cc）
//   cudaEventRecordWithFlags_ptsz → cudaEventRecordWithFlags（SA-0036）
//   基名经 -Bsymbolic 绑定到**产物内的强定义**（SA-0034/0043 已验证的手法）。
//
// D · 1 个 `_ptsz` → **驱动直通 + params 结构体内流翻译**：
//   cudaGraphInstantiateWithParams_ptsz → cuGraphInstantiateWithParams
//   与基名的唯一差别：params.uploadStream == 0 时按 per-thread 解释
//   （复制 params 改副本，出参从副本拷回 —— 不改调用方的结构体）。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、结构体与枚举的 ABI 钉死（本批新增的两对结构体）
// ════════════════════════════════════════════════════════════════════════════
//
// 1. cudaGraphInstantiateParams（driver_types.h:3588）↔ CUDA_GRAPH_INSTANTIATE_PARAMS
//    （cuda.h:2011）：四个字段逐一同偏移同尺寸（flags / uploadStream /
//    errNode_out / result_out），result 枚举 0..5 逐个同值
//    → 指针可 reinterpret_cast 直传（基名路径零拷贝）。
// 2. cudaGraphNodeParams（driver_types.h:3470）↔ CUgraphNodeParams（cuda.h:4770）：
//    type + reserved0[3] + 匿名联合体（reserved1[29] 打底 232 B）+ reserved2
//    → sizeof 与三个具名段偏移逐个钉死；type 枚举抽查同值（Memcpy=1 / Empty=5 /
//    Conditional=0x0d —— 注意 runtime 侧**没有** BatchMemOp=0x0c，跳到 0x0d）。
//    → cudaGraphAddNode 的 nodeParams 指针直传。
//
// ⚠ cudaGraphEdgeData ↔ CUgraphEdgeData 的钉死与 SA-0035 相同（本文件独立
//   再钉一遍 —— 两个 TU 的 static_assert 互不可见）。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、驱动 API 全部 dlsym（硬约束，与 graph_capture_chain.cc 相同）
// ════════════════════════════════════════════════════════════════════════════
//
// 构建期**绝不**引用 cuGraph* / cuStream* —— 那会给产物新增
// `NEEDED libcuda.so.1` → 违反 ADR-002。运行时 dlopen("libcuda.so.1") +
// dlsym，进程内只解析一次。**每个驱动入口单独判空**（猜名字会静默拿到
// nullptr —— stage2-batches.md §3 第 23 条坑）。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、官方行为实测（2026-12-05 · CUDA 13.0 · RTX 4070 Laptop sm_89）
// ════════════════════════════════════════════════════════════════════════════
//
// 完整实测表（含全部错误路径与校验顺序）见 docs/reports/surface/SA-0056.md。
// 本文件是**纯直通**：除「驱动未初始化 → 3」与「_ptsz 的流翻译」外不做任何
// 入参改写 → 返回码与校验顺序天然跟随驱动；驱动与官方不一致的地方（若有）
// 在实测表里逐个记录并在此处注明（当前：无 —— 见 SA-0056.md 的结论行）。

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
#include "libcudart/graph/graph_lifecycle.h"
#include "libcudart/runtime/runtime_default_stream_variants.h"
#include "opencuda/opencuda_forward_template.h"

// 默认流的翻译规则在 SA-0034 里（实测结论）；这里直接复用，不复制实现。
using opencuda::cudart::TranslateDefaultStream;

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠ cuda.h 里 cuGraph* / cuStream* 一批入口会被 __CUDA_API_PTSZ / 版本重命名
//    宏改写（cuda.h:140-240）。我们**自己写类型 + 用字符串 dlsym**，
//    就完全不受那些宏影响。
using DriverGraphCreateFn = CUresult (*)(CUgraph*, unsigned int);
using DriverGraphInstantiateWithFlagsFn = CUresult (*)(CUgraphExec*, CUgraph, unsigned long long);
using DriverGraphInstantiateWithParamsFn =
    CUresult (*)(CUgraphExec*, CUgraph, CUDA_GRAPH_INSTANTIATE_PARAMS*);
using DriverGraphUploadFn = CUresult (*)(CUgraphExec, CUstream);
using DriverGraphExecDestroyFn = CUresult (*)(CUgraphExec);
using DriverGraphCloneFn = CUresult (*)(CUgraph*, CUgraph);
using DriverStreamBeginCaptureToGraphFn = CUresult (*)(CUstream, CUgraph, const CUgraphNode*,
                                                       const CUgraphEdgeData*, size_t,
                                                       CUstreamCaptureMode);
using DriverStreamUpdateCaptureDependenciesV2Fn =
    CUresult (*)(CUstream, CUgraphNode*, const CUgraphEdgeData*, size_t, unsigned int);
using DriverGraphAddEmptyNodeFn = CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t);
using DriverGraphAddNodeV2Fn = CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*,
                                            const CUgraphEdgeData*, size_t, CUgraphNodeParams*);
using DriverGraphDestroyNodeFn = CUresult (*)(CUgraphNode);
using DriverGraphNodeGetTypeFn = CUresult (*)(CUgraphNode, CUgraphNodeType*);
using DriverGraphNodeGetDependenciesV2Fn =
    CUresult (*)(CUgraphNode, CUgraphNode*, CUgraphEdgeData*, size_t*);
using DriverGraphNodeGetDependentNodesV2Fn =
    CUresult (*)(CUgraphNode, CUgraphNode*, CUgraphEdgeData*, size_t*);
using DriverGraphAddDependenciesV2Fn =
    CUresult (*)(CUgraph, const CUgraphNode*, const CUgraphNode*, const CUgraphEdgeData*, size_t);
using DriverGraphRemoveDependenciesV2Fn =
    CUresult (*)(CUgraph, const CUgraphNode*, const CUgraphNode*, const CUgraphEdgeData*, size_t);
using DriverGraphGetEdgesV2Fn =
    CUresult (*)(CUgraph, CUgraphNode*, CUgraphNode*, CUgraphEdgeData*, size_t*);
using DriverGraphGetRootNodesFn = CUresult (*)(CUgraph, CUgraphNode*, size_t*);
using DriverGraphNodeFindInCloneFn = CUresult (*)(CUgraphNode*, CUgraphNode, CUgraph);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverGraphLifecycleApi {
  DriverGraphCreateFn graph_create = nullptr;
  DriverGraphInstantiateWithFlagsFn graph_instantiate_with_flags = nullptr;
  DriverGraphInstantiateWithParamsFn graph_instantiate_with_params = nullptr;
  DriverGraphUploadFn graph_upload = nullptr;
  DriverGraphExecDestroyFn graph_exec_destroy = nullptr;
  DriverGraphCloneFn graph_clone = nullptr;
  DriverStreamBeginCaptureToGraphFn stream_begin_capture_to_graph = nullptr;
  DriverStreamUpdateCaptureDependenciesV2Fn stream_update_capture_dependencies = nullptr;
  DriverGraphAddEmptyNodeFn graph_add_empty_node = nullptr;
  DriverGraphAddNodeV2Fn graph_add_node = nullptr;
  DriverGraphDestroyNodeFn graph_destroy_node = nullptr;
  DriverGraphNodeGetTypeFn graph_node_get_type = nullptr;
  DriverGraphNodeGetDependenciesV2Fn graph_node_get_dependencies = nullptr;
  DriverGraphNodeGetDependentNodesV2Fn graph_node_get_dependent_nodes = nullptr;
  DriverGraphAddDependenciesV2Fn graph_add_dependencies = nullptr;
  DriverGraphRemoveDependenciesV2Fn graph_remove_dependencies = nullptr;
  DriverGraphGetEdgesV2Fn graph_get_edges = nullptr;
  DriverGraphGetRootNodesFn graph_get_root_nodes = nullptr;
  DriverGraphNodeFindInCloneFn graph_node_find_in_clone = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。库名不是绝对路径（AGENTS.md §8.2；
// 与 graph_capture_chain.cc 的 DriverHandle 同一做法与理由）。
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
//
// ⚠ **版本后缀必须取对**（cuda.h:140-240 重命名表 + libcuda.so.1 导出表双重
//   核对；stage2-batches.md §3 第 1 条坑）：基名可能是参数更少的旧形态，
//   取错 = 静默的 ABI 错配。
const DriverGraphLifecycleApi& GetDriverApi() {
  static DriverGraphLifecycleApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.graph_create =
        reinterpret_cast<DriverGraphCreateFn>(dlsym(handle, "cuGraphCreate"));
    api.graph_instantiate_with_flags = reinterpret_cast<DriverGraphInstantiateWithFlagsFn>(
        dlsym(handle, "cuGraphInstantiateWithFlags"));
    api.graph_instantiate_with_params = reinterpret_cast<DriverGraphInstantiateWithParamsFn>(
        dlsym(handle, "cuGraphInstantiateWithParams"));
    api.graph_upload =
        reinterpret_cast<DriverGraphUploadFn>(dlsym(handle, "cuGraphUpload"));
    api.graph_exec_destroy = reinterpret_cast<DriverGraphExecDestroyFn>(
        dlsym(handle, "cuGraphExecDestroy"));
    api.graph_clone = reinterpret_cast<DriverGraphCloneFn>(dlsym(handle, "cuGraphClone"));
    api.stream_begin_capture_to_graph =
        reinterpret_cast<DriverStreamBeginCaptureToGraphFn>(
            dlsym(handle, "cuStreamBeginCaptureToGraph"));
    api.stream_update_capture_dependencies =
        reinterpret_cast<DriverStreamUpdateCaptureDependenciesV2Fn>(
            dlsym(handle, "cuStreamUpdateCaptureDependencies_v2"));
    api.graph_add_empty_node = reinterpret_cast<DriverGraphAddEmptyNodeFn>(
        dlsym(handle, "cuGraphAddEmptyNode"));
    api.graph_add_node =
        reinterpret_cast<DriverGraphAddNodeV2Fn>(dlsym(handle, "cuGraphAddNode_v2"));
    api.graph_destroy_node = reinterpret_cast<DriverGraphDestroyNodeFn>(
        dlsym(handle, "cuGraphDestroyNode"));
    api.graph_node_get_type =
        reinterpret_cast<DriverGraphNodeGetTypeFn>(dlsym(handle, "cuGraphNodeGetType"));
    api.graph_node_get_dependencies =
        reinterpret_cast<DriverGraphNodeGetDependenciesV2Fn>(
            dlsym(handle, "cuGraphNodeGetDependencies_v2"));
    api.graph_node_get_dependent_nodes =
        reinterpret_cast<DriverGraphNodeGetDependentNodesV2Fn>(
            dlsym(handle, "cuGraphNodeGetDependentNodes_v2"));
    api.graph_add_dependencies = reinterpret_cast<DriverGraphAddDependenciesV2Fn>(
        dlsym(handle, "cuGraphAddDependencies_v2"));
    api.graph_remove_dependencies = reinterpret_cast<DriverGraphRemoveDependenciesV2Fn>(
        dlsym(handle, "cuGraphRemoveDependencies_v2"));
    api.graph_get_edges =
        reinterpret_cast<DriverGraphGetEdgesV2Fn>(dlsym(handle, "cuGraphGetEdges_v2"));
    api.graph_get_root_nodes = reinterpret_cast<DriverGraphGetRootNodesFn>(
        dlsym(handle, "cuGraphGetRootNodes"));
    api.graph_node_find_in_clone = reinterpret_cast<DriverGraphNodeFindInCloneFn>(
        dlsym(handle, "cuGraphNodeFindInClone"));
    api.ok = api.graph_create != nullptr && api.graph_instantiate_with_flags != nullptr &&
             api.graph_instantiate_with_params != nullptr && api.graph_upload != nullptr &&
             api.graph_exec_destroy != nullptr && api.graph_clone != nullptr &&
             api.stream_begin_capture_to_graph != nullptr &&
             api.stream_update_capture_dependencies != nullptr &&
             api.graph_add_empty_node != nullptr && api.graph_add_node != nullptr &&
             api.graph_destroy_node != nullptr && api.graph_node_get_type != nullptr &&
             api.graph_node_get_dependencies != nullptr &&
             api.graph_node_get_dependent_nodes != nullptr &&
             api.graph_add_dependencies != nullptr && api.graph_remove_dependencies != nullptr &&
             api.graph_get_edges != nullptr && api.graph_get_root_nodes != nullptr &&
             api.graph_node_find_in_clone != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 与 graph_capture_chain.cc 的 ToCudaError 同一套（驱动的 CUresult 与 runtime
// 的 cudaError_t 数值上这一族可能返回的是逐个相同的；static_assert 把这件事
// 变成编译期事实）。last-error 写点：S2 一切同步失败都写 / S3 成功 no-op。
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) ==
                  static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_OUT_OF_MEMORY) ==
                  static_cast<int>(cudaErrorMemoryAllocation),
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
static_assert(static_cast<int>(CUDA_ERROR_ILLEGAL_STATE) == static_cast<int>(cudaErrorIllegalState),
              "CUDA_ERROR_ILLEGAL_STATE 必须与 cudaErrorIllegalState 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_SUPPORTED) == static_cast<int>(cudaErrorNotSupported),
              "CUDA_ERROR_NOT_SUPPORTED 必须与 cudaErrorNotSupported 同值");
static_assert(static_cast<int>(CUDA_ERROR_UNKNOWN) == static_cast<int>(cudaErrorUnknown),
              "CUDA_ERROR_UNKNOWN 必须与 cudaErrorUnknown 同值");
static_assert(static_cast<int>(CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED) ==
                  static_cast<int>(cudaErrorStreamCaptureUnsupported),
              "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED 必须与 cudaErrorStreamCaptureUnsupported 同值");
static_assert(static_cast<int>(CUDA_ERROR_STREAM_CAPTURE_INVALIDATED) ==
                  static_cast<int>(cudaErrorStreamCaptureInvalidated),
              "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED 必须与 cudaErrorStreamCaptureInvalidated 同值");
static_assert(static_cast<int>(CUDA_ERROR_STREAM_CAPTURE_MERGE) ==
                  static_cast<int>(cudaErrorStreamCaptureMerge),
              "CUDA_ERROR_STREAM_CAPTURE_MERGE 必须与 cudaErrorStreamCaptureMerge 同值");
static_assert(static_cast<int>(CUDA_ERROR_STREAM_CAPTURE_UNMATCHED) ==
                  static_cast<int>(cudaErrorStreamCaptureUnmatched),
              "CUDA_ERROR_STREAM_CAPTURE_UNMATCHED 必须与 cudaErrorStreamCaptureUnmatched 同值");
static_assert(static_cast<int>(CUDA_ERROR_STREAM_CAPTURE_UNJOINED) ==
                  static_cast<int>(cudaErrorStreamCaptureUnjoined),
              "CUDA_ERROR_STREAM_CAPTURE_UNJOINED 必须与 cudaErrorStreamCaptureUnjoined 同值");
static_assert(static_cast<int>(CUDA_ERROR_STREAM_CAPTURE_ISOLATION) ==
                  static_cast<int>(cudaErrorStreamCaptureIsolation),
              "CUDA_ERROR_STREAM_CAPTURE_ISOLATION 必须与 cudaErrorStreamCaptureIsolation 同值");
static_assert(static_cast<int>(CUDA_ERROR_STREAM_CAPTURE_IMPLICIT) ==
                  static_cast<int>(cudaErrorStreamCaptureImplicit),
              "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT 必须与 cudaErrorStreamCaptureImplicit 同值");
static_assert(static_cast<int>(CUDA_ERROR_CAPTURED_EVENT) ==
                  static_cast<int>(cudaErrorCapturedEvent),
              "CUDA_ERROR_CAPTURED_EVENT 必须与 cudaErrorCapturedEvent 同值");
static_assert(static_cast<int>(CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE) ==
                  static_cast<int>(cudaErrorGraphExecUpdateFailure),
              "CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE 必须与 cudaErrorGraphExecUpdateFailure 同值");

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
      case CUDA_ERROR_ILLEGAL_STATE:
        return cudaErrorIllegalState;
      case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
      case CUDA_ERROR_UNKNOWN:
        return cudaErrorUnknown;
      default:
        // 其余的码：驱动的 CUresult 与 runtime 的 cudaError_t 数值逐个相同
        // （两套枚举是刻意对齐的；实测 900/901/906 等捕获相关码也是同值）。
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
static_assert(std::is_same<cudaStream_t, CUstream>::value,
              "cudaStream_t 必须就是 CUstream（同一个不透明指针类型）");
static_assert(std::is_same<cudaEvent_t, CUevent>::value,
              "cudaEvent_t 必须就是 CUevent（同一个不透明指针类型）");

// 边数据：runtime 与 driver 是**两个不同的结构体标签** → 只能按指针强转，
// 所以必须逐字段钉死布局（与 graph_capture_chain.cc 同一套）。
static_assert(sizeof(cudaGraphEdgeData) == sizeof(CUgraphEdgeData),
              "cudaGraphEdgeData 与 CUgraphEdgeData 必须同尺寸");
static_assert(offsetof(cudaGraphEdgeData, from_port) == offsetof(CUgraphEdgeData, from_port),
              "from_port 偏移必须一致");
static_assert(offsetof(cudaGraphEdgeData, to_port) == offsetof(CUgraphEdgeData, to_port),
              "to_port 偏移必须一致");
static_assert(offsetof(cudaGraphEdgeData, type) == offsetof(CUgraphEdgeData, type),
              "type 偏移必须一致");
static_assert(offsetof(cudaGraphEdgeData, reserved) == offsetof(CUgraphEdgeData, reserved),
              "reserved 偏移必须一致");

// 实例化参数：四个字段逐一同偏移；整体同尺寸 → 指针可 reinterpret_cast 直传。
static_assert(sizeof(cudaGraphInstantiateParams) == sizeof(CUDA_GRAPH_INSTANTIATE_PARAMS),
              "cudaGraphInstantiateParams 与 CUDA_GRAPH_INSTANTIATE_PARAMS 必须同尺寸");
static_assert(offsetof(cudaGraphInstantiateParams, flags) ==
                  offsetof(CUDA_GRAPH_INSTANTIATE_PARAMS, flags),
              "flags 偏移必须一致");
static_assert(offsetof(cudaGraphInstantiateParams, uploadStream) ==
                  offsetof(CUDA_GRAPH_INSTANTIATE_PARAMS, hUploadStream),
              "uploadStream 偏移必须一致");
static_assert(offsetof(cudaGraphInstantiateParams, errNode_out) ==
                  offsetof(CUDA_GRAPH_INSTANTIATE_PARAMS, hErrNode_out),
              "errNode_out 偏移必须一致");
static_assert(offsetof(cudaGraphInstantiateParams, result_out) ==
                  offsetof(CUDA_GRAPH_INSTANTIATE_PARAMS, result_out),
              "result_out 偏移必须一致");

// 实例化结果枚举：0..5 逐个同值（runtime 与 driver 是两套标签）。
static_assert(static_cast<int>(cudaGraphInstantiateSuccess) ==
                  static_cast<int>(CUDA_GRAPH_INSTANTIATE_SUCCESS),
              "InstantiateSuccess 枚举值必须一致");
static_assert(static_cast<int>(cudaGraphInstantiateError) ==
                  static_cast<int>(CUDA_GRAPH_INSTANTIATE_ERROR),
              "InstantiateError 枚举值必须一致");
static_assert(static_cast<int>(cudaGraphInstantiateInvalidStructure) ==
                  static_cast<int>(CUDA_GRAPH_INSTANTIATE_INVALID_STRUCTURE),
              "InstantiateInvalidStructure 枚举值必须一致");
static_assert(static_cast<int>(cudaGraphInstantiateNodeOperationNotSupported) ==
                  static_cast<int>(CUDA_GRAPH_INSTANTIATE_NODE_OPERATION_NOT_SUPPORTED),
              "InstantiateNodeOperationNotSupported 枚举值必须一致");
static_assert(static_cast<int>(cudaGraphInstantiateMultipleDevicesNotSupported) ==
                  static_cast<int>(CUDA_GRAPH_INSTANTIATE_MULTIPLE_CTXS_NOT_SUPPORTED),
              "InstantiateMultipleDevicesNotSupported 枚举值必须一致");
static_assert(static_cast<int>(cudaGraphInstantiateConditionalHandleUnused) ==
                  static_cast<int>(CUDA_GRAPH_INSTANTIATE_CONDITIONAL_HANDLE_UNUSED),
              "InstantiateConditionalHandleUnused 枚举值必须一致");
static_assert(sizeof(cudaGraphInstantiateResult) == sizeof(CUgraphInstantiateResult),
              "cudaGraphInstantiateResult 与 CUgraphInstantiateResult 必须同尺寸");

// 节点参数（cudaGraphAddNode 的入参）：type + reserved0 + 匿名联合体 + reserved2。
static_assert(sizeof(cudaGraphNodeParams) == sizeof(CUgraphNodeParams),
              "cudaGraphNodeParams 与 CUgraphNodeParams 必须同尺寸");
static_assert(offsetof(cudaGraphNodeParams, type) == offsetof(CUgraphNodeParams, type),
              "type 偏移必须一致");
static_assert(offsetof(cudaGraphNodeParams, reserved0) == offsetof(CUgraphNodeParams, reserved0),
              "reserved0 偏移必须一致");
static_assert(offsetof(cudaGraphNodeParams, reserved2) == offsetof(CUgraphNodeParams, reserved2),
              "reserved2 偏移必须一致");
static_assert(sizeof(cudaGraphNodeParams::reserved1) == sizeof(CUgraphNodeParams::reserved1),
              "联合体打底数组必须同尺寸");

// 节点类型枚举：runtime 侧**没有** BatchMemOp(0x0c)，从 MemFree(0x0b) 直接跳到
// Conditional(0x0d) → 抽查三个跨跳跃点的值（Memcpy / Empty / Conditional）。
static_assert(static_cast<int>(cudaGraphNodeTypeMemcpy) ==
                  static_cast<int>(CU_GRAPH_NODE_TYPE_MEMCPY),
              "节点类型 Memcpy 枚举值必须一致");
static_assert(static_cast<int>(cudaGraphNodeTypeEmpty) ==
                  static_cast<int>(CU_GRAPH_NODE_TYPE_EMPTY),
              "节点类型 Empty 枚举值必须一致");
static_assert(static_cast<int>(cudaGraphNodeTypeConditional) ==
                  static_cast<int>(CU_GRAPH_NODE_TYPE_CONDITIONAL),
              "节点类型 Conditional 枚举值必须一致");
static_assert(sizeof(cudaGraphNodeType) == sizeof(CUgraphNodeType),
              "cudaGraphNodeType 与 CUgraphNodeType 必须同尺寸（出参指针可直传）");
static_assert(alignof(cudaGraphNodeType) == alignof(CUgraphNodeType),
              "cudaGraphNodeType 与 CUgraphNodeType 必须同对齐（出参指针可直传）");

// 捕获模式枚举（BeginCaptureToGraph 的 mode 入参）：0/1/2 逐个同值。
static_assert(static_cast<int>(cudaStreamCaptureModeGlobal) ==
                  static_cast<int>(CU_STREAM_CAPTURE_MODE_GLOBAL),
              "捕获模式 Global 的枚举值必须一致");
static_assert(static_cast<int>(cudaStreamCaptureModeThreadLocal) ==
                  static_cast<int>(CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
              "捕获模式 ThreadLocal 的枚举值必须一致");
static_assert(static_cast<int>(cudaStreamCaptureModeRelaxed) ==
                  static_cast<int>(CU_STREAM_CAPTURE_MODE_RELAXED),
              "捕获模式 Relaxed 的枚举值必须一致");

// ── ABI 守卫：19 个基名入口的**参数类型**必须与官方声明逐字一致 ────────────
//
// 抄错字段就是**编译错误**，不会变成静默的 ABI 漂移（任务书 §七.4）。
static_assert(std::is_same<decltype(&::cudaGraphCreate),
                           cudaError_t (*)(cudaGraph_t*, unsigned int)>::value,
              "cudaGraphCreate 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphInstantiate),
                           cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long)>::value,
              "cudaGraphInstantiate 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphInstantiateWithParams),
                           cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t,
                                           cudaGraphInstantiateParams*)>::value,
              "cudaGraphInstantiateWithParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphUpload),
                           cudaError_t (*)(cudaGraphExec_t, cudaStream_t)>::value,
              "cudaGraphUpload 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExecDestroy),
                           cudaError_t (*)(cudaGraphExec_t)>::value,
              "cudaGraphExecDestroy 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphClone),
                           cudaError_t (*)(cudaGraph_t*, cudaGraph_t)>::value,
              "cudaGraphClone 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaStreamBeginCaptureToGraph),
                           cudaError_t (*)(cudaStream_t, cudaGraph_t, const cudaGraphNode_t*,
                                           const cudaGraphEdgeData*, size_t,
                                           enum cudaStreamCaptureMode)>::value,
              "cudaStreamBeginCaptureToGraph 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaStreamUpdateCaptureDependencies),
                           cudaError_t (*)(cudaStream_t, cudaGraphNode_t*,
                                           const cudaGraphEdgeData*, size_t,
                                           unsigned int)>::value,
              "cudaStreamUpdateCaptureDependencies 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphAddEmptyNode),
                           cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*,
                                           size_t)>::value,
              "cudaGraphAddEmptyNode 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphAddNode),
                           cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*,
                                           const cudaGraphEdgeData*, size_t,
                                           struct cudaGraphNodeParams*)>::value,
              "cudaGraphAddNode 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphDestroyNode),
                           cudaError_t (*)(cudaGraphNode_t)>::value,
              "cudaGraphDestroyNode 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphNodeGetType),
                           cudaError_t (*)(cudaGraphNode_t, enum cudaGraphNodeType*)>::value,
              "cudaGraphNodeGetType 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphNodeGetDependencies),
                           cudaError_t (*)(cudaGraphNode_t, cudaGraphNode_t*, cudaGraphEdgeData*,
                                           size_t*)>::value,
              "cudaGraphNodeGetDependencies 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphNodeGetDependentNodes),
                           cudaError_t (*)(cudaGraphNode_t, cudaGraphNode_t*, cudaGraphEdgeData*,
                                           size_t*)>::value,
              "cudaGraphNodeGetDependentNodes 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphAddDependencies),
                           cudaError_t (*)(cudaGraph_t, const cudaGraphNode_t*,
                                           const cudaGraphNode_t*, const cudaGraphEdgeData*,
                                           size_t)>::value,
              "cudaGraphAddDependencies 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphRemoveDependencies),
                           cudaError_t (*)(cudaGraph_t, const cudaGraphNode_t*,
                                           const cudaGraphNode_t*, const cudaGraphEdgeData*,
                                           size_t)>::value,
              "cudaGraphRemoveDependencies 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphGetEdges),
                           cudaError_t (*)(cudaGraph_t, cudaGraphNode_t*, cudaGraphNode_t*,
                                           cudaGraphEdgeData*, size_t*)>::value,
              "cudaGraphGetEdges 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphGetRootNodes),
                           cudaError_t (*)(cudaGraph_t, cudaGraphNode_t*, size_t*)>::value,
              "cudaGraphGetRootNodes 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphNodeFindInClone),
                           cudaError_t (*)(cudaGraphNode_t*, cudaGraphNode_t,
                                           cudaGraph_t)>::value,
              "cudaGraphNodeFindInClone 的参数类型必须与官方声明逐字一致");

// ── ABI 守卫：6 个 `_ptsz` 变体的类型必须与对应**官方基名**完全一致 ────────
//
// 官方只是改了名字（#define api api##_ptsz），参数列表逐字相同；
// 我们的声明抄错一个字段 → 这里编译失败。
static_assert(std::is_same<decltype(&cudaGraphInstantiateWithParams_ptsz),
                           decltype(&::cudaGraphInstantiateWithParams)>::value,
              "cudaGraphInstantiateWithParams_ptsz ABI 必须与基名一致");
static_assert(std::is_same<decltype(&cudaGraphLaunch_ptsz), decltype(&::cudaGraphLaunch)>::value,
              "cudaGraphLaunch_ptsz ABI 必须与基名一致");
static_assert(std::is_same<decltype(&cudaGraphUpload_ptsz), decltype(&::cudaGraphUpload)>::value,
              "cudaGraphUpload_ptsz ABI 必须与基名一致");
static_assert(std::is_same<decltype(&cudaStreamBeginCaptureToGraph_ptsz),
                           decltype(&::cudaStreamBeginCaptureToGraph)>::value,
              "cudaStreamBeginCaptureToGraph_ptsz ABI 必须与基名一致");
static_assert(std::is_same<decltype(&cudaStreamUpdateCaptureDependencies_ptsz),
                           decltype(&::cudaStreamUpdateCaptureDependencies)>::value,
              "cudaStreamUpdateCaptureDependencies_ptsz ABI 必须与基名一致");
static_assert(std::is_same<decltype(&cudaEventRecordWithFlags_ptsz),
                           decltype(&::cudaEventRecordWithFlags)>::value,
              "cudaEventRecordWithFlags_ptsz ABI 必须与基名一致");

// ── 通用小工具 ──────────────────────────────────────────────────────────────

// runtime 的流句柄 → 驱动的流句柄（**基名**入口用；与 graph_capture_chain.cc
// 的 TranslateStream 同一规则与理由）：
//   runtime 的 stream == 0（cudaStreamDefault）在**非 _ptsz 入口**里指的是
//   **legacy 默认流** → 映射成 CU_STREAM_LEGACY(0x1)。
//   cudaStreamLegacy(0x1) → CU_STREAM_LEGACY(0x1)
//   cudaStreamPerThread(0x2) → CU_STREAM_PER_THREAD(0x2)
//   普通流句柄 → 原样。
CUstream TranslateStream(cudaStream_t stream) {
  if (stream == nullptr) {
    return CU_STREAM_LEGACY;
  }
  if (stream == reinterpret_cast<cudaStream_t>(CU_STREAM_LEGACY)) {
    return CU_STREAM_LEGACY;
  }
  if (stream == reinterpret_cast<cudaStream_t>(CU_STREAM_PER_THREAD)) {
    return CU_STREAM_PER_THREAD;
  }
  return reinterpret_cast<CUstream>(stream);
}

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t GraphLifecycleLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// A 组 · 19 个基名：驱动直通
// ════════════════════════════════════════════════════════════════════════════

// ── cudaGraphCreate ─────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:9508）：创建一张空图。
extern "C" cudaError_t cudaGraphCreate(cudaGraph_t *pGraph, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaGraphCreate);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_create(reinterpret_cast<CUgraph*>(pGraph), flags));
}

// ── cudaGraphInstantiate ────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11609）：把图实例化成可执行图（flags 形态）。
// ⚠ 驱动侧取 cuGraphInstantiateWithFlags（cuda.h:156 把 cuGraphInstantiate
//   重命名到它；SA-0035 已实测两者一致）。
extern "C" cudaError_t cudaGraphInstantiate(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, unsigned long long flags) {
  OPENCUDA_RECORD_LOCAL(cudaGraphInstantiate);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_instantiate_with_flags(reinterpret_cast<CUgraphExec*>(pGraphExec),
                                                      reinterpret_cast<CUgraph>(graph), flags));
}

// ── cudaGraphInstantiateWithParams ──────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11789）：带参数结构的实例化。
// params 指针**原样直传**驱动（布局已 static_assert 钉死；出参
// errNode_out / result_out 由驱动就地写入调用方的结构体 —— 「出参原样透传」，
// §9.2.1 第 5 条）。uploadStream 的默认流值原样透传：驱动把 NULL 按 legacy
// 解释（与官方基名语义一致，实测见 SA-0056.md 场景 P1/P2）。
extern "C" cudaError_t cudaGraphInstantiateWithParams(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, cudaGraphInstantiateParams *instantiateParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphInstantiateWithParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_instantiate_with_params(
      reinterpret_cast<CUgraphExec*>(pGraphExec), reinterpret_cast<CUgraph>(graph),
      reinterpret_cast<CUDA_GRAPH_INSTANTIATE_PARAMS*>(instantiateParams)));
}

// ── cudaGraphUpload ─────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12629）：把已实例化的图预上传到设备。
extern "C" cudaError_t cudaGraphUpload(cudaGraphExec_t graphExec, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaGraphUpload);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_upload(reinterpret_cast<CUgraphExec>(graphExec),
                                      TranslateStream(stream)));
}

// ── cudaGraphExecDestroy ────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12683）：销毁可执行图。
extern "C" cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExecDestroy);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_exec_destroy(reinterpret_cast<CUgraphExec>(graphExec)));
}

// ── cudaGraphClone ──────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11205）：克隆一张图（节点句柄全部换新，
// 用 cudaGraphNodeFindInClone 在原图节点与克隆图节点之间映射）。
extern "C" cudaError_t cudaGraphClone(cudaGraph_t *pGraphClone, cudaGraph_t originalGraph) {
  OPENCUDA_RECORD_LOCAL(cudaGraphClone);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_clone(reinterpret_cast<CUgraph*>(pGraphClone),
                                     reinterpret_cast<CUgraph>(originalGraph)));
}

// ── cudaStreamBeginCaptureToGraph ───────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:2509）：让 stream 进入捕获模式，捕获到的节点
// 挂到既有图 graph 上（dependencies 指定入口节点）。
// ⚠ 驱动侧 cuStreamBeginCaptureToGraph **没有** _v2（基名即当前 6 参形态，
//   cuda.h:15427 + 导出表双重核对）。
extern "C" cudaError_t cudaStreamBeginCaptureToGraph(cudaStream_t stream, cudaGraph_t graph, const cudaGraphNode_t *dependencies, const cudaGraphEdgeData *dependencyData, size_t numDependencies, enum cudaStreamCaptureMode mode) {
  OPENCUDA_RECORD_LOCAL(cudaStreamBeginCaptureToGraph);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // mode **原样直传**（0/1/2 逐值相同；越界值由驱动自己校验）。
  return ToCudaError(api.stream_begin_capture_to_graph(
      TranslateStream(stream), reinterpret_cast<CUgraph>(graph),
      reinterpret_cast<const CUgraphNode*>(dependencies),
      reinterpret_cast<const CUgraphEdgeData*>(dependencyData), numDependencies,
      static_cast<CUstreamCaptureMode>(mode)));
}

// ── cudaStreamUpdateCaptureDependencies ─────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:2724）：捕获进行中时更新捕获的依赖关系。
// ⚠ 驱动侧取 cuStreamUpdateCaptureDependencies_v2（**基名是旧 4 参形态**，
//   cuda.h:181 重命名到 _v2；5 参形态带 dependencyData）。
extern "C" cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t stream, cudaGraphNode_t *dependencies, const cudaGraphEdgeData *dependencyData, size_t numDependencies, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaStreamUpdateCaptureDependencies);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.stream_update_capture_dependencies(
      TranslateStream(stream), reinterpret_cast<CUgraphNode*>(dependencies),
      reinterpret_cast<const CUgraphEdgeData*>(dependencyData), numDependencies, flags));
}

// ── cudaGraphAddEmptyNode ───────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10462）：往图里加一个空节点（no-op）。
extern "C" cudaError_t cudaGraphAddEmptyNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies) {
  OPENCUDA_RECORD_LOCAL(cudaGraphAddEmptyNode);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_add_empty_node(reinterpret_cast<CUgraphNode*>(pGraphNode),
                                              reinterpret_cast<CUgraph>(graph),
                                              reinterpret_cast<const CUgraphNode*>(pDependencies),
                                              numDependencies));
}

// ── cudaGraphAddNode ────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12908）：按参数结构体往图里加任意类型节点。
// ⚠ 驱动侧取 cuGraphAddNode_v2（**基名是旧 5 参形态**，cuda.h:170 重命名到
//   _v2；6 参形态带 dependencyData）。nodeParams 指针**原样直传**
//   （布局已 static_assert 钉死）。
extern "C" cudaError_t cudaGraphAddNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, const cudaGraphEdgeData *dependencyData, size_t numDependencies, struct cudaGraphNodeParams *nodeParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphAddNode);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_add_node(reinterpret_cast<CUgraphNode*>(pGraphNode),
                                        reinterpret_cast<CUgraph>(graph),
                                        reinterpret_cast<const CUgraphNode*>(pDependencies),
                                        reinterpret_cast<const CUgraphEdgeData*>(dependencyData),
                                        numDependencies,
                                        reinterpret_cast<CUgraphNodeParams*>(nodeParams)));
}

// ── cudaGraphDestroyNode ────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11538）：从图里删掉一个节点（连同其边）。
extern "C" cudaError_t cudaGraphDestroyNode(cudaGraphNode_t node) {
  OPENCUDA_RECORD_LOCAL(cudaGraphDestroyNode);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_destroy_node(reinterpret_cast<CUgraphNode>(node)));
}

// ── cudaGraphNodeGetType ────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11264）：查询节点类型。
// pType 出参**原样直传**驱动（cudaGraphNodeType 与 CUgraphNodeType 已钉死
// 同尺寸同对齐同值域 → 指针强转安全；失败时驱动写不写由驱动决定，与官方
// runtime 的行为一致 —— 实测见 SA-0056.md 场景 E13）。
extern "C" cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node, enum cudaGraphNodeType *pType) {
  OPENCUDA_RECORD_LOCAL(cudaGraphNodeGetType);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_node_get_type(reinterpret_cast<CUgraphNode>(node),
                                             reinterpret_cast<CUgraphNodeType*>(pType)));
}

// ── cudaGraphNodeGetDependencies ────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11403）：查询节点的前驱（依赖）节点。
// ⚠ 驱动侧取 cuGraphNodeGetDependencies_v2（基名是旧 3 参形态，无 edgeData）。
extern "C" cudaError_t cudaGraphNodeGetDependencies(cudaGraphNode_t node, cudaGraphNode_t *pDependencies, cudaGraphEdgeData *edgeData, size_t *pNumDependencies) {
  OPENCUDA_RECORD_LOCAL(cudaGraphNodeGetDependencies);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_node_get_dependencies(
      reinterpret_cast<CUgraphNode>(node), reinterpret_cast<CUgraphNode*>(pDependencies),
      reinterpret_cast<CUgraphEdgeData*>(edgeData), pNumDependencies));
}

// ── cudaGraphNodeGetDependentNodes ──────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11441）：查询节点的后继（依赖它的）节点。
// ⚠ 驱动侧取 cuGraphNodeGetDependentNodes_v2（基名是旧 3 参形态）。
extern "C" cudaError_t cudaGraphNodeGetDependentNodes(cudaGraphNode_t node, cudaGraphNode_t *pDependentNodes, cudaGraphEdgeData *edgeData, size_t *pNumDependentNodes) {
  OPENCUDA_RECORD_LOCAL(cudaGraphNodeGetDependentNodes);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_node_get_dependent_nodes(
      reinterpret_cast<CUgraphNode>(node), reinterpret_cast<CUgraphNode*>(pDependentNodes),
      reinterpret_cast<CUgraphEdgeData*>(edgeData), pNumDependentNodes));
}

// ── cudaGraphAddDependencies ────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11473）：往图里加 from→to 的边。
// ⚠ 驱动侧取 cuGraphAddDependencies_v2（基名是旧 4 参形态，无 edgeData）。
extern "C" cudaError_t cudaGraphAddDependencies(cudaGraph_t graph, const cudaGraphNode_t *from, const cudaGraphNode_t *to, const cudaGraphEdgeData *edgeData, size_t numDependencies) {
  OPENCUDA_RECORD_LOCAL(cudaGraphAddDependencies);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_add_dependencies(reinterpret_cast<CUgraph>(graph),
                                                reinterpret_cast<const CUgraphNode*>(from),
                                                reinterpret_cast<const CUgraphNode*>(to),
                                                reinterpret_cast<const CUgraphEdgeData*>(edgeData),
                                                numDependencies));
}

// ── cudaGraphRemoveDependencies ─────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11508）：删掉图里 from→to 的边。
// ⚠ 驱动侧取 cuGraphRemoveDependencies_v2（基名是旧 4 参形态）。
extern "C" cudaError_t cudaGraphRemoveDependencies(cudaGraph_t graph, const cudaGraphNode_t *from, const cudaGraphNode_t *to, const cudaGraphEdgeData *edgeData, size_t numDependencies) {
  OPENCUDA_RECORD_LOCAL(cudaGraphRemoveDependencies);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_remove_dependencies(reinterpret_cast<CUgraph>(graph),
                                                   reinterpret_cast<const CUgraphNode*>(from),
                                                   reinterpret_cast<const CUgraphNode*>(to),
                                                   reinterpret_cast<const CUgraphEdgeData*>(edgeData),
                                                   numDependencies));
}

// ── cudaGraphGetEdges ───────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11366）：取图里的全部边。
// ⚠ 驱动侧取 cuGraphGetEdges_v2（基名是旧 4 参形态，无 edgeData）。
extern "C" cudaError_t cudaGraphGetEdges(cudaGraph_t graph, cudaGraphNode_t *from, cudaGraphNode_t *to, cudaGraphEdgeData *edgeData, size_t *numEdges) {
  OPENCUDA_RECORD_LOCAL(cudaGraphGetEdges);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_get_edges(reinterpret_cast<CUgraph>(graph),
                                         reinterpret_cast<CUgraphNode*>(from),
                                         reinterpret_cast<CUgraphNode*>(to),
                                         reinterpret_cast<CUgraphEdgeData*>(edgeData), numEdges));
}

// ── cudaGraphGetRootNodes ───────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11326）：取图里的根节点（无前驱的节点）。
// ⚠ 驱动侧 cuGraphGetRootNodes **没有** _v2（导出表只有基名）。
extern "C" cudaError_t cudaGraphGetRootNodes(cudaGraph_t graph, cudaGraphNode_t *pRootNodes, size_t *pNumRootNodes) {
  OPENCUDA_RECORD_LOCAL(cudaGraphGetRootNodes);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_get_root_nodes(reinterpret_cast<CUgraph>(graph),
                                              reinterpret_cast<CUgraphNode*>(pRootNodes),
                                              pNumRootNodes));
}

// ── cudaGraphNodeFindInClone ────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11233）：把原图里的节点映射到克隆图里的对应
// 节点（克隆不保留句柄身份，必须经此映射）。
extern "C" cudaError_t cudaGraphNodeFindInClone(cudaGraphNode_t *pNode, cudaGraphNode_t originalNode, cudaGraph_t clonedGraph) {
  OPENCUDA_RECORD_LOCAL(cudaGraphNodeFindInClone);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_node_find_in_clone(reinterpret_cast<CUgraphNode*>(pNode),
                                                  reinterpret_cast<CUgraphNode>(originalNode),
                                                  reinterpret_cast<CUgraph>(clonedGraph)));
}

// ════════════════════════════════════════════════════════════════════════════
// B 组 · 3 个 `_ptsz`：翻译默认流 → 调本文件内的基名（SA-0034 范式）
// ════════════════════════════════════════════════════════════════════════════

// ── cudaGraphUpload_ptsz ────────────────────────────────────────────────────
extern "C" cudaError_t cudaGraphUpload_ptsz(cudaGraphExec_t graphExec, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaGraphUpload_ptsz);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  return cudaGraphUpload(graphExec, TranslateDefaultStream(stream));
}

// ── cudaStreamBeginCaptureToGraph_ptsz ──────────────────────────────────────
//
// 翻译规则：stream == 0 → per-thread(0x2)；基名内部再做 TranslateStream
// （0x2 原样透传 → 驱动收到 CU_STREAM_PER_THREAD）。
extern "C" cudaError_t cudaStreamBeginCaptureToGraph_ptsz(cudaStream_t stream, cudaGraph_t graph, const cudaGraphNode_t *dependencies, const cudaGraphEdgeData *dependencyData, size_t numDependencies, enum cudaStreamCaptureMode mode) {
  OPENCUDA_RECORD_LOCAL(cudaStreamBeginCaptureToGraph_ptsz);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  return cudaStreamBeginCaptureToGraph(TranslateDefaultStream(stream), graph, dependencies,
                                       dependencyData, numDependencies, mode);
}

// ── cudaStreamUpdateCaptureDependencies_ptsz ────────────────────────────────
extern "C" cudaError_t cudaStreamUpdateCaptureDependencies_ptsz(cudaStream_t stream, cudaGraphNode_t *dependencies, const cudaGraphEdgeData *dependencyData, size_t numDependencies, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaStreamUpdateCaptureDependencies_ptsz);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  return cudaStreamUpdateCaptureDependencies(TranslateDefaultStream(stream), dependencies,
                                             dependencyData, numDependencies, flags);
}

// ════════════════════════════════════════════════════════════════════════════
// C 组 · 2 个 `_ptsz`：翻译默认流 → 调其它文件的基名（基名已是 T）
// ════════════════════════════════════════════════════════════════════════════

// ── cudaGraphLaunch_ptsz ────────────────────────────────────────────────────
//
// 基名 cudaGraphLaunch 是 SA-0035 的强定义（graph_capture_chain.cc）→
// 经 -Bsymbolic 绑定到产物内的强定义（SA-0034/0043 已验证的手法）。
extern "C" cudaError_t cudaGraphLaunch_ptsz(cudaGraphExec_t graphExec, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaGraphLaunch_ptsz);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  return ::cudaGraphLaunch(graphExec, TranslateDefaultStream(stream));
}

// ── cudaEventRecordWithFlags_ptsz ───────────────────────────────────────────
//
// 基名 cudaEventRecordWithFlags 是 SA-0036 的强定义。
extern "C" cudaError_t cudaEventRecordWithFlags_ptsz(cudaEvent_t event, cudaStream_t stream, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaEventRecordWithFlags_ptsz);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  return ::cudaEventRecordWithFlags(event, TranslateDefaultStream(stream), flags);
}

// ════════════════════════════════════════════════════════════════════════════
// D 组 · 1 个 `_ptsz`：驱动直通 + params 结构体内的流翻译
// ════════════════════════════════════════════════════════════════════════════

// ── cudaGraphInstantiateWithParams_ptsz ─────────────────────────────────────
//
// 与基名的唯一差别：uploadStream == cudaStreamDefault(0) 时按 **per-thread**
// 解释（SA-0034 实测规则）。做法：复制 params 改副本（**不改调用方的结构体**）
// → 调驱动 → 出参（errNode_out / result_out）从副本拷回 —— 驱动不写出参时
// 副本保持调用方原值（=「不写」语义，§9.2.1 第 5 条）。
extern "C" cudaError_t cudaGraphInstantiateWithParams_ptsz(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, cudaGraphInstantiateParams *instantiateParams) {
  OPENCUDA_RECORD_LOCAL(cudaGraphInstantiateWithParams_ptsz);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphLifecycleApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (instantiateParams == nullptr) {
    // 错误码不猜：原样透传给驱动，由驱动报与官方同值的码（实测见 SA-0056.md）。
    return ToCudaError(api.graph_instantiate_with_params(
        reinterpret_cast<CUgraphExec*>(pGraphExec), reinterpret_cast<CUgraph>(graph), nullptr));
  }
  cudaGraphInstantiateParams translated = *instantiateParams;
  translated.uploadStream = TranslateDefaultStream(translated.uploadStream);
  const cudaError_t rc = ToCudaError(api.graph_instantiate_with_params(
      reinterpret_cast<CUgraphExec*>(pGraphExec), reinterpret_cast<CUgraph>(graph),
      reinterpret_cast<CUDA_GRAPH_INSTANTIATE_PARAMS*>(&translated)));
  instantiateParams->errNode_out = translated.errNode_out;
  instantiateParams->result_out = translated.result_out;
  return rc;
}

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是本地路径」而不是「转发给官方」。
// 这个名字不以 `cuda` / `__cuda` 开头 → gen_forwarders.py 不会把它当成
// 「已实现的 CUDA 符号」（与 graph_capture_chain.cc 的钩子同一做法）。
extern "C" unsigned long long opencuda_cudart_graph_lifecycle_local_count(void) {
  return static_cast<unsigned long long>(::opencuda::cudart::GraphLifecycleLocalCallCount());
}
