// OpenCuda · libcudart · graph · 「图族 A2a：薄封装」（14 个符号）
//
// 任务：T-m7-graph-a2a-thin-wrappers · SA-0061 · 阶段 2 批次 **图族 A2a**
//
// ── 本文件负责的 14 个符号 ───────────────────────────────────────────────────
//
// 捕获链 `_ptsz`（3）：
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
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（只抄声明，不抄实现）。
// 11 个基名的原型**不在本文件复写**（避免 gen_forwarders.py 行扫描误判，
// 见 graph_a2a.h 的说明）。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、路由表：14 个符号各走哪条路（依据 = cuda.h 重命名表 + libcuda.so.1
//     实测导出表 + SA-0061.md 探针实测，三方核对）
// ════════════════════════════════════════════════════════════════════════════
//
// A · 11 个 → **驱动直通**（本文件的 DriverGraphA2aApi）。**版本后缀核对
//   结论：11 个全部是基名形态，无 _v2**（cuda.h:140-240 重命名表不含它们 +
//   libcuda.so.1 导出表逐个核对，2026-12-05）：
//   cudaGraphExecGetFlags             → cuGraphExecGetFlags
//   cudaGraphNodeGetEnabled           → cuGraphNodeGetEnabled
//   cudaGraphNodeSetEnabled           → cuGraphNodeSetEnabled
//   cudaGraphConditionalHandleCreate  → cuGraphConditionalHandleCreate
//                                        ⚠ 驱动形态**多一个 CUcontext 参数**
//                                        （cuda.h:21582）→ 传调用时的当前
//                                        上下文（cuCtxGetCurrent）。实测：
//                                        官方在可达场景下与「当前上下文」
//                                        行为一致；NULL 上下文驱动回 201。
//   cudaGraphDebugDotPrint            → cuGraphDebugDotPrint
//   cudaGraphAddChildGraphNode        → cuGraphAddChildGraphNode
//   cudaGraphChildGraphNodeGetGraph   → cuGraphChildGraphNodeGetGraph
//   cudaGraphExecChildGraphNodeSetParams → cuGraphExecChildGraphNodeSetParams
//   cudaGraphAddEventRecordNode       → cuGraphAddEventRecordNode
//   cudaGraphAddEventWaitNode         → cuGraphAddEventWaitNode
//   cudaGraphEventRecordNodeGetEvent  → cuGraphEventRecordNodeGetEvent
//
// B · 3 个 `_ptsz` → **翻译默认流 → 调 SA-0035 的基名**（基名已是 T，
//   graph_capture_chain.cc；经 -Bsymbolic 绑定到产物内的强定义，SA-0034/0043
//   已验证的手法）：
//   cudaStreamBeginCapture_ptsz   → cudaStreamBeginCapture
//   cudaStreamEndCapture_ptsz     → cudaStreamEndCapture
//   cudaStreamGetCaptureInfo_ptsz → cudaStreamGetCaptureInfo
//   规则（SA-0034 实测）：stream == cudaStreamDefault(0) → cudaStreamPerThread
//   (0x2)，其余（尤其 cudaStreamLegacy(0x1)）原样透传。
//   **逐个实测无例外**（SA-0061.md §四.1）：`_ptsz`(0) 与基名(per-thread)
//   全部同码 —— 没有 cudaMemcpy3DBatchAsync_ptsz 那类「仍拒绝默认流」的例外。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、结构体与枚举的 ABI 钉死（本批新增的对）
// ════════════════════════════════════════════════════════════════════════════
//
// 1. 子图节点 ownership 枚举：cudaGraphChildGraphNodeOwnership（driver_types.h
//    :3426）↔ CUgraphChildGraphNodeOwnership（cuda.h:4717）：Clone=0 / Move=1
//    逐值同 → 指针可直传（AddChildGraphNode 不经过它，但 A2b/A3c 的
//    cudaGraphAddNode(nodeParams) 路径会用到 —— 先钉死）。
// 2. 子图节点参数：cudaChildGraphNodeParams ↔ CUDA_CHILD_GRAPH_NODE_PARAMS
//    （graph + ownership 两字段同偏移同尺寸）。
// 3. 节点类型枚举抽查：Graph=4 / WaitEvent=6 / EventRecord=7 逐值同
//    （runtime 与 driver 两套标签）。
// 4. 条件句柄：cudaGraphConditionalHandle（unsigned long long）↔
//    CUgraphConditionalHandle（cuuint64_t，LP64 下是 unsigned long）→
//    **不是同一类型**（is_same 为假）但 sizeof/alignof 相同 → 指针
//    reinterpret_cast 直传安全（static_assert 钉死尺寸）。
//
// ⚠ cudaGraphEdgeData ↔ CUgraphEdgeData 的钉死与 SA-0035/0056 相同 —— 本批
//   的 `_ptsz` 走基名（SA-0035 已钉），11 个直通符号不碰边数据 → 本文件
//   不重复钉（两个 TU 的 static_assert 互不可见，但 SA-0035 的 TU 仍在）。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、驱动 API 全部 dlsym（硬约束，与 graph_lifecycle.cc 相同）
// ════════════════════════════════════════════════════════════════════════════
//
// 构建期**绝不**引用 cuGraph* / cuCtx* / cuStream* —— 那会给产物新增
// `NEEDED libcuda.so.1` → 违反 ADR-002。运行时 dlopen("libcuda.so.1") +
// dlsym，进程内只解析一次。**每个驱动入口单独判空**（猜名字会静默拿到
// nullptr —— stage2-batches.md §3 第 23 条坑）。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、官方行为实测（2026-12-05 · CUDA 13.0 · RTX 4070 Laptop sm_89）
// ════════════════════════════════════════════════════════════════════════════
//
// 完整实测表（含全部错误路径、校验顺序、`_ptsz` 同码矩阵、已销毁流段错误
// 证据）见 docs/reports/surface/SA-0061.md。本文件是**纯直通/纯翻译**：除
// 「驱动未初始化 → 3」「ConditionalHandleCreate 补当前上下文」「_ptsz 的流
// 翻译」外不做任何入参改写 → 返回码与校验顺序天然跟随驱动/基名。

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
#include "libcudart/graph/graph_a2a.h"
#include "libcudart/runtime/runtime_default_stream_variants.h"
#include "opencuda/opencuda_forward_template.h"

// 默认流的翻译规则在 SA-0034 里（实测结论）；这里直接复用，不复制实现。
using opencuda::cudart::TranslateDefaultStream;

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠ cuda.h 里 cuGraph* 一批入口会被 __CUDA_API_PTSZ / 版本重命名宏改写。
//    我们**自己写类型 + 用字符串 dlsym**，就完全不受那些宏影响。
using DriverGraphExecGetFlagsFn = CUresult (*)(CUgraphExec, cuuint64_t*);
using DriverGraphNodeGetEnabledFn = CUresult (*)(CUgraphExec, CUgraphNode, unsigned int*);
using DriverGraphNodeSetEnabledFn = CUresult (*)(CUgraphExec, CUgraphNode, unsigned int);
using DriverGraphConditionalHandleCreateFn =
    CUresult (*)(CUgraphConditionalHandle*, CUgraph, CUcontext, unsigned int, unsigned int);
using DriverGraphDebugDotPrintFn = CUresult (*)(CUgraph, const char*, unsigned int);
using DriverGraphAddChildGraphNodeFn =
    CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, CUgraph);
using DriverGraphChildGraphNodeGetGraphFn = CUresult (*)(CUgraphNode, CUgraph*);
using DriverGraphExecChildGraphNodeSetParamsFn =
    CUresult (*)(CUgraphExec, CUgraphNode, CUgraph);
using DriverGraphAddEventRecordNodeFn =
    CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, CUevent);
using DriverGraphAddEventWaitNodeFn = DriverGraphAddEventRecordNodeFn;  // 参数列表逐字相同
using DriverGraphEventRecordNodeGetEventFn = CUresult (*)(CUgraphNode, CUevent*);
using DriverCtxGetCurrentFn = CUresult (*)(CUcontext*);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverGraphA2aApi {
  DriverGraphExecGetFlagsFn graph_exec_get_flags = nullptr;
  DriverGraphNodeGetEnabledFn graph_node_get_enabled = nullptr;
  DriverGraphNodeSetEnabledFn graph_node_set_enabled = nullptr;
  DriverGraphConditionalHandleCreateFn graph_conditional_handle_create = nullptr;
  DriverGraphDebugDotPrintFn graph_debug_dot_print = nullptr;
  DriverGraphAddChildGraphNodeFn graph_add_child_graph_node = nullptr;
  DriverGraphChildGraphNodeGetGraphFn graph_child_graph_node_get_graph = nullptr;
  DriverGraphExecChildGraphNodeSetParamsFn graph_exec_child_graph_node_set_params = nullptr;
  DriverGraphAddEventRecordNodeFn graph_add_event_record_node = nullptr;
  DriverGraphAddEventWaitNodeFn graph_add_event_wait_node = nullptr;
  DriverGraphEventRecordNodeGetEventFn graph_event_record_node_get_event = nullptr;
  DriverCtxGetCurrentFn ctx_get_current = nullptr;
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

// 取驱动 API（进程内只解析一次）。
//
// ⚠ 版本后缀核对结论（SA-0061.md §三）：本批 11 个驱动符号**全部是基名
//   形态**（cuda.h:140-240 重命名表不含 + 导出表逐个核对）—— 与 graph_lifecycle
//   的 6 个 _v2 不同，这里没有旧形态陷阱；但**仍逐个 dlsym + 判空**，
//   不凭「应该没有」省略核对。
const DriverGraphA2aApi& GetDriverApi() {
  static DriverGraphA2aApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.graph_exec_get_flags = reinterpret_cast<DriverGraphExecGetFlagsFn>(
        dlsym(handle, "cuGraphExecGetFlags"));
    api.graph_node_get_enabled = reinterpret_cast<DriverGraphNodeGetEnabledFn>(
        dlsym(handle, "cuGraphNodeGetEnabled"));
    api.graph_node_set_enabled = reinterpret_cast<DriverGraphNodeSetEnabledFn>(
        dlsym(handle, "cuGraphNodeSetEnabled"));
    api.graph_conditional_handle_create =
        reinterpret_cast<DriverGraphConditionalHandleCreateFn>(
            dlsym(handle, "cuGraphConditionalHandleCreate"));
    api.graph_debug_dot_print = reinterpret_cast<DriverGraphDebugDotPrintFn>(
        dlsym(handle, "cuGraphDebugDotPrint"));
    api.graph_add_child_graph_node = reinterpret_cast<DriverGraphAddChildGraphNodeFn>(
        dlsym(handle, "cuGraphAddChildGraphNode"));
    api.graph_child_graph_node_get_graph =
        reinterpret_cast<DriverGraphChildGraphNodeGetGraphFn>(
            dlsym(handle, "cuGraphChildGraphNodeGetGraph"));
    api.graph_exec_child_graph_node_set_params =
        reinterpret_cast<DriverGraphExecChildGraphNodeSetParamsFn>(
            dlsym(handle, "cuGraphExecChildGraphNodeSetParams"));
    api.graph_add_event_record_node = reinterpret_cast<DriverGraphAddEventRecordNodeFn>(
        dlsym(handle, "cuGraphAddEventRecordNode"));
    api.graph_add_event_wait_node = reinterpret_cast<DriverGraphAddEventWaitNodeFn>(
        dlsym(handle, "cuGraphAddEventWaitNode"));
    api.graph_event_record_node_get_event =
        reinterpret_cast<DriverGraphEventRecordNodeGetEventFn>(
            dlsym(handle, "cuGraphEventRecordNodeGetEvent"));
    api.ctx_get_current =
        reinterpret_cast<DriverCtxGetCurrentFn>(dlsym(handle, "cuCtxGetCurrent"));
    api.ok = api.graph_exec_get_flags != nullptr && api.graph_node_get_enabled != nullptr &&
             api.graph_node_set_enabled != nullptr && api.graph_conditional_handle_create != nullptr &&
             api.graph_debug_dot_print != nullptr && api.graph_add_child_graph_node != nullptr &&
             api.graph_child_graph_node_get_graph != nullptr &&
             api.graph_exec_child_graph_node_set_params != nullptr &&
             api.graph_add_event_record_node != nullptr && api.graph_add_event_wait_node != nullptr &&
             api.graph_event_record_node_get_event != nullptr && api.ctx_get_current != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 与 graph_lifecycle.cc 的 ToCudaError 同一套（两套枚举数值刻意对齐；
// static_assert 把这件事变成编译期事实）。last-error 写点：S2 一切同步失败
// 都写 / S3 成功 no-op。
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
static_assert(static_cast<int>(CUDA_ERROR_STREAM_CAPTURE_IMPLICIT) ==
                  static_cast<int>(cudaErrorStreamCaptureImplicit),
              "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT 必须与 cudaErrorStreamCaptureImplicit 同值");
static_assert(static_cast<int>(CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE) ==
                  static_cast<int>(cudaErrorGraphExecUpdateFailure),
              "CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE 必须与 cudaErrorGraphExecUpdateFailure 同值");
// DebugDotPrint 的落盘失败码（实测 304，SA-0061.md §四.6）：
static_assert(static_cast<int>(CUDA_ERROR_OPERATING_SYSTEM) ==
                  static_cast<int>(cudaErrorOperatingSystem),
              "CUDA_ERROR_OPERATING_SYSTEM 必须与 cudaErrorOperatingSystem 同值");
static_assert(static_cast<int>(cudaErrorOperatingSystem) == 304,
              "cudaErrorOperatingSystem 必须是 304（DebugDotPrint 落盘失败实测码）");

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
        // （两套枚举是刻意对齐的；实测 304/401/900/901/906/910 等也是同值）。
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

// 子图节点 ownership 枚举：Clone=0 / Move=1 逐值同（任务书 §二.2 的硬要求）。
static_assert(static_cast<int>(cudaGraphChildGraphOwnershipClone) ==
                  static_cast<int>(CU_GRAPH_CHILD_GRAPH_OWNERSHIP_CLONE),
              "子图 ownership Clone 枚举值必须一致");
static_assert(static_cast<int>(cudaGraphChildGraphOwnershipMove) ==
                  static_cast<int>(CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE),
              "子图 ownership Move 枚举值必须一致");
static_assert(sizeof(cudaGraphChildGraphNodeOwnership) ==
                  sizeof(CUgraphChildGraphNodeOwnership),
              "cudaGraphChildGraphNodeOwnership 与 CUgraphChildGraphNodeOwnership 必须同尺寸");

// 子图节点参数结构体：graph + ownership 两字段同偏移同尺寸。
static_assert(sizeof(cudaChildGraphNodeParams) == sizeof(CUDA_CHILD_GRAPH_NODE_PARAMS),
              "cudaChildGraphNodeParams 与 CUDA_CHILD_GRAPH_NODE_PARAMS 必须同尺寸");
static_assert(offsetof(cudaChildGraphNodeParams, graph) ==
                  offsetof(CUDA_CHILD_GRAPH_NODE_PARAMS, graph),
              "子图参数 graph 偏移必须一致");
static_assert(offsetof(cudaChildGraphNodeParams, ownership) ==
                  offsetof(CUDA_CHILD_GRAPH_NODE_PARAMS, ownership),
              "子图参数 ownership 偏移必须一致");

// 节点类型枚举抽查（本批三个节点族的类型读回值）：Graph=4 / WaitEvent=6 /
// EventRecord=7 逐值同。
static_assert(static_cast<int>(cudaGraphNodeTypeGraph) ==
                  static_cast<int>(CU_GRAPH_NODE_TYPE_GRAPH),
              "节点类型 Graph 枚举值必须一致");
static_assert(static_cast<int>(cudaGraphNodeTypeWaitEvent) ==
                  static_cast<int>(CU_GRAPH_NODE_TYPE_WAIT_EVENT),
              "节点类型 WaitEvent 枚举值必须一致");
static_assert(static_cast<int>(cudaGraphNodeTypeEventRecord) ==
                  static_cast<int>(CU_GRAPH_NODE_TYPE_EVENT_RECORD),
              "节点类型 EventRecord 枚举值必须一致");

// 条件句柄：runtime 是 unsigned long long，driver 是 cuuint64_t（LP64 下
// unsigned long）→ **不是同一类型**，但尺寸/对齐相同 → 出参指针
// reinterpret_cast 直传安全。
static_assert(sizeof(cudaGraphConditionalHandle) == sizeof(CUgraphConditionalHandle),
              "cudaGraphConditionalHandle 与 CUgraphConditionalHandle 必须同尺寸");
static_assert(alignof(cudaGraphConditionalHandle) == alignof(CUgraphConditionalHandle),
              "cudaGraphConditionalHandle 与 CUgraphConditionalHandle 必须同对齐");
static_assert(sizeof(cudaGraphConditionalHandle) == 8, "条件句柄必须是 8 字节");

// ── ABI 守卫：11 个直通入口的**参数类型**必须与官方声明逐字一致 ────────────
//
// 抄错字段就是**编译错误**，不会变成静默的 ABI 漂移（任务书 §六.4）。
static_assert(std::is_same<decltype(&::cudaGraphExecGetFlags),
                           cudaError_t (*)(cudaGraphExec_t, unsigned long long*)>::value,
              "cudaGraphExecGetFlags 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphNodeGetEnabled),
                           cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t,
                                           unsigned int*)>::value,
              "cudaGraphNodeGetEnabled 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphNodeSetEnabled),
                           cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t,
                                           unsigned int)>::value,
              "cudaGraphNodeSetEnabled 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphConditionalHandleCreate),
                           cudaError_t (*)(cudaGraphConditionalHandle*, cudaGraph_t,
                                           unsigned int, unsigned int)>::value,
              "cudaGraphConditionalHandleCreate 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphDebugDotPrint),
                           cudaError_t (*)(cudaGraph_t, const char*, unsigned int)>::value,
              "cudaGraphDebugDotPrint 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphAddChildGraphNode),
                           cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                           const cudaGraphNode_t*, size_t,
                                           cudaGraph_t)>::value,
              "cudaGraphAddChildGraphNode 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphChildGraphNodeGetGraph),
                           cudaError_t (*)(cudaGraphNode_t, cudaGraph_t*)>::value,
              "cudaGraphChildGraphNodeGetGraph 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphExecChildGraphNodeSetParams),
                           cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t,
                                           cudaGraph_t)>::value,
              "cudaGraphExecChildGraphNodeSetParams 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphAddEventRecordNode),
                           cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                           const cudaGraphNode_t*, size_t,
                                           cudaEvent_t)>::value,
              "cudaGraphAddEventRecordNode 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphAddEventWaitNode),
                           cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                           const cudaGraphNode_t*, size_t,
                                           cudaEvent_t)>::value,
              "cudaGraphAddEventWaitNode 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphEventRecordNodeGetEvent),
                           cudaError_t (*)(cudaGraphNode_t, cudaEvent_t*)>::value,
              "cudaGraphEventRecordNodeGetEvent 的参数类型必须与官方声明逐字一致");

// ── ABI 守卫：3 个 `_ptsz` 变体的类型必须与对应**官方基名**完全一致 ────────
//
// 官方只是改了名字（#define api api##_ptsz），参数列表逐字相同；
// 我们的声明抄错一个字段 → 这里编译失败。
static_assert(std::is_same<decltype(&cudaStreamBeginCapture_ptsz),
                           decltype(&::cudaStreamBeginCapture)>::value,
              "cudaStreamBeginCapture_ptsz ABI 必须与基名一致");
static_assert(std::is_same<decltype(&cudaStreamEndCapture_ptsz),
                           decltype(&::cudaStreamEndCapture)>::value,
              "cudaStreamEndCapture_ptsz ABI 必须与基名一致");
static_assert(std::is_same<decltype(&cudaStreamGetCaptureInfo_ptsz),
                           decltype(&::cudaStreamGetCaptureInfo)>::value,
              "cudaStreamGetCaptureInfo_ptsz ABI 必须与基名一致");

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t GraphA2aLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// A 组 · 11 个：驱动直通
// ════════════════════════════════════════════════════════════════════════════

// ── cudaGraphExecGetFlags ───────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11814）：读实例化时的 flags。
// 实测（SA-0061.md §四.2）：Instantiate(flags=0) → 读回 0；flags=1 → 读回 1
// （读回与构造一致）；exec/flags 任一 NULL → 1（出参不写）。
extern "C" cudaError_t cudaGraphExecGetFlags(cudaGraphExec_t graphExec, unsigned long long *flags) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExecGetFlags);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_exec_get_flags(reinterpret_cast<CUgraphExec>(graphExec),
                                              reinterpret_cast<cuuint64_t*>(flags)));
}

// ── cudaGraphNodeGetEnabled ─────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12510）：查节点在 exec 里是否启用。
// 实测：新建节点默认启用（读回 1）；SetEnabled(false) 后读回 0；
// exec/node/isEnabled 任一 NULL → 1（出参不写）。
extern "C" cudaError_t cudaGraphNodeGetEnabled(cudaGraphExec_t hGraphExec, cudaGraphNode_t hNode, unsigned int *isEnabled) {
  OPENCUDA_RECORD_LOCAL(cudaGraphNodeGetEnabled);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_node_get_enabled(reinterpret_cast<CUgraphExec>(hGraphExec),
                                                reinterpret_cast<CUgraphNode>(hNode), isEnabled));
}

// ── cudaGraphNodeSetEnabled ─────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12476）：启用/禁用 exec 里的节点。
// ⚠ 官方文档注明「**目前只支持 kernel / memset / memcpy 节点**」→ 其它类型
//   （空节点/事件节点/子图节点）实测回 **1**（InvalidValue，SA-0061.md
//   §四.3）—— 这是**文档化的行为**，不是缺陷；直通驱动天然继承。
// 实测：memset 节点禁用后 Launch → 节点被跳过（dst 不被写）；重新启用后
// 执行（SA-0061.md §四.3 的可观察性验证）。
extern "C" cudaError_t cudaGraphNodeSetEnabled(cudaGraphExec_t hGraphExec, cudaGraphNode_t hNode, unsigned int isEnabled) {
  OPENCUDA_RECORD_LOCAL(cudaGraphNodeSetEnabled);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_node_set_enabled(reinterpret_cast<CUgraphExec>(hGraphExec),
                                                reinterpret_cast<CUgraphNode>(hNode), isEnabled));
}

// ── cudaGraphConditionalHandleCreate ────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:13013）：为条件节点创建句柄。
// ⚠ 本批**唯一**有参数差异的直通符号：驱动形态（cuda.h:21582）多一个
//   CUcontext 参数。实测（SA-0061.md §四.7）：
//     * NULL 上下文 → 驱动回 201（InvalidContext）→ 官方必传有效上下文；
//     * primary / secondary / 图所属上下文三种选择在**所有可达场景**下
//       与官方行为一致（rc 均为 0，无法区分）→ 选「调用时的当前上下文」
//       （runtime API 的惯例；EnsureDriverInitialized 之后必有当前上下文）。
//   若调用方把上下文 pop 光了（不可达状态）→ 传 NULL → 驱动回 201 →
//   映射 cudaErrorDeviceUninitialized(201)。不伪造成功（§5.3）。
// 实测：flags 非法位（99 / 1<<20）→ 1；defaultLaunchValue 任意值（999）→ 0；
// 出参/图任一 NULL → 1。
extern "C" cudaError_t cudaGraphConditionalHandleCreate(cudaGraphConditionalHandle *pHandle_out, cudaGraph_t graph, unsigned int defaultLaunchValue, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaGraphConditionalHandleCreate);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 当前上下文（见上方注释：与官方在所有可达场景一致）。
  CUcontext ctx = nullptr;
  api.ctx_get_current(&ctx);
  return ToCudaError(api.graph_conditional_handle_create(
      reinterpret_cast<CUgraphConditionalHandle*>(pHandle_out),
      reinterpret_cast<CUgraph>(graph), ctx, defaultLaunchValue, flags));
}

// ── cudaGraphDebugDotPrint ──────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12723）：把图结构写成 DOT 文件。
// ⚠ **有落盘路径参数**：实测（SA-0061.md §四.6）——
//   目录不存在 / 空字符串路径 → **304**（cudaErrorOperatingSystem，与官方
//   头文件文档的返回码列表一致）；path 是已存在目录 → **0**（官方quirk：
//   不报错也不写）；非法 flag 位（1<<20）→ **0**（忽略）；
//   graph/path 任一 NULL → 1。
//   单元测试只写 $HOME / /tmp，**绝不往仓库写文件**。
extern "C" cudaError_t cudaGraphDebugDotPrint(cudaGraph_t graph, const char *path, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaGraphDebugDotPrint);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_debug_dot_print(reinterpret_cast<CUgraph>(graph), path, flags));
}

// ── cudaGraphAddChildGraphNode ──────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10397）：加一个子图节点（子图被**克隆**进
// 父图 —— ownership 默认 Clone=0；Move=1 只经 cudaGraphAddNode 的
// nodeParams 路径，属 A2b/A3c）。
// 实测（SA-0061.md §四.4）：成功 → 0；出参/父图/子图任一 NULL → 1。
extern "C" cudaError_t cudaGraphAddChildGraphNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, cudaGraph_t childGraph) {
  OPENCUDA_RECORD_LOCAL(cudaGraphAddChildGraphNode);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_add_child_graph_node(
      reinterpret_cast<CUgraphNode*>(pGraphNode), reinterpret_cast<CUgraph>(graph),
      reinterpret_cast<const CUgraphNode*>(pDependencies), numDependencies,
      reinterpret_cast<CUgraph>(childGraph)));
}

// ── cudaGraphChildGraphNodeGetGraph ─────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10424）：取子图节点持有的图。
// ⚠ 实测（SA-0061.md §四.4）：返回的是**节点持有的克隆图**（句柄 ≠ 传入
//   AddChildGraphNode 的原子图，但内容一致 —— 节点数逐项对得上）。
//   「读回与构造一致」的口径 = **内容一致**（句柄不同是官方语义：克隆）。
// 错误路径：node/out 任一 NULL → 1（出参不写）；作用于非子图节点（空节点）
// → 1。
extern "C" cudaError_t cudaGraphChildGraphNodeGetGraph(cudaGraphNode_t node, cudaGraph_t *pGraph) {
  OPENCUDA_RECORD_LOCAL(cudaGraphChildGraphNodeGetGraph);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_child_graph_node_get_graph(reinterpret_cast<CUgraphNode>(node),
                                                          reinterpret_cast<CUgraph*>(pGraph)));
}

// ── cudaGraphExecChildGraphNodeSetParams ────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12250）：更新 exec 里子图节点的子图。
// ⚠ 实测（SA-0061.md §四.5）：**新子图的拓扑（含节点插入顺序）必须与原子
//   图一致**，否则 → **910**（cudaErrorGraphExecUpdateFailure）；拓扑一致
//   （1 空节点 ↔ 1 空节点）→ 0，且后续 Launch/Sync 正常。
// 错误路径：exec/node/childGraph 任一 NULL → 1；作用于非子图节点 → 1。
extern "C" cudaError_t cudaGraphExecChildGraphNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t node, cudaGraph_t childGraph) {
  OPENCUDA_RECORD_LOCAL(cudaGraphExecChildGraphNodeSetParams);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_exec_child_graph_node_set_params(
      reinterpret_cast<CUgraphExec>(hGraphExec), reinterpret_cast<CUgraphNode>(node),
      reinterpret_cast<CUgraph>(childGraph)));
}

// ── cudaGraphAddEventRecordNode ─────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10506）：加一个事件记录节点。
// 实测（SA-0061.md §四.8）：成功 → 0；出参/图/event 任一 NULL → 1
// （**event=NULL 也回 1**，不是 400）；全链 Instantiate → Launch → Sync →
// EventQuery=0（事件真被记录）。
extern "C" cudaError_t cudaGraphAddEventRecordNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, cudaEvent_t event) {
  OPENCUDA_RECORD_LOCAL(cudaGraphAddEventRecordNode);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_add_event_record_node(
      reinterpret_cast<CUgraphNode*>(pGraphNode), reinterpret_cast<CUgraph>(graph),
      reinterpret_cast<const CUgraphNode*>(pDependencies), numDependencies,
      reinterpret_cast<CUevent>(event)));
}

// ── cudaGraphAddEventWaitNode ───────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10608）：加一个事件等待节点。
// 实测：与 AddEventRecordNode 逐项同码（错误矩阵全 1，成功 0）。
extern "C" cudaError_t cudaGraphAddEventWaitNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, cudaEvent_t event) {
  OPENCUDA_RECORD_LOCAL(cudaGraphAddEventWaitNode);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_add_event_wait_node(
      reinterpret_cast<CUgraphNode*>(pGraphNode), reinterpret_cast<CUgraph>(graph),
      reinterpret_cast<const CUgraphNode*>(pDependencies), numDependencies,
      reinterpret_cast<CUevent>(event)));
}

// ── cudaGraphEventRecordNodeGetEvent ────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:10533）：取事件记录节点持有的事件。
// 实测（SA-0061.md §四.8）：读回与构造一致（**返回的就是传入的 event 句柄**，
// got_is_event=1）；node/out 任一 NULL → 1（出参不写）；作用于非事件节点
// （空节点）→ 1。
extern "C" cudaError_t cudaGraphEventRecordNodeGetEvent(cudaGraphNode_t node, cudaEvent_t *event_out) {
  OPENCUDA_RECORD_LOCAL(cudaGraphEventRecordNodeGetEvent);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphA2aApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_event_record_node_get_event(reinterpret_cast<CUgraphNode>(node),
                                                           reinterpret_cast<CUevent*>(event_out)));
}

// ════════════════════════════════════════════════════════════════════════════
// B 组 · 3 个 `_ptsz`：翻译默认流 → 调 SA-0035 的基名（基名已是 T）
// ════════════════════════════════════════════════════════════════════════════
//
// 基名 cudaStreamBeginCapture / cudaStreamEndCapture / cudaStreamGetCaptureInfo
// 是 SA-0035 的强定义（graph_capture_chain.cc）→ 经 -Bsymbolic 绑定到产物内
// 的强定义（SA-0034/0043 已验证的手法）。
//
// 翻译规则（SA-0034 实测）：stream == cudaStreamDefault(0) →
// cudaStreamPerThread(0x2)；其余（尤其 cudaStreamLegacy(0x1)）原样透传。
// **本批逐个实测无例外**（SA-0061.md §四.1）：`_ptsz`(0) 与基名(per-thread)
// 全部同码（BeginCapture/EndCapture/GetCaptureInfo 三类 × stream 0/legacy/
// 真流/已销毁流四种 —— 已销毁流两侧都段错误，不进单测，证据已留）。

// ── cudaStreamBeginCapture_ptsz ─────────────────────────────────────────────
extern "C" cudaError_t cudaStreamBeginCapture_ptsz(cudaStream_t stream, enum cudaStreamCaptureMode mode) {
  OPENCUDA_RECORD_LOCAL(cudaStreamBeginCapture_ptsz);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  return ::cudaStreamBeginCapture(TranslateDefaultStream(stream), mode);
}

// ── cudaStreamEndCapture_ptsz ───────────────────────────────────────────────
//
// pGraph=NULL 的处理由基名负责（SA-0035：官方允许 NULL，用局部变量接住再
// 丢掉）→ 透传即可。
extern "C" cudaError_t cudaStreamEndCapture_ptsz(cudaStream_t stream, cudaGraph_t *pGraph) {
  OPENCUDA_RECORD_LOCAL(cudaStreamEndCapture_ptsz);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  return ::cudaStreamEndCapture(TranslateDefaultStream(stream), pGraph);
}

// ── cudaStreamGetCaptureInfo_ptsz ───────────────────────────────────────────
//
// 出参**原样透传**给基名（基名再原样透传给驱动）：官方在非捕获流上只写
// status，其余出参一个都不写（§9.2.1 第 5 条）→ 中途不得用局部变量中转。
// captureStatus_out=NULL 的显式挡查由基名负责（SA-0035 → 回 1）。
extern "C" cudaError_t cudaStreamGetCaptureInfo_ptsz(cudaStream_t stream, enum cudaStreamCaptureStatus *captureStatus_out, unsigned long long *id_out, cudaGraph_t *graph_out, const cudaGraphNode_t **dependencies_out, const cudaGraphEdgeData **edgeData_out, size_t *numDependencies_out) {
  OPENCUDA_RECORD_LOCAL(cudaStreamGetCaptureInfo_ptsz);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);
  return ::cudaStreamGetCaptureInfo(TranslateDefaultStream(stream), captureStatus_out, id_out,
                                    graph_out, dependencies_out, edgeData_out, numDependencies_out);
}

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是本地路径」而不是「转发给官方」。
// 这个名字不以 `cuda` / `__cuda` 开头 → gen_forwarders.py 不会把它当成
// 「已实现的 CUDA 符号」（与 graph_lifecycle.cc 的钩子同一做法）。
extern "C" unsigned long long opencuda_cudart_graph_a2a_local_count(void) {
  return static_cast<unsigned long long>(::opencuda::cudart::GraphA2aLocalCallCount());
}
