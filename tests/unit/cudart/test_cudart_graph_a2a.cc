// OpenCuda · 单元测试 · libcudart「图族 A2a：薄封装」（14 个符号）
//
// 任务：T-m7-graph-a2a-thin-wrappers · SA-0061
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 与图族 A1（SA-0056）同一验收哲学：**行为完全一致**：
//   * 返回码**逐字相等**（含全部错误路径与「两个参数同时非法」的校验顺序）；
//   * 出参的**写入语义**一致（失败时哪些出参被写/不写 —— §9.2.1 第 5 条）；
//   * 读回与构造一致（ExecGetFlags 的 flags / GetEnabled 的启用态 /
//     GetGraph 的子图内容 / GetEvent 的事件句柄）；
//   * `_ptsz` 的 stream==0 与基名(per-thread) **同码**（逐个实测，无例外）；
//   * SetEnabled(false) 后节点**真被跳过**（memset 节点的可观察性验证）。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 与 test_cudart_graph_lifecycle.cc 同一手法：从**产物**（我们那份）与
// **改名副本**（官方那份）各 dlsym 一份，同一进程里对同一类输入各做一次 →
// 比对返回值与出参。⚠ 为什么必须用改名副本：见 cudart_test_support.h。
// 实测常量全部来自 docs/reports/surface/SA-0061.md 的探针表
// （2026-12-05 · CUDA 13.0 · RTX 4070 Laptop sm_89）。
//
// ⚠ **捕获状态是进程级的**：一次没关掉的捕获会污染后面的所有场景
//   （§9.2.1 第 2 条）。本文件的每个捕获用例都确保捕获被关掉。
//
// ⚠ **两条已知会段错误的路径不进本文件**（§9.2.1 第 3 条）：
//   对**已销毁流**调 3 个 `_ptsz`（Begin/End/GetCaptureInfo）→ 官方与我们
//   都段错误（实测 exit=139 × 3 场景 × 两侧，SA-0061.md §四.1）。证据已留，
//   本文件只测**两侧都不崩**的路径。
//
// ⚠ **DebugDotPrint 只写 $HOME / /tmp，绝不往仓库写文件**（任务书 §六.5）。
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 改名副本 / 产物没准备好 → SKIP（不是失败）；理由同 cudart_test_support.h。
// GPU 单测要拿 /tmp/opencuda-gpu.lock（任务书 §3；由运行侧持有）。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "cublaslt/cublas_test_support.h"  // QueryDynamicSymbol / SymbolBinding（通用 ELF 解析）
#include "cudart/cudart_test_support.h"
#include "test_framework.h"

namespace {

using opencuda::cudart_test::OfficialSymbol;
using opencuda::cudart_test::OwnerPathOf;
using opencuda::cudart_test::ProductSymbol;

// ── 这 14 个符号的函数指针类型（**显式**写，不用 decltype）──────────────────
using StreamBeginCapturePtszFn = cudaError_t (*)(cudaStream_t, enum cudaStreamCaptureMode);
using StreamEndCapturePtszFn = cudaError_t (*)(cudaStream_t, cudaGraph_t*);
using StreamGetCaptureInfoPtszFn = cudaError_t (*)(cudaStream_t, enum cudaStreamCaptureStatus*,
                                                   unsigned long long*, cudaGraph_t*,
                                                   const cudaGraphNode_t**,
                                                   const cudaGraphEdgeData**, size_t*);
using GraphExecGetFlagsFn = cudaError_t (*)(cudaGraphExec_t, unsigned long long*);
using GraphNodeGetEnabledFn = cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, unsigned int*);
using GraphNodeSetEnabledFn = cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, unsigned int);
using GraphConditionalHandleCreateFn =
    cudaError_t (*)(cudaGraphConditionalHandle*, cudaGraph_t, unsigned int, unsigned int);
using GraphDebugDotPrintFn = cudaError_t (*)(cudaGraph_t, const char*, unsigned int);
using GraphAddChildGraphNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                                 const cudaGraphNode_t*, size_t, cudaGraph_t);
using GraphChildGraphNodeGetGraphFn = cudaError_t (*)(cudaGraphNode_t, cudaGraph_t*);
using GraphExecChildGraphNodeSetParamsFn =
    cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, cudaGraph_t);
using GraphAddEventRecordNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                                  const cudaGraphNode_t*, size_t, cudaEvent_t);
using GraphAddEventWaitNodeFn = GraphAddEventRecordNodeFn;  // 参数列表逐字相同
using GraphEventRecordNodeGetEventFn = cudaError_t (*)(cudaGraphNode_t, cudaEvent_t*);

// 基名（`_ptsz` 的对照；SA-0035 已是 T）。
using StreamBeginCaptureFn = cudaError_t (*)(cudaStream_t, enum cudaStreamCaptureMode);
using StreamEndCaptureFn = cudaError_t (*)(cudaStream_t, cudaGraph_t*);
using StreamGetCaptureInfoFn = cudaError_t (*)(cudaStream_t, enum cudaStreamCaptureStatus*,
                                               unsigned long long*, cudaGraph_t*,
                                               const cudaGraphNode_t**,
                                               const cudaGraphEdgeData**, size_t*);

// 夹具（两侧都用同一侧的）。
using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
using StreamSyncFn = cudaError_t (*)(cudaStream_t);
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);
using MemsetFn = cudaError_t (*)(void*, int, size_t);
using MemcpyFn = cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind);
using Memcpy2DAsyncFn = cudaError_t (*)(void*, size_t, const void*, size_t, size_t, size_t,
                                        cudaMemcpyKind, cudaStream_t);
using EventCreateFn = cudaError_t (*)(cudaEvent_t*, unsigned int);
using EventDestroyFn = cudaError_t (*)(cudaEvent_t);
using EventQueryFn = cudaError_t (*)(cudaEvent_t);
using GraphCreateFn = cudaError_t (*)(cudaGraph_t*, unsigned int);
using GraphDestroyFn = cudaError_t (*)(cudaGraph_t);
using GraphAddEmptyNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*,
                                            size_t);
using GraphAddMemsetNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                             const cudaGraphNode_t*, size_t,
                                             const struct cudaMemsetParams*);
using GraphAddDependenciesFn = cudaError_t (*)(cudaGraph_t, const cudaGraphNode_t*,
                                               const cudaGraphNode_t*, const cudaGraphEdgeData*,
                                               size_t);
using GraphInstantiateFn = cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
using GraphExecDestroyFn = cudaError_t (*)(cudaGraphExec_t);
using GraphLaunchFn = cudaError_t (*)(cudaGraphExec_t, cudaStream_t);
using GraphNodeTypeFn = cudaError_t (*)(cudaGraphNode_t, enum cudaGraphNodeType*);
using GraphGetNodesFn = cudaError_t (*)(cudaGraph_t, cudaGraphNode_t*, size_t*);
using SetDeviceFn = cudaError_t (*)(int);
using LocalCountFn = unsigned long long (*)(void);

// 这 14 个符号（产物级检查 + 计数口径）。
const char* const kFourteenSymbols[] = {
    "cudaStreamBeginCapture_ptsz",
    "cudaStreamEndCapture_ptsz",
    "cudaStreamGetCaptureInfo_ptsz",
    "cudaGraphExecGetFlags",
    "cudaGraphNodeGetEnabled",
    "cudaGraphNodeSetEnabled",
    "cudaGraphConditionalHandleCreate",
    "cudaGraphDebugDotPrint",
    "cudaGraphAddChildGraphNode",
    "cudaGraphChildGraphNodeGetGraph",
    "cudaGraphExecChildGraphNodeSetParams",
    "cudaGraphAddEventRecordNode",
    "cudaGraphAddEventWaitNode",
    "cudaGraphEventRecordNodeGetEvent",
};

// 官方实测（2026-12-05，CUDA 13.0 · RTX 4070 Laptop sm_89）的行为常量。
// 完整实测表：docs/reports/surface/SA-0061.md。
constexpr int kSuccess = 0;
constexpr int kInvalidValue = 1;                 // cudaErrorInvalidValue
constexpr int kDeviceUninitialized = 201;        // cudaErrorDeviceUninitialized（驱动 InvalidContext 同值）
constexpr int kIllegalState = 401;               // cudaErrorIllegalState
constexpr int kOperatingSystem = 304;            // cudaErrorOperatingSystem（DebugDotPrint 落盘失败）
constexpr int kNotReady = 600;                   // cudaErrorNotReady（事件未记录）
constexpr int kStreamCaptureUnsupported = 900;   // cudaErrorStreamCaptureUnsupported
constexpr int kStreamCaptureInvalidated = 901;   // cudaErrorStreamCaptureInvalidated
constexpr int kStreamCaptureImplicit = 906;      // cudaErrorStreamCaptureImplicit
constexpr int kGraphExecUpdateFailure = 910;     // cudaErrorGraphExecUpdateFailure

// 流句柄常量（driver_types.h 的宏；cudaStreamDefault 是裸 int 0x00，
// cudaStreamPerThread 已是 cudaStream_t —— 显式 cast，与探针同一手法）。
constexpr cudaStream_t kStreamDefault = static_cast<cudaStream_t>(0);

// ── 「一侧」的完整符号集 ───────────────────────────────────────────────────
struct Side {
  const char* name = "";
  // 14 个目标符号。
  StreamBeginCapturePtszFn stream_begin_capture_ptsz = nullptr;
  StreamEndCapturePtszFn stream_end_capture_ptsz = nullptr;
  StreamGetCaptureInfoPtszFn stream_get_capture_info_ptsz = nullptr;
  GraphExecGetFlagsFn graph_exec_get_flags = nullptr;
  GraphNodeGetEnabledFn graph_node_get_enabled = nullptr;
  GraphNodeSetEnabledFn graph_node_set_enabled = nullptr;
  GraphConditionalHandleCreateFn graph_conditional_handle_create = nullptr;
  GraphDebugDotPrintFn graph_debug_dot_print = nullptr;
  GraphAddChildGraphNodeFn graph_add_child_graph_node = nullptr;
  GraphChildGraphNodeGetGraphFn graph_child_graph_node_get_graph = nullptr;
  GraphExecChildGraphNodeSetParamsFn graph_exec_child_graph_node_set_params = nullptr;
  GraphAddEventRecordNodeFn graph_add_event_record_node = nullptr;
  GraphAddEventWaitNodeFn graph_add_event_wait_node = nullptr;
  GraphEventRecordNodeGetEventFn graph_event_record_node_get_event = nullptr;
  // 基名（对照）。
  StreamBeginCaptureFn stream_begin_capture = nullptr;
  StreamEndCaptureFn stream_end_capture = nullptr;
  StreamGetCaptureInfoFn stream_get_capture_info = nullptr;
  // 夹具。
  StreamCreateFn stream_create = nullptr;
  StreamDestroyFn stream_destroy = nullptr;
  StreamSyncFn stream_sync = nullptr;
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  MemsetFn memset_fn = nullptr;
  MemcpyFn memcpy_fn = nullptr;
  Memcpy2DAsyncFn memcpy2d_async = nullptr;
  EventCreateFn event_create = nullptr;
  EventDestroyFn event_destroy = nullptr;
  EventQueryFn event_query = nullptr;
  GraphCreateFn graph_create = nullptr;
  GraphDestroyFn graph_destroy = nullptr;
  GraphAddEmptyNodeFn graph_add_empty_node = nullptr;
  GraphAddMemsetNodeFn graph_add_memset_node = nullptr;
  GraphAddDependenciesFn graph_add_dependencies = nullptr;
  GraphInstantiateFn graph_instantiate = nullptr;
  GraphExecDestroyFn graph_exec_destroy = nullptr;
  GraphLaunchFn graph_launch = nullptr;
  GraphNodeTypeFn graph_node_get_type = nullptr;
  GraphGetNodesFn graph_get_nodes = nullptr;
  SetDeviceFn set_device = nullptr;
  bool ok = false;
};

#define OC_LOAD_SIDE(side, loader)                                                          \
  side.stream_begin_capture_ptsz = loader<StreamBeginCapturePtszFn>("cudaStreamBeginCapture_ptsz"); \
  side.stream_end_capture_ptsz = loader<StreamEndCapturePtszFn>("cudaStreamEndCapture_ptsz");       \
  side.stream_get_capture_info_ptsz =                                                       \
      loader<StreamGetCaptureInfoPtszFn>("cudaStreamGetCaptureInfo_ptsz");                  \
  side.graph_exec_get_flags = loader<GraphExecGetFlagsFn>("cudaGraphExecGetFlags");         \
  side.graph_node_get_enabled = loader<GraphNodeGetEnabledFn>("cudaGraphNodeGetEnabled");   \
  side.graph_node_set_enabled = loader<GraphNodeSetEnabledFn>("cudaGraphNodeSetEnabled");   \
  side.graph_conditional_handle_create =                                                    \
      loader<GraphConditionalHandleCreateFn>("cudaGraphConditionalHandleCreate");           \
  side.graph_debug_dot_print = loader<GraphDebugDotPrintFn>("cudaGraphDebugDotPrint");      \
  side.graph_add_child_graph_node =                                                         \
      loader<GraphAddChildGraphNodeFn>("cudaGraphAddChildGraphNode");                       \
  side.graph_child_graph_node_get_graph =                                                   \
      loader<GraphChildGraphNodeGetGraphFn>("cudaGraphChildGraphNodeGetGraph");             \
  side.graph_exec_child_graph_node_set_params =                                             \
      loader<GraphExecChildGraphNodeSetParamsFn>("cudaGraphExecChildGraphNodeSetParams");   \
  side.graph_add_event_record_node =                                                        \
      loader<GraphAddEventRecordNodeFn>("cudaGraphAddEventRecordNode");                     \
  side.graph_add_event_wait_node =                                                          \
      loader<GraphAddEventWaitNodeFn>("cudaGraphAddEventWaitNode");                         \
  side.graph_event_record_node_get_event =                                                  \
      loader<GraphEventRecordNodeGetEventFn>("cudaGraphEventRecordNodeGetEvent");           \
  side.stream_begin_capture = loader<StreamBeginCaptureFn>("cudaStreamBeginCapture");       \
  side.stream_end_capture = loader<StreamEndCaptureFn>("cudaStreamEndCapture");             \
  side.stream_get_capture_info = loader<StreamGetCaptureInfoFn>("cudaStreamGetCaptureInfo"); \
  side.stream_create = loader<StreamCreateFn>("cudaStreamCreate");                          \
  side.stream_destroy = loader<StreamDestroyFn>("cudaStreamDestroy");                       \
  side.stream_sync = loader<StreamSyncFn>("cudaStreamSynchronize");                         \
  side.malloc_fn = loader<MallocFn>("cudaMalloc");                                          \
  side.free_fn = loader<FreeFn>("cudaFree");                                                \
  side.memset_fn = loader<MemsetFn>("cudaMemset");                                          \
  side.memcpy_fn = loader<MemcpyFn>("cudaMemcpy");                                          \
  side.memcpy2d_async = loader<Memcpy2DAsyncFn>("cudaMemcpy2DAsync");                       \
  side.event_create = loader<EventCreateFn>("cudaEventCreate");                             \
  side.event_destroy = loader<EventDestroyFn>("cudaEventDestroy");                          \
  side.event_query = loader<EventQueryFn>("cudaEventQuery");                                \
  side.graph_create = loader<GraphCreateFn>("cudaGraphCreate");                             \
  side.graph_destroy = loader<GraphDestroyFn>("cudaGraphDestroy");                          \
  side.graph_add_empty_node = loader<GraphAddEmptyNodeFn>("cudaGraphAddEmptyNode");         \
  side.graph_add_memset_node = loader<GraphAddMemsetNodeFn>("cudaGraphAddMemsetNode");      \
  side.graph_add_dependencies = loader<GraphAddDependenciesFn>("cudaGraphAddDependencies"); \
  side.graph_instantiate = loader<GraphInstantiateFn>("cudaGraphInstantiate");              \
  side.graph_exec_destroy = loader<GraphExecDestroyFn>("cudaGraphExecDestroy");             \
  side.graph_launch = loader<GraphLaunchFn>("cudaGraphLaunch");                             \
  side.graph_node_get_type = loader<GraphNodeTypeFn>("cudaGraphNodeGetType");               \
  side.graph_get_nodes = loader<GraphGetNodesFn>("cudaGraphGetNodes");                      \
  side.set_device = loader<SetDeviceFn>("cudaSetDevice");

Side LoadOfficial() {
  Side s;
  s.name = "官方";
  OC_LOAD_SIDE(s, OfficialSymbol)
  s.ok = s.stream_begin_capture_ptsz && s.stream_end_capture_ptsz &&
         s.stream_get_capture_info_ptsz && s.graph_exec_get_flags && s.graph_node_get_enabled &&
         s.graph_node_set_enabled && s.graph_conditional_handle_create &&
         s.graph_debug_dot_print && s.graph_add_child_graph_node &&
         s.graph_child_graph_node_get_graph && s.graph_exec_child_graph_node_set_params &&
         s.graph_add_event_record_node && s.graph_add_event_wait_node &&
         s.graph_event_record_node_get_event && s.stream_begin_capture && s.stream_end_capture &&
         s.stream_get_capture_info && s.stream_create && s.stream_destroy && s.stream_sync &&
         s.malloc_fn && s.free_fn && s.memset_fn && s.memcpy_fn && s.memcpy2d_async &&
         s.event_create && s.event_destroy && s.event_query && s.graph_create && s.graph_destroy &&
         s.graph_add_empty_node && s.graph_add_memset_node && s.graph_add_dependencies &&
         s.graph_instantiate && s.graph_exec_destroy && s.graph_launch && s.graph_node_get_type &&
         s.graph_get_nodes && s.set_device;
  return s;
}

Side LoadOurs() {
  Side s;
  s.name = "我们";
  OC_LOAD_SIDE(s, ProductSymbol)
  s.ok = s.stream_begin_capture_ptsz && s.stream_end_capture_ptsz &&
         s.stream_get_capture_info_ptsz && s.graph_exec_get_flags && s.graph_node_get_enabled &&
         s.graph_node_set_enabled && s.graph_conditional_handle_create &&
         s.graph_debug_dot_print && s.graph_add_child_graph_node &&
         s.graph_child_graph_node_get_graph && s.graph_exec_child_graph_node_set_params &&
         s.graph_add_event_record_node && s.graph_add_event_wait_node &&
         s.graph_event_record_node_get_event && s.stream_begin_capture && s.stream_end_capture &&
         s.stream_get_capture_info && s.stream_create && s.stream_destroy && s.stream_sync &&
         s.malloc_fn && s.free_fn && s.memset_fn && s.memcpy_fn && s.memcpy2d_async &&
         s.event_create && s.event_destroy && s.event_query && s.graph_create && s.graph_destroy &&
         s.graph_add_empty_node && s.graph_add_memset_node && s.graph_add_dependencies &&
         s.graph_instantiate && s.graph_exec_destroy && s.graph_launch && s.graph_node_get_type &&
         s.graph_get_nodes && s.set_device;
  return s;
}

// 官方 runtime 必须先初始化（建 primary context）→ 驱动 API 才能用。
bool EnsureRuntimeReady() {
  SetDeviceFn set_device = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
  MallocFn malloc_fn = OfficialSymbol<MallocFn>("cudaMalloc");
  FreeFn free_fn = OfficialSymbol<FreeFn>("cudaFree");
  if (set_device == nullptr || malloc_fn == nullptr || free_fn == nullptr) {
    return false;
  }
  if (set_device(0) != cudaSuccess) {
    return false;
  }
  void* probe = nullptr;
  if (malloc_fn(&probe, 16) != cudaSuccess) {
    return false;
  }
  free_fn(probe);
  return true;
}

// 两侧都准备好才跑（产物 / 改名副本）。
bool RequireBothSides(const Side& official, const Side& ours) {
  return official.ok && ours.ok;
}

// 每个行为测试的标准前置（产物 + 改名副本 + runtime 初始化）。
// 返回 nullptr = 两侧就绪；否则 = 应跳过的原因（调用方用 SKIP_TEST 报）。
// ⚠ 不能在本函数里直接 SKIP_TEST：那个宏展开含裸 return，在返回指针的
//   函数里编译失败（实测坑，见 SA-0061.md §九.3）。
const char* SetupBothSides(Side* official, Side* ours) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    return "找不到本项目的产物 libcudart.so.13";
  }
  if (OpenOfficialCopy() == nullptr) {
    return "改名副本未准备";
  }
  if (!EnsureRuntimeReady()) {
    return "官方 runtime 初始化失败";
  }
  *official = LoadOfficial();
  *ours = LoadOurs();
  if (!RequireBothSides(*official, *ours)) {
    return "某一侧符号不全";
  }
  return nullptr;
}

// DOT 文件路径（只写 $HOME，绝不写仓库 —— 任务书 §六.5）。
std::string HomeDotPath(const char* suffix) {
  const char* home = ::getenv("HOME");
  return std::string(home != nullptr ? home : "/tmp") + "/sa0061_ut_" + suffix;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 14 个符号必须是【强定义】（T），不是弱桩（W）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA2a, ProductExportsFourteenStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kFourteenSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// ── 产物**不得**在链接期引用驱动 API（本批 dlsym 的 12 个驱动符号）──────────
TEST(GraphA2a, ProductHasNoLinkTimeDriverDependency) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  const char* const driver_symbols[] = {
      "cuGraphExecGetFlags",
      "cuGraphNodeGetEnabled",
      "cuGraphNodeSetEnabled",
      "cuGraphConditionalHandleCreate",
      "cuGraphDebugDotPrint",
      "cuGraphAddChildGraphNode",
      "cuGraphChildGraphNodeGetGraph",
      "cuGraphExecChildGraphNodeSetParams",
      "cuGraphAddEventRecordNode",
      "cuGraphAddEventWaitNode",
      "cuGraphEventRecordNodeGetEvent",
      "cuCtxGetCurrent",
  };
  for (const char* symbol : driver_symbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 观测钩子：证明走的是本地路径（驱动直通 / 翻译后调 SA-0035 的基名）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA2a, LocalImplementationIsUsed) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  LocalCountFn count = ProductSymbol<LocalCountFn>("opencuda_cudart_graph_a2a_local_count");
  ASSERT_TRUE(count != nullptr);
  LocalCountFn capture_count =
      ProductSymbol<LocalCountFn>("opencuda_cudart_graph_capture_local_count");
  ASSERT_TRUE(capture_count != nullptr);

  // ① 11 个直通入口：各一次调用 +1（用 NULL 入参 —— 回 1，不改任何状态）。
  const unsigned long long before1 = count();
  unsigned long long sentinel_flags = 0;
  unsigned int sentinel_enabled = 0;
  EXPECT_EQ(static_cast<int>(ours.graph_exec_get_flags(nullptr, &sentinel_flags)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.graph_node_get_enabled(nullptr, nullptr, &sentinel_enabled)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.graph_node_set_enabled(nullptr, nullptr, 0)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.graph_conditional_handle_create(nullptr, nullptr, 0, 0)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.graph_debug_dot_print(nullptr, nullptr, 0)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.graph_add_child_graph_node(nullptr, nullptr, nullptr, 0,
                                                              nullptr)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.graph_child_graph_node_get_graph(nullptr, nullptr)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.graph_exec_child_graph_node_set_params(nullptr, nullptr,
                                                                          nullptr)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.graph_add_event_record_node(nullptr, nullptr, nullptr, 0,
                                                               nullptr)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.graph_add_event_wait_node(nullptr, nullptr, nullptr, 0,
                                                             nullptr)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.graph_event_record_node_get_event(nullptr, nullptr)),
            kInvalidValue);
  EXPECT_EQ(count(), before1 + 11);

  // ② 3 个 `_ptsz`：各 +1（本文件计数），且基名入口 +1（SA-0035 计数）。
  //    用**不改状态**的入参：legacy 流不能捕获（900）；非捕获流 End（401，
  //    pGraph 传 NULL —— 基名允许）；status 出参 NULL（基名挡查回 1）。
  const unsigned long long before2 = count();
  const unsigned long long cap_before = capture_count();
  EXPECT_EQ(static_cast<int>(ours.stream_begin_capture_ptsz(cudaStreamLegacy,
                                                             cudaStreamCaptureModeThreadLocal)),
            kStreamCaptureUnsupported);
  EXPECT_EQ(static_cast<int>(ours.stream_end_capture_ptsz(kStreamDefault, nullptr)),
            kIllegalState);
  EXPECT_EQ(static_cast<int>(ours.stream_get_capture_info_ptsz(kStreamDefault, nullptr, nullptr,
                                                                nullptr, nullptr, nullptr,
                                                                nullptr)),
            kInvalidValue);
  EXPECT_EQ(count(), before2 + 3);
  // 基名（SA-0035 的 graph_capture_chain.cc）各被调了一次 → +3。
  EXPECT_EQ(capture_count(), cap_before + 3);
}

// ════════════════════════════════════════════════════════════════════════════
// `_ptsz` 捕获三件套：stream==0 与基名(per-thread) 同码（逐个实测，无例外）
// ════════════════════════════════════════════════════════════════════════════

// BeginCapture：_ptsz(0)==基名(0x2)==0；_ptsz(legacy)==基名(legacy)==900。
TEST(GraphA2a, PtszBeginCaptureStreamZeroMatchesBasePerThread) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    // ① _ptsz(0) → per-thread 捕获成功；用基名(0x2)结束并清理。
    EXPECT_EQ(static_cast<int>(s.stream_begin_capture_ptsz(
                  kStreamDefault, cudaStreamCaptureModeThreadLocal)),
              kSuccess);
    cudaGraph_t g1 = nullptr;
    EXPECT_EQ(static_cast<int>(s.stream_end_capture(cudaStreamPerThread, &g1)), kSuccess);
    if (g1 != nullptr) {
      s.graph_destroy(g1);
    }
    // ② 基名(0x2) → 0（对照）。
    EXPECT_EQ(static_cast<int>(s.stream_begin_capture(cudaStreamPerThread,
                                                      cudaStreamCaptureModeThreadLocal)),
              kSuccess);
    cudaGraph_t g2 = nullptr;
    EXPECT_EQ(static_cast<int>(s.stream_end_capture(cudaStreamPerThread, &g2)), kSuccess);
    if (g2 != nullptr) {
      s.graph_destroy(g2);
    }
    // ③ legacy：_ptsz 与基名都回 900（legacy 原样透传，不能捕获）。
    EXPECT_EQ(static_cast<int>(s.stream_begin_capture_ptsz(
                  cudaStreamLegacy, cudaStreamCaptureModeThreadLocal)),
              kStreamCaptureUnsupported);
    EXPECT_EQ(static_cast<int>(s.stream_begin_capture(cudaStreamLegacy,
                                                      cudaStreamCaptureModeThreadLocal)),
              kStreamCaptureUnsupported);
  }
}

// EndCapture：非捕获流 → 401（两侧同码）；出参写入语义两侧一致。
TEST(GraphA2a, PtszEndCaptureNoCaptureMatchesBase) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    // 每次调用用**独立的哨兵**、调用后立刻检查（避免两次调用互相污染 ——
    // 探针 v1 的教训，SA-0061.md §九.2）。
    cudaGraph_t sentinel_a = reinterpret_cast<cudaGraph_t>(0xDEAD);
    const int rc_a = static_cast<int>(s.stream_end_capture_ptsz(kStreamDefault, &sentinel_a));
    const bool wrote_a = sentinel_a != reinterpret_cast<cudaGraph_t>(0xDEAD);
    cudaGraph_t sentinel_b = reinterpret_cast<cudaGraph_t>(0xDEAD);
    const int rc_b = static_cast<int>(s.stream_end_capture(cudaStreamPerThread, &sentinel_b));
    const bool wrote_b = sentinel_b != reinterpret_cast<cudaGraph_t>(0xDEAD);
    EXPECT_EQ(rc_a, kIllegalState);
    EXPECT_EQ(rc_b, kIllegalState);
    // 失败路径的出参写入语义：两侧必须一致（写或不写都一致）。
    EXPECT_TRUE(wrote_a == wrote_b);
    // 若被写了，两侧写入的值也必须一致（都是驱动/基名的行为）。
    if (wrote_a && wrote_b) {
      EXPECT_TRUE(sentinel_a == sentinel_b);
    }
  }
}

// EndCapture 全链（真流）：Begin(基名) → memcpy → EndCapture_ptsz(真流) →
// Instantiate → Launch → Sync 全 0（真流句柄原样透传，_ptsz 不破坏它）。
TEST(GraphA2a, PtszEndCaptureRealStreamFullChain) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaStream_t st = nullptr;
    ASSERT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);
    void *pa = nullptr, *pb = nullptr;
    ASSERT_EQ(static_cast<int>(s.malloc_fn(&pa, 4096)), kSuccess);
    ASSERT_EQ(static_cast<int>(s.malloc_fn(&pb, 4096)), kSuccess);
    EXPECT_EQ(static_cast<int>(
                  s.stream_begin_capture(st, cudaStreamCaptureModeThreadLocal)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(s.memcpy2d_async(pb, 128, pa, 128, 64, 4,
                                                cudaMemcpyDeviceToDevice, st)),
              kSuccess);
    cudaGraph_t g = nullptr;
    EXPECT_EQ(static_cast<int>(s.stream_end_capture_ptsz(st, &g)), kSuccess);
    EXPECT_TRUE(g != nullptr);
    cudaGraphExec_t exec = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);  // 异步入队后必须 sync（§九.4）
    s.graph_exec_destroy(exec);
    s.graph_destroy(g);
    s.free_fn(pa);
    s.free_fn(pb);
    s.stream_destroy(st);
  }
}

// EndCapture 全链（per-thread）：malloc **在捕获之前**（捕获中的同步操作会
// 作废捕获 —— SA-0056 §九.5 / 探针 v1 的 901 教训）→ 全链 0。
TEST(GraphA2a, PtszEndCapturePerThreadChainClean) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    void *pa = nullptr, *pb = nullptr;
    ASSERT_EQ(static_cast<int>(s.malloc_fn(&pa, 4096)), kSuccess);
    ASSERT_EQ(static_cast<int>(s.malloc_fn(&pb, 4096)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_begin_capture_ptsz(
                  kStreamDefault, cudaStreamCaptureModeThreadLocal)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(s.memcpy2d_async(pb, 128, pa, 128, 64, 4,
                                                cudaMemcpyDeviceToDevice, cudaStreamPerThread)),
              kSuccess);
    cudaGraph_t g = nullptr;
    EXPECT_EQ(static_cast<int>(s.stream_end_capture_ptsz(kStreamDefault, &g)), kSuccess);
    EXPECT_TRUE(g != nullptr);
    cudaGraphExec_t exec = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);
    cudaStream_t st = nullptr;
    ASSERT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    s.graph_exec_destroy(exec);
    s.graph_destroy(g);
    s.free_fn(pa);
    s.free_fn(pb);
    s.stream_destroy(st);
  }
}

// GetCaptureInfo：非捕获流 0/None；真流捕获中 _ptsz(真流)=Active、
// _ptsz(0)=None（0 映射到 per-thread，不是 legacy —— legacy 会给 906）；
// per-thread 捕获中 _ptsz(0)=Active（决定性：0 映射到的就是正在捕获的那条）；
// status 出参 NULL → 1；stream NULL → 1。
TEST(GraphA2a, PtszGetCaptureInfoMatchesBase) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    // ① 非捕获流：两侧同码 0，status=None(0)。
    enum cudaStreamCaptureStatus st1 = cudaStreamCaptureStatusActive;  // 哨兵
    EXPECT_EQ(static_cast<int>(s.stream_get_capture_info_ptsz(
                  kStreamDefault, &st1, nullptr, nullptr, nullptr, nullptr, nullptr)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(st1), 0);
    enum cudaStreamCaptureStatus st2 = cudaStreamCaptureStatusActive;
    EXPECT_EQ(static_cast<int>(s.stream_get_capture_info(
                  cudaStreamPerThread, &st2, nullptr, nullptr, nullptr, nullptr, nullptr)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(st2), 0);

    // ② 真流捕获中。
    cudaStream_t st = nullptr;
    ASSERT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_begin_capture(st, cudaStreamCaptureModeThreadLocal)),
              kSuccess);
    enum cudaStreamCaptureStatus st3 = cudaStreamCaptureStatusNone;
    EXPECT_EQ(static_cast<int>(s.stream_get_capture_info_ptsz(
                  st, &st3, nullptr, nullptr, nullptr, nullptr, nullptr)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(st3), 1);  // Active
    // _ptsz(0) 查的是 per-thread（没在捕获）→ 0/None；若 0 被映射到 legacy
    // 会回 906（Implicit）→ 这里 0 证明映射正确。
    enum cudaStreamCaptureStatus st4 = cudaStreamCaptureStatusActive;
    EXPECT_EQ(static_cast<int>(s.stream_get_capture_info_ptsz(
                  kStreamDefault, &st4, nullptr, nullptr, nullptr, nullptr, nullptr)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(st4), 0);
    // 基名查 legacy → 906（Implicit，实测）。
    enum cudaStreamCaptureStatus st5 = cudaStreamCaptureStatusNone;
    EXPECT_EQ(static_cast<int>(s.stream_get_capture_info(
                  cudaStreamLegacy, &st5, nullptr, nullptr, nullptr, nullptr, nullptr)),
              kStreamCaptureImplicit);
    cudaGraph_t g = nullptr;
    EXPECT_EQ(static_cast<int>(s.stream_end_capture(st, &g)), kSuccess);
    if (g != nullptr) {
      s.graph_destroy(g);
    }
    s.stream_destroy(st);

    // ③ per-thread 捕获中：_ptsz(0) 查到 Active（决定性证据）。
    EXPECT_EQ(static_cast<int>(s.stream_begin_capture_ptsz(
                  kStreamDefault, cudaStreamCaptureModeThreadLocal)),
              kSuccess);
    enum cudaStreamCaptureStatus st6 = cudaStreamCaptureStatusNone;
    EXPECT_EQ(static_cast<int>(s.stream_get_capture_info_ptsz(
                  kStreamDefault, &st6, nullptr, nullptr, nullptr, nullptr, nullptr)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(st6), 1);  // Active —— 0 映射到的就是正在捕获的 per-thread
    cudaGraph_t g2 = nullptr;
    EXPECT_EQ(static_cast<int>(s.stream_end_capture_ptsz(kStreamDefault, &g2)), kSuccess);
    if (g2 != nullptr) {
      s.graph_destroy(g2);
    }

    // ④ 错误路径与 NULL 语义：
    //    status 出参 NULL → 1（基名的显式挡查）；
    //    stream=NULL **合法**（NULL == cudaStreamDefault → 翻译成 per-thread，
    //    查询成功回 0 —— 探针 v1 的「stream_null_rc=1」其实是 stream+status
    //    双 NULL，status 挡查先行 → 1；见 SA-0061.md §四.1/§九.2）；
    //    stream=NULL + status=NULL → 1（status 挡查先行）。
    EXPECT_EQ(static_cast<int>(s.stream_get_capture_info_ptsz(
                  kStreamDefault, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.stream_get_capture_info_ptsz(
                  nullptr, &st1, nullptr, nullptr, nullptr, nullptr, nullptr)),
              kSuccess);  // NULL → per-thread，查询成功
    EXPECT_EQ(static_cast<int>(st1), 0);
    EXPECT_EQ(static_cast<int>(s.stream_get_capture_info_ptsz(
                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr)),
              kInvalidValue);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// ExecGetFlags / Get/SetEnabled
// ════════════════════════════════════════════════════════════════════════════

// ExecGetFlags：读回与构造一致（Instantiate flags=0 → 0；flags=1 → 1）。
TEST(GraphA2a, ExecGetFlagsReadbackMatchesConstruction) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    cudaGraphNode_t n0 = nullptr, n1 = nullptr;
    s.graph_add_empty_node(&n0, g, nullptr, 0);
    s.graph_add_empty_node(&n1, g, nullptr, 0);
    s.graph_add_dependencies(g, &n0, &n1, nullptr, 1);
    cudaGraphExec_t exec0 = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_instantiate(&exec0, g, 0)), kSuccess);
    unsigned long long f0 = 0xDEADBEEFDEADBEEFull;  // 哨兵
    EXPECT_EQ(static_cast<int>(s.graph_exec_get_flags(exec0, &f0)), kSuccess);
    EXPECT_EQ(f0, 0ULL);
    // flags=1（AutoFreeOnLaunch）→ 读回 1（读回与构造一致）。
    cudaGraphExec_t exec1 = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_instantiate(&exec1, g, 1)), kSuccess);
    unsigned long long f1 = 0;
    EXPECT_EQ(static_cast<int>(s.graph_exec_get_flags(exec1, &f1)), kSuccess);
    EXPECT_EQ(f1, 1ULL);
    s.graph_exec_destroy(exec0);
    s.graph_exec_destroy(exec1);
    s.graph_destroy(g);
  }
}

// ExecGetFlags 错误路径：任一 NULL → 1，出参不写（哨兵保持）。
TEST(GraphA2a, ExecGetFlagsErrorPaths) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    s.graph_create(&g, 0);
    cudaGraphExec_t exec = nullptr;
    s.graph_instantiate(&exec, g, 0);
    unsigned long long sentinel = 0xDEADBEEFDEADBEEFull;
    EXPECT_EQ(static_cast<int>(s.graph_exec_get_flags(nullptr, &sentinel)), kInvalidValue);
    EXPECT_TRUE(sentinel == 0xDEADBEEFDEADBEEFull);  // 失败时出参不写
    EXPECT_EQ(static_cast<int>(s.graph_exec_get_flags(exec, nullptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_exec_get_flags(nullptr, nullptr)), kInvalidValue);
    s.graph_exec_destroy(exec);
    s.graph_destroy(g);
  }
}

// SetEnabled/GetEnabled round-trip（memset 节点 —— 文档注明只支持
// kernel/memset/memcpy）：默认启用(1) → 禁用(0) → 启用(1)；
// 不支持的节点类型（空节点）→ 1（文档化行为）。
TEST(GraphA2a, EnabledRoundtripOnMemsetNode) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    void* dst = nullptr;
    ASSERT_EQ(static_cast<int>(s.malloc_fn(&dst, 256)), kSuccess);
    s.memset_fn(dst, 0, 256);
    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    struct cudaMemsetParams p;
    std::memset(&p, 0, sizeof(p));
    p.dst = dst;
    p.value = 0xAB;
    p.elementSize = 1;
    p.width = 256;
    p.height = 1;
    cudaGraphNode_t n = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_memset_node(&n, g, nullptr, 0, &p)), kSuccess);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);
    // 默认启用。
    unsigned int v = 99;
    EXPECT_EQ(static_cast<int>(s.graph_node_get_enabled(exec, n, &v)), kSuccess);
    EXPECT_EQ(static_cast<int>(v), 1);
    // 禁用 → 读回 0。
    EXPECT_EQ(static_cast<int>(s.graph_node_set_enabled(exec, n, 0)), kSuccess);
    v = 99;
    EXPECT_EQ(static_cast<int>(s.graph_node_get_enabled(exec, n, &v)), kSuccess);
    EXPECT_EQ(static_cast<int>(v), 0);
    // 重新启用 → 读回 1。
    EXPECT_EQ(static_cast<int>(s.graph_node_set_enabled(exec, n, 1)), kSuccess);
    v = 99;
    EXPECT_EQ(static_cast<int>(s.graph_node_get_enabled(exec, n, &v)), kSuccess);
    EXPECT_EQ(static_cast<int>(v), 1);
    // 不支持的类型（空节点）→ 1（官方文档：只支持 kernel/memset/memcpy）。
    cudaGraphNode_t empty = nullptr;
    s.graph_add_empty_node(&empty, g, nullptr, 0);
    EXPECT_EQ(static_cast<int>(s.graph_node_set_enabled(exec, empty, 0)), kInvalidValue);
    s.graph_exec_destroy(exec);
    s.graph_destroy(g);
    s.free_fn(dst);
  }
}

// SetEnabled(false) 后 Launch → 节点**真被跳过**（memset 节点的可观察性：
// 禁用态 dst 保持 0；启用态 dst 被写 0xAB）。
TEST(GraphA2a, EnabledDisableSkipsNodeOnLaunch) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    void* dst = nullptr;
    ASSERT_EQ(static_cast<int>(s.malloc_fn(&dst, 256)), kSuccess);
    s.memset_fn(dst, 0, 256);
    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    struct cudaMemsetParams p;
    std::memset(&p, 0, sizeof(p));
    p.dst = dst;
    p.value = 0xAB;
    p.elementSize = 1;
    p.width = 256;
    p.height = 1;
    cudaGraphNode_t n = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_memset_node(&n, g, nullptr, 0, &p)), kSuccess);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);
    cudaStream_t st = nullptr;
    ASSERT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);
    // 禁用 → Launch → Sync → dst[0] 仍是 0（节点被跳过）。
    ASSERT_EQ(static_cast<int>(s.graph_node_set_enabled(exec, n, 0)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    unsigned char byte_disabled = 0xEE;
    ASSERT_EQ(static_cast<int>(s.memcpy_fn(&byte_disabled, dst, 1, cudaMemcpyDeviceToHost)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(byte_disabled), 0x00);
    // 启用 → Launch → Sync → dst[0] == 0xAB（节点执行）。
    ASSERT_EQ(static_cast<int>(s.graph_node_set_enabled(exec, n, 1)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    unsigned char byte_enabled = 0xEE;
    ASSERT_EQ(static_cast<int>(s.memcpy_fn(&byte_enabled, dst, 1, cudaMemcpyDeviceToHost)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(byte_enabled), 0xAB);
    s.graph_exec_destroy(exec);
    s.graph_destroy(g);
    s.free_fn(dst);
    s.stream_destroy(st);
  }
}

// Get/SetEnabled 错误路径：任一 NULL → 1，出参不写（哨兵保持）。
TEST(GraphA2a, EnabledErrorPaths) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    s.graph_create(&g, 0);
    cudaGraphNode_t n0 = nullptr;
    s.graph_add_empty_node(&n0, g, nullptr, 0);
    cudaGraphExec_t exec = nullptr;
    s.graph_instantiate(&exec, g, 0);
    unsigned int sentinel = 0xFEED;
    EXPECT_EQ(static_cast<int>(s.graph_node_set_enabled(nullptr, n0, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_node_set_enabled(exec, nullptr, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_node_get_enabled(nullptr, n0, &sentinel)), kInvalidValue);
    EXPECT_TRUE(sentinel == 0xFEED);  // 失败时出参不写
    EXPECT_EQ(static_cast<int>(s.graph_node_get_enabled(exec, nullptr, &sentinel)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_node_get_enabled(exec, n0, nullptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_node_get_enabled(nullptr, nullptr, nullptr)), kInvalidValue);
    s.graph_exec_destroy(exec);
    s.graph_destroy(g);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 子图节点（AddChildGraphNode / ChildGraphNodeGetGraph /
// ExecChildGraphNodeSetParams）
// ════════════════════════════════════════════════════════════════════════════

// 子图 round-trip：Add=0；GetGraph=0 且**内容是克隆**（句柄 ≠ 原子图 ——
// 官方语义：子图被克隆进节点；内容逐项一致：节点数 2）；类型=Graph(4)；
// 实例化/启动/同步全 0。
TEST(GraphA2a, ChildGraphRoundtrip) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t parent = nullptr, child = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&parent, 0)), kSuccess);
    ASSERT_EQ(static_cast<int>(s.graph_create(&child, 0)), kSuccess);
    // 子图里放内容（2 个空节点 + 边）→ 验证克隆内容。
    cudaGraphNode_t c0 = nullptr, c1 = nullptr;
    s.graph_add_empty_node(&c0, child, nullptr, 0);
    s.graph_add_empty_node(&c1, child, nullptr, 0);
    s.graph_add_dependencies(child, &c0, &c1, nullptr, 1);
    cudaGraphNode_t n = nullptr;
    EXPECT_EQ(static_cast<int>(
                  s.graph_add_child_graph_node(&n, parent, nullptr, 0, child)),
              kSuccess);
    EXPECT_TRUE(n != nullptr);
    cudaGraph_t got = reinterpret_cast<cudaGraph_t>(0xBEEF);  // 哨兵
    EXPECT_EQ(static_cast<int>(s.graph_child_graph_node_get_graph(n, &got)), kSuccess);
    EXPECT_TRUE(got != nullptr);
    // 克隆语义：句柄 ≠ 原子图（实测 got_is_child=0），但内容一致。
    EXPECT_TRUE(got != child);
    size_t got_nodes = 99;
    EXPECT_EQ(static_cast<int>(s.graph_get_nodes(got, nullptr, &got_nodes)), kSuccess);
    EXPECT_EQ(got_nodes, static_cast<size_t>(2));
    // 节点类型 = Graph(4)。
    enum cudaGraphNodeType type = cudaGraphNodeTypeCount;
    EXPECT_EQ(static_cast<int>(s.graph_node_get_type(n, &type)), kSuccess);
    EXPECT_EQ(static_cast<int>(type), 4);
    // 实例化 + 启动（子图执行）。
    cudaGraphExec_t exec = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_instantiate(&exec, parent, 0)), kSuccess);
    cudaStream_t st = nullptr;
    ASSERT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    s.graph_exec_destroy(exec);
    s.graph_destroy(parent);
    s.graph_destroy(child);
    s.stream_destroy(st);
  }
}

// 子图错误路径：全部 NULL 组合 → 1；GetGraph 作用于非子图节点（空节点）→ 1；
// 失败时出参不写（哨兵保持）。
TEST(GraphA2a, ChildGraphErrorPaths) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t parent = nullptr, child = nullptr;
    s.graph_create(&parent, 0);
    s.graph_create(&child, 0);
    cudaGraphNode_t n = nullptr;
    s.graph_add_child_graph_node(&n, parent, nullptr, 0, child);
    // AddChildGraphNode：出参/父图/子图 任一 NULL → 1；全 NULL → 1。
    EXPECT_EQ(static_cast<int>(
                  s.graph_add_child_graph_node(nullptr, parent, nullptr, 0, child)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  s.graph_add_child_graph_node(&n, nullptr, nullptr, 0, child)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  s.graph_add_child_graph_node(&n, parent, nullptr, 0, nullptr)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  s.graph_add_child_graph_node(nullptr, nullptr, nullptr, 0, nullptr)),
              kInvalidValue);
    // GetGraph：node/out 任一 NULL → 1；全 NULL → 1；哨兵保持。
    cudaGraph_t sentinel = reinterpret_cast<cudaGraph_t>(0xBEEF);
    EXPECT_EQ(static_cast<int>(s.graph_child_graph_node_get_graph(nullptr, &sentinel)),
              kInvalidValue);
    EXPECT_TRUE(sentinel == reinterpret_cast<cudaGraph_t>(0xBEEF));
    EXPECT_EQ(static_cast<int>(s.graph_child_graph_node_get_graph(n, nullptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  s.graph_child_graph_node_get_graph(nullptr, nullptr)),
              kInvalidValue);
    // 作用于非子图节点（空节点）→ 1。
    cudaGraphNode_t empty = nullptr;
    s.graph_add_empty_node(&empty, parent, nullptr, 0);
    cudaGraph_t got_empty = reinterpret_cast<cudaGraph_t>(0xBEEF);
    EXPECT_EQ(static_cast<int>(s.graph_child_graph_node_get_graph(empty, &got_empty)),
              kInvalidValue);
    EXPECT_TRUE(got_empty == reinterpret_cast<cudaGraph_t>(0xBEEF));
    s.graph_destroy(parent);
    s.graph_destroy(child);
  }
}

// ExecChildGraphNodeSetParams：拓扑一致（1 空节点 ↔ 1 空节点）→ 0，
// Launch/Sync 正常；拓扑不一致（2 节点+边 / 空图）→ 910
// （GraphExecUpdateFailure —— 文档：拓扑与插入顺序必须一致）；
// NULL 组合 → 1；非子图节点 → 1。
TEST(GraphA2a, ChildGraphExecSetParams) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t parent = nullptr, child1 = nullptr;
    s.graph_create(&parent, 0);
    s.graph_create(&child1, 0);
    cudaGraphNode_t c0 = nullptr;
    s.graph_add_empty_node(&c0, child1, nullptr, 0);  // 1 个节点
    cudaGraphNode_t n = nullptr;
    s.graph_add_child_graph_node(&n, parent, nullptr, 0, child1);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_instantiate(&exec, parent, 0)), kSuccess);
    // 拓扑一致 → 0。
    cudaGraph_t child2 = nullptr;
    s.graph_create(&child2, 0);
    cudaGraphNode_t c2 = nullptr;
    s.graph_add_empty_node(&c2, child2, nullptr, 0);
    EXPECT_EQ(static_cast<int>(
                  s.graph_exec_child_graph_node_set_params(exec, n, child2)),
              kSuccess);
    cudaStream_t st = nullptr;
    ASSERT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    // 拓扑不一致（2 节点 + 边）→ 910。
    cudaGraph_t child3 = nullptr;
    s.graph_create(&child3, 0);
    cudaGraphNode_t c3a = nullptr, c3b = nullptr;
    s.graph_add_empty_node(&c3a, child3, nullptr, 0);
    s.graph_add_empty_node(&c3b, child3, nullptr, 0);
    s.graph_add_dependencies(child3, &c3a, &c3b, nullptr, 1);
    EXPECT_EQ(static_cast<int>(
                  s.graph_exec_child_graph_node_set_params(exec, n, child3)),
              kGraphExecUpdateFailure);
    // 空图（0 节点 vs 1 节点）→ 910。
    cudaGraph_t child4 = nullptr;
    s.graph_create(&child4, 0);
    EXPECT_EQ(static_cast<int>(
                  s.graph_exec_child_graph_node_set_params(exec, n, child4)),
              kGraphExecUpdateFailure);
    // NULL 组合 → 1。
    EXPECT_EQ(static_cast<int>(
                  s.graph_exec_child_graph_node_set_params(nullptr, n, child2)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  s.graph_exec_child_graph_node_set_params(exec, nullptr, child2)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  s.graph_exec_child_graph_node_set_params(exec, n, nullptr)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  s.graph_exec_child_graph_node_set_params(nullptr, nullptr, nullptr)),
              kInvalidValue);
    // 非子图节点（空节点）→ 1。
    cudaGraphNode_t empty = nullptr;
    s.graph_add_empty_node(&empty, parent, nullptr, 0);
    EXPECT_EQ(static_cast<int>(
                  s.graph_exec_child_graph_node_set_params(exec, empty, child2)),
              kInvalidValue);
    s.graph_exec_destroy(exec);
    s.graph_destroy(parent);
    s.graph_destroy(child1);
    s.graph_destroy(child2);
    s.graph_destroy(child3);
    s.graph_destroy(child4);
    s.stream_destroy(st);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 事件节点（AddEventRecordNode / AddEventWaitNode / EventRecordNodeGetEvent）
// ════════════════════════════════════════════════════════════════════════════

// 事件节点 round-trip：Add rec/wait = 0；GetEvent = 0 且**读回的就是传入的
// event 句柄**；类型 EventRecord=7 / WaitEvent=6；全链
// Instantiate → Launch → Sync → EventQuery=0（事件真被记录）。
TEST(GraphA2a, EventNodeRoundtripAndFullChain) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaEvent_t ev = nullptr;
    ASSERT_EQ(static_cast<int>(s.event_create(&ev, 0)), kSuccess);
    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    cudaGraphNode_t n_rec = nullptr, n_wait = nullptr;
    EXPECT_EQ(static_cast<int>(
                  s.graph_add_event_record_node(&n_rec, g, nullptr, 0, ev)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(
                  s.graph_add_event_wait_node(&n_wait, g, nullptr, 0, ev)),
              kSuccess);
    cudaEvent_t got = reinterpret_cast<cudaEvent_t>(0xBEEF);  // 哨兵
    EXPECT_EQ(static_cast<int>(s.graph_event_record_node_get_event(n_rec, &got)), kSuccess);
    EXPECT_TRUE(got == ev);  // 读回与构造一致（就是传入的句柄）
    enum cudaGraphNodeType t_rec = cudaGraphNodeTypeCount, t_wait = cudaGraphNodeTypeCount;
    EXPECT_EQ(static_cast<int>(s.graph_node_get_type(n_rec, &t_rec)), kSuccess);
    EXPECT_EQ(static_cast<int>(t_rec), 7);  // EventRecord
    EXPECT_EQ(static_cast<int>(s.graph_node_get_type(n_wait, &t_wait)), kSuccess);
    EXPECT_EQ(static_cast<int>(t_wait), 6);  // WaitEvent
    // 全链：实例化 → 启动 → 同步 → 事件已记录（Query=0）。
    cudaGraphExec_t exec = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);
    cudaStream_t st = nullptr;
    ASSERT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.event_query(ev)), kSuccess);
    s.graph_exec_destroy(exec);
    s.graph_destroy(g);
    s.event_destroy(ev);
    s.stream_destroy(st);
  }
}

// 事件节点错误路径：Add 的出参/图/event 任一 NULL → 1（**event=NULL 也回 1，
// 不是 400**）；GetEvent 的 node/out 任一 NULL → 1；作用于非事件节点 → 1；
// 失败时出参不写（哨兵保持）。
TEST(GraphA2a, EventNodeErrorPaths) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaEvent_t ev = nullptr;
    ASSERT_EQ(static_cast<int>(s.event_create(&ev, 0)), kSuccess);
    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    cudaGraphNode_t n_rec = nullptr;
    s.graph_add_event_record_node(&n_rec, g, nullptr, 0, ev);
    // AddEventRecordNode 矩阵。
    EXPECT_EQ(static_cast<int>(
                  s.graph_add_event_record_node(nullptr, g, nullptr, 0, ev)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  s.graph_add_event_record_node(&n_rec, nullptr, nullptr, 0, ev)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  s.graph_add_event_record_node(&n_rec, g, nullptr, 0, nullptr)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  s.graph_add_event_record_node(nullptr, nullptr, nullptr, 0, nullptr)),
              kInvalidValue);
    // AddEventWaitNode 同矩阵。
    EXPECT_EQ(static_cast<int>(
                  s.graph_add_event_wait_node(nullptr, g, nullptr, 0, ev)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  s.graph_add_event_wait_node(&n_rec, nullptr, nullptr, 0, ev)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  s.graph_add_event_wait_node(&n_rec, g, nullptr, 0, nullptr)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  s.graph_add_event_wait_node(nullptr, nullptr, nullptr, 0, nullptr)),
              kInvalidValue);
    // GetEvent 矩阵（含哨兵）。
    cudaEvent_t sentinel = reinterpret_cast<cudaEvent_t>(0xBEEF);
    EXPECT_EQ(static_cast<int>(s.graph_event_record_node_get_event(nullptr, &sentinel)),
              kInvalidValue);
    EXPECT_TRUE(sentinel == reinterpret_cast<cudaEvent_t>(0xBEEF));
    EXPECT_EQ(static_cast<int>(s.graph_event_record_node_get_event(n_rec, nullptr)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  s.graph_event_record_node_get_event(nullptr, nullptr)),
              kInvalidValue);
    // 非事件节点（空节点）→ 1。
    cudaGraphNode_t empty = nullptr;
    s.graph_add_empty_node(&empty, g, nullptr, 0);
    cudaEvent_t got_empty = reinterpret_cast<cudaEvent_t>(0xBEEF);
    EXPECT_EQ(static_cast<int>(s.graph_event_record_node_get_event(empty, &got_empty)),
              kInvalidValue);
    EXPECT_TRUE(got_empty == reinterpret_cast<cudaEvent_t>(0xBEEF));
    s.graph_destroy(g);
    s.event_destroy(ev);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// DebugDotPrint（⚠ 只写 $HOME，绝不往仓库写文件）
// ════════════════════════════════════════════════════════════════════════════

// 成功路径：rc=0，文件真被写出（$HOME 下），内容是 DOT（"digraph" 开头）；
// verbose / bit15 flag → 0。用完即删。
TEST(GraphA2a, DebugDotPrintWritesDotFile) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    cudaGraphNode_t n0 = nullptr, n1 = nullptr;
    s.graph_add_empty_node(&n0, g, nullptr, 0);
    s.graph_add_empty_node(&n1, g, nullptr, 0);
    s.graph_add_dependencies(g, &n0, &n1, nullptr, 1);
    const std::string path = HomeDotPath(side == 0 ? "official.dot" : "ours.dot");
    std::remove(path.c_str());  // 清掉可能的残留
    EXPECT_EQ(static_cast<int>(s.graph_debug_dot_print(g, path.c_str(), 0)), kSuccess);
    FILE* f = std::fopen(path.c_str(), "rb");
    EXPECT_TRUE(f != nullptr);  // 文件真被写出
    if (f != nullptr) {
      char head[16] = {0};
      const size_t rd = std::fread(head, 1, sizeof(head) - 1, f);
      head[rd] = '\0';
      std::fclose(f);
      // DOT 文件以 "digraph" 开头（实测 head="digraph dot {"）。
      EXPECT_STR_EQ(std::string(head, 7), std::string("digraph"));
    }
    EXPECT_EQ(static_cast<int>(s.graph_debug_dot_print(g, path.c_str(), 1u << 0)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_debug_dot_print(g, path.c_str(), 1u << 15)), kSuccess);
    std::remove(path.c_str());  // 不残留
    s.graph_destroy(g);
  }
}

// 错误路径：graph/path 任一 NULL → 1；目录不存在 / 空字符串 → 304
// （cudaErrorOperatingSystem，与官方头文件文档一致）；path 是已存在目录 → 0
// （官方 quirk：不报错也不写，实测钉死）；非法 flag 位（1<<20）→ 0（忽略）。
TEST(GraphA2a, DebugDotPrintErrorPaths) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    s.graph_create(&g, 0);
    EXPECT_EQ(static_cast<int>(s.graph_debug_dot_print(nullptr, "/tmp/x.dot", 0)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_debug_dot_print(g, nullptr, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_debug_dot_print(nullptr, nullptr, 0)), kInvalidValue);
    // 目录不存在 → 304。
    EXPECT_EQ(static_cast<int>(
                  s.graph_debug_dot_print(g, "/nonexistent_dir_sa0061_ut/out.dot", 0)),
              kOperatingSystem);
    // 空字符串路径 → 304。
    EXPECT_EQ(static_cast<int>(s.graph_debug_dot_print(g, "", 0)), kOperatingSystem);
    // path 是已存在目录（$HOME）→ 0（官方 quirk，实测；不报错也不写）。
    const std::string home = HomeDotPath("");
    EXPECT_EQ(static_cast<int>(s.graph_debug_dot_print(g, home.c_str(), 0)), kSuccess);
    // 非法 flag 位 → 0（忽略）。
    const std::string path = HomeDotPath(side == 0 ? "official_err.dot" : "ours_err.dot");
    EXPECT_EQ(static_cast<int>(s.graph_debug_dot_print(g, path.c_str(), 1u << 20)), kSuccess);
    std::remove(path.c_str());
    s.graph_destroy(g);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// ConditionalHandleCreate
// ════════════════════════════════════════════════════════════════════════════

// 成功路径：rc=0，句柄非零且互不相同；flags=CondAssignDefault(1) 也成功。
TEST(GraphA2a, ConditionalHandleCreateOk) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    cudaGraphConditionalHandle h1 = 0xBEEF, h2 = 0xBEEF;
    EXPECT_EQ(static_cast<int>(s.graph_conditional_handle_create(&h1, g, 0, 0)), kSuccess);
    EXPECT_TRUE(h1 != 0);
    EXPECT_EQ(static_cast<int>(
                  s.graph_conditional_handle_create(&h2, g, 1, 1)),  // defaultLaunchValue=1, flags=CondAssignDefault
              kSuccess);
    EXPECT_TRUE(h2 != 0);
    EXPECT_TRUE(h1 != h2);
    s.graph_destroy(g);
  }
}

// 错误路径：出参/图 任一 NULL → 1；flags 非法位（99 / 1<<20）→ 1；
// defaultLaunchValue 任意值（999）→ 0（不是校验对象）。
TEST(GraphA2a, ConditionalHandleCreateErrorPaths) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    cudaGraphConditionalHandle h = 0;
    EXPECT_EQ(static_cast<int>(s.graph_conditional_handle_create(nullptr, g, 0, 0)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_conditional_handle_create(&h, nullptr, 0, 0)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_conditional_handle_create(nullptr, nullptr, 0, 0)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_conditional_handle_create(&h, g, 0, 99)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_conditional_handle_create(&h, g, 0, 1u << 20)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_conditional_handle_create(&h, g, 999, 0)), kSuccess);
    s.graph_destroy(g);
  }
}
