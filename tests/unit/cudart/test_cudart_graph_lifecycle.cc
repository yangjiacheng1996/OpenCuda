// OpenCuda · 单元测试 · libcudart「图族 A1：生命周期 + 捕获入图 + 最简节点与拓扑」（25 个符号）
//
// 任务：T-m7-graph-a1-lifecycle · SA-0056
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 这一族**没有数值**（不搬字节、不算浮点）→ 验收判据是**行为完全一致**：
//   * 返回码**逐字相等**（含全部错误路径与「两个参数同时非法」的校验顺序）；
//   * 出参的**写入语义**一致（哪些出参被写、哪些保持原值 —— §9.2.1 第 5 条）；
//   * 拓扑**读回一致**（GetEdges / GetRootNodes / GetDependencies /
//     GetDependentNodes 与构造逐项对得上）；
//   * 捕获链的**节点数 + 节点类型序列**一致。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 与 test_cudart_graph_capture_chain.cc 同一手法：从**产物**（我们那份）与
// **改名副本**（官方那份）各 dlsym 一份，同一进程里对同一类输入各做一次 →
// 比对返回值与出参。⚠ 为什么必须用改名副本：见 cudart_test_support.h。
//
// ⚠ **捕获状态是进程级的**：一次没关掉的捕获会污染后面的所有场景。本文件的
//   每个捕获用例都确保捕获被关掉（EndCapture 之后流不再处于捕获态 —— 实测
//   update_deps 场景里 EndCapture 回 901 后流即退出捕获，见 SA-0056.md）。
//
// ⚠ **两条已知会段错误的路径不进本文件**（§9.2.1 第 3 条：官方段错误的路径
//   不进差分/单测 —— 崩的是整个测试进程）：
//   ① 对**已销毁节点**再 DestroyNode → 官方与我们都段错误（实测 exit=139，
//      SA-0056.md 场景 D-crash）；
//   ② 其余崩溃路径在 SA-0056.md 里逐个列出。
//   本文件只测**两侧都不崩**的路径（崩的那条在 SA-0056.md 里记了实测证据）。
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 改名副本 / 产物没准备好 → SKIP（不是失败）；理由同 cudart_test_support.h。
// GPU 单测要拿 /tmp/opencuda-gpu.lock（任务书 §3）。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "cublaslt/cublas_test_support.h"  // QueryDynamicSymbol / SymbolBinding（通用 ELF 解析）
#include "cudart/cudart_test_support.h"
#include "test_framework.h"

namespace {

using opencuda::cudart_test::OfficialSymbol;
using opencuda::cudart_test::OwnerPathOf;
using opencuda::cudart_test::ProductSymbol;

// ── 这 25 个符号的函数指针类型（**显式**写，不用 decltype）──────────────────
using GraphCreateFn = cudaError_t (*)(cudaGraph_t*, unsigned int);
using GraphInstantiateFn = cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
using GraphInstantiateWithParamsFn = cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t,
                                                     cudaGraphInstantiateParams*);
using GraphLaunchPtszFn = cudaError_t (*)(cudaGraphExec_t, cudaStream_t);
using GraphUploadFn = cudaError_t (*)(cudaGraphExec_t, cudaStream_t);
using GraphUploadPtszFn = cudaError_t (*)(cudaGraphExec_t, cudaStream_t);
using GraphExecDestroyFn = cudaError_t (*)(cudaGraphExec_t);
using GraphCloneFn = cudaError_t (*)(cudaGraph_t*, cudaGraph_t);
using BeginCaptureToGraphFn = cudaError_t (*)(cudaStream_t, cudaGraph_t, const cudaGraphNode_t*,
                                              const cudaGraphEdgeData*, size_t,
                                              enum cudaStreamCaptureMode);
using BeginCaptureToGraphPtszFn = BeginCaptureToGraphFn;
using UpdateCaptureDependenciesFn = cudaError_t (*)(cudaStream_t, cudaGraphNode_t*,
                                                    const cudaGraphEdgeData*, size_t, unsigned int);
using UpdateCaptureDependenciesPtszFn = UpdateCaptureDependenciesFn;
using EventRecordWithFlagsPtszFn = cudaError_t (*)(cudaEvent_t, cudaStream_t, unsigned int);
using GraphAddEmptyNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*,
                                            size_t);
using GraphAddNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*,
                                       const cudaGraphEdgeData*, size_t,
                                       struct cudaGraphNodeParams*);
using GraphDestroyNodeFn = cudaError_t (*)(cudaGraphNode_t);
using GraphNodeTypeFn = cudaError_t (*)(cudaGraphNode_t, enum cudaGraphNodeType*);
using GraphNodeGetDependenciesFn = cudaError_t (*)(cudaGraphNode_t, cudaGraphNode_t*,
                                                   cudaGraphEdgeData*, size_t*);
using GraphNodeGetDependentNodesFn = cudaError_t (*)(cudaGraphNode_t, cudaGraphNode_t*,
                                                     cudaGraphEdgeData*, size_t*);
using GraphAddDependenciesFn = cudaError_t (*)(cudaGraph_t, const cudaGraphNode_t*,
                                               const cudaGraphNode_t*, const cudaGraphEdgeData*,
                                               size_t);
using GraphRemoveDependenciesFn = GraphAddDependenciesFn;
using GraphGetEdgesFn = cudaError_t (*)(cudaGraph_t, cudaGraphNode_t*, cudaGraphNode_t*,
                                        cudaGraphEdgeData*, size_t*);
using GraphGetRootNodesFn = cudaError_t (*)(cudaGraph_t, cudaGraphNode_t*, size_t*);
using GraphNodeFindInCloneFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraphNode_t, cudaGraph_t);

// 夹具（两侧都用同一侧的）。
using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
using StreamSyncFn = cudaError_t (*)(cudaStream_t);
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);
using MemsetFn = cudaError_t (*)(void*, int, size_t);
using Memcpy2DAsyncFn = cudaError_t (*)(void*, size_t, const void*, size_t, size_t, size_t,
                                         cudaMemcpyKind, cudaStream_t);
using EventCreateFn = cudaError_t (*)(cudaEvent_t*, unsigned int);
using EventDestroyFn = cudaError_t (*)(cudaEvent_t);
using GraphGetNodesFn = cudaError_t (*)(cudaGraph_t, cudaGraphNode_t*, size_t*);
using GraphDestroyFn = cudaError_t (*)(cudaGraph_t);
using GraphInstantiateWithFlagsFn = cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
using GraphLaunchFn = cudaError_t (*)(cudaGraphExec_t, cudaStream_t);
using StreamEndCaptureFn = cudaError_t (*)(cudaStream_t, cudaGraph_t*);
using SetDeviceFn = cudaError_t (*)(int);
using LocalCountFn = unsigned long long (*)(void);

// 这 25 个符号（产物级检查 + 计数口径）。
const char* const kTwentyFiveSymbols[] = {
    "cudaGraphCreate",
    "cudaGraphInstantiate",
    "cudaGraphInstantiateWithParams",
    "cudaGraphInstantiateWithParams_ptsz",
    "cudaGraphLaunch_ptsz",
    "cudaGraphUpload",
    "cudaGraphUpload_ptsz",
    "cudaGraphExecDestroy",
    "cudaGraphClone",
    "cudaStreamBeginCaptureToGraph",
    "cudaStreamBeginCaptureToGraph_ptsz",
    "cudaStreamUpdateCaptureDependencies",
    "cudaStreamUpdateCaptureDependencies_ptsz",
    "cudaEventRecordWithFlags_ptsz",
    "cudaGraphAddEmptyNode",
    "cudaGraphAddNode",
    "cudaGraphDestroyNode",
    "cudaGraphNodeGetType",
    "cudaGraphNodeGetDependencies",
    "cudaGraphNodeGetDependentNodes",
    "cudaGraphAddDependencies",
    "cudaGraphRemoveDependencies",
    "cudaGraphGetEdges",
    "cudaGraphGetRootNodes",
    "cudaGraphNodeFindInClone",
};

// 官方实测（2026-12-05，CUDA 13.0 · RTX 4070 Laptop sm_89）的行为常量。
// 完整实测表：docs/reports/surface/SA-0056.md。
constexpr int kSuccess = 0;
constexpr int kInvalidValue = 1;              // cudaErrorInvalidValue
constexpr int kInvalidResourceHandle = 400;   // cudaErrorInvalidResourceHandle
constexpr int kIllegalState = 401;            // cudaErrorIllegalState
constexpr int kStreamCaptureUnsupported = 900;  // cudaErrorStreamCaptureUnsupported
constexpr int kStreamCaptureInvalidated = 901;  // cudaErrorStreamCaptureInvalidated

// ── 「一侧」的完整符号集 ───────────────────────────────────────────────────
struct Side {
  const char* name = "";
  // 25 个目标符号。
  GraphCreateFn graph_create = nullptr;
  GraphInstantiateFn graph_instantiate = nullptr;
  GraphInstantiateWithParamsFn graph_instantiate_with_params = nullptr;
  GraphInstantiateWithParamsFn graph_instantiate_with_params_ptsz = nullptr;
  GraphLaunchPtszFn graph_launch_ptsz = nullptr;
  GraphUploadFn graph_upload = nullptr;
  GraphUploadPtszFn graph_upload_ptsz = nullptr;
  GraphExecDestroyFn graph_exec_destroy = nullptr;
  GraphCloneFn graph_clone = nullptr;
  BeginCaptureToGraphFn stream_begin_capture_to_graph = nullptr;
  BeginCaptureToGraphPtszFn stream_begin_capture_to_graph_ptsz = nullptr;
  UpdateCaptureDependenciesFn stream_update_capture_dependencies = nullptr;
  UpdateCaptureDependenciesPtszFn stream_update_capture_dependencies_ptsz = nullptr;
  EventRecordWithFlagsPtszFn event_record_with_flags_ptsz = nullptr;
  GraphAddEmptyNodeFn graph_add_empty_node = nullptr;
  GraphAddNodeFn graph_add_node = nullptr;
  GraphDestroyNodeFn graph_destroy_node = nullptr;
  GraphNodeTypeFn graph_node_get_type = nullptr;
  GraphNodeGetDependenciesFn graph_node_get_dependencies = nullptr;
  GraphNodeGetDependentNodesFn graph_node_get_dependent_nodes = nullptr;
  GraphAddDependenciesFn graph_add_dependencies = nullptr;
  GraphRemoveDependenciesFn graph_remove_dependencies = nullptr;
  GraphGetEdgesFn graph_get_edges = nullptr;
  GraphGetRootNodesFn graph_get_root_nodes = nullptr;
  GraphNodeFindInCloneFn graph_node_find_in_clone = nullptr;
  // 夹具。
  StreamCreateFn stream_create = nullptr;
  StreamDestroyFn stream_destroy = nullptr;
  StreamSyncFn stream_sync = nullptr;
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  MemsetFn memset_fn = nullptr;
  Memcpy2DAsyncFn memcpy2d_async = nullptr;
  EventCreateFn event_create = nullptr;
  EventDestroyFn event_destroy = nullptr;
  GraphGetNodesFn graph_get_nodes = nullptr;
  GraphDestroyFn graph_destroy = nullptr;
  GraphInstantiateWithFlagsFn graph_instantiate_with_flags = nullptr;
  GraphLaunchFn graph_launch = nullptr;
  StreamEndCaptureFn stream_end_capture = nullptr;
  bool ok = false;
};

#define OC_LOAD_SIDE(side, loader)                                                      \
  side.graph_create = loader<GraphCreateFn>("cudaGraphCreate");                         \
  side.graph_instantiate = loader<GraphInstantiateFn>("cudaGraphInstantiate");          \
  side.graph_instantiate_with_params =                                                  \
      loader<GraphInstantiateWithParamsFn>("cudaGraphInstantiateWithParams");           \
  side.graph_instantiate_with_params_ptsz =                                             \
      loader<GraphInstantiateWithParamsFn>("cudaGraphInstantiateWithParams_ptsz");      \
  side.graph_launch_ptsz = loader<GraphLaunchPtszFn>("cudaGraphLaunch_ptsz");           \
  side.graph_upload = loader<GraphUploadFn>("cudaGraphUpload");                         \
  side.graph_upload_ptsz = loader<GraphUploadPtszFn>("cudaGraphUpload_ptsz");           \
  side.graph_exec_destroy = loader<GraphExecDestroyFn>("cudaGraphExecDestroy");         \
  side.graph_clone = loader<GraphCloneFn>("cudaGraphClone");                            \
  side.stream_begin_capture_to_graph =                                                  \
      loader<BeginCaptureToGraphFn>("cudaStreamBeginCaptureToGraph");                   \
  side.stream_begin_capture_to_graph_ptsz =                                             \
      loader<BeginCaptureToGraphPtszFn>("cudaStreamBeginCaptureToGraph_ptsz");          \
  side.stream_update_capture_dependencies =                                             \
      loader<UpdateCaptureDependenciesFn>("cudaStreamUpdateCaptureDependencies");       \
  side.stream_update_capture_dependencies_ptsz =                                        \
      loader<UpdateCaptureDependenciesPtszFn>("cudaStreamUpdateCaptureDependencies_ptsz"); \
  side.event_record_with_flags_ptsz =                                                   \
      loader<EventRecordWithFlagsPtszFn>("cudaEventRecordWithFlags_ptsz");              \
  side.graph_add_empty_node = loader<GraphAddEmptyNodeFn>("cudaGraphAddEmptyNode");     \
  side.graph_add_node = loader<GraphAddNodeFn>("cudaGraphAddNode");                     \
  side.graph_destroy_node = loader<GraphDestroyNodeFn>("cudaGraphDestroyNode");         \
  side.graph_node_get_type = loader<GraphNodeTypeFn>("cudaGraphNodeGetType");           \
  side.graph_node_get_dependencies =                                                    \
      loader<GraphNodeGetDependenciesFn>("cudaGraphNodeGetDependencies");               \
  side.graph_node_get_dependent_nodes =                                                 \
      loader<GraphNodeGetDependentNodesFn>("cudaGraphNodeGetDependentNodes");           \
  side.graph_add_dependencies = loader<GraphAddDependenciesFn>("cudaGraphAddDependencies"); \
  side.graph_remove_dependencies =                                                      \
      loader<GraphRemoveDependenciesFn>("cudaGraphRemoveDependencies");                 \
  side.graph_get_edges = loader<GraphGetEdgesFn>("cudaGraphGetEdges");                  \
  side.graph_get_root_nodes = loader<GraphGetRootNodesFn>("cudaGraphGetRootNodes");     \
  side.graph_node_find_in_clone = loader<GraphNodeFindInCloneFn>("cudaGraphNodeFindInClone"); \
  side.stream_create = loader<StreamCreateFn>("cudaStreamCreate");                      \
  side.stream_destroy = loader<StreamDestroyFn>("cudaStreamDestroy");                   \
  side.stream_sync = loader<StreamSyncFn>("cudaStreamSynchronize");                     \
  side.malloc_fn = loader<MallocFn>("cudaMalloc");                                      \
  side.free_fn = loader<FreeFn>("cudaFree");                                            \
  side.memset_fn = loader<MemsetFn>("cudaMemset");                                      \
  side.memcpy2d_async = loader<Memcpy2DAsyncFn>("cudaMemcpy2DAsync");                   \
  side.event_create = loader<EventCreateFn>("cudaEventCreate");                         \
  side.event_destroy = loader<EventDestroyFn>("cudaEventDestroy");                      \
  side.graph_get_nodes = loader<GraphGetNodesFn>("cudaGraphGetNodes");                  \
  side.graph_destroy = loader<GraphDestroyFn>("cudaGraphDestroy");                      \
  side.graph_instantiate_with_flags =                                                   \
      loader<GraphInstantiateWithFlagsFn>("cudaGraphInstantiateWithFlags");             \
  side.graph_launch = loader<GraphLaunchFn>("cudaGraphLaunch");                         \
  side.stream_end_capture = loader<StreamEndCaptureFn>("cudaStreamEndCapture");

Side LoadOfficial() {
  Side s;
  s.name = "官方";
  OC_LOAD_SIDE(s, OfficialSymbol)
  s.ok = s.graph_create && s.graph_instantiate && s.graph_instantiate_with_params &&
         s.graph_instantiate_with_params_ptsz && s.graph_launch_ptsz && s.graph_upload &&
         s.graph_upload_ptsz && s.graph_exec_destroy && s.graph_clone &&
         s.stream_begin_capture_to_graph && s.stream_begin_capture_to_graph_ptsz &&
         s.stream_update_capture_dependencies && s.stream_update_capture_dependencies_ptsz &&
         s.event_record_with_flags_ptsz && s.graph_add_empty_node && s.graph_add_node &&
         s.graph_destroy_node && s.graph_node_get_type && s.graph_node_get_dependencies &&
         s.graph_node_get_dependent_nodes && s.graph_add_dependencies &&
         s.graph_remove_dependencies && s.graph_get_edges && s.graph_get_root_nodes &&
         s.graph_node_find_in_clone && s.stream_create && s.stream_destroy && s.stream_sync &&
         s.malloc_fn && s.free_fn && s.memset_fn && s.memcpy2d_async && s.event_create &&
         s.event_destroy && s.graph_get_nodes && s.graph_destroy &&
         s.graph_instantiate_with_flags && s.graph_launch && s.stream_end_capture;
  return s;
}

Side LoadOurs() {
  Side s;
  s.name = "我们";
  OC_LOAD_SIDE(s, ProductSymbol)
  s.ok = s.graph_create && s.graph_instantiate && s.graph_instantiate_with_params &&
         s.graph_instantiate_with_params_ptsz && s.graph_launch_ptsz && s.graph_upload &&
         s.graph_upload_ptsz && s.graph_exec_destroy && s.graph_clone &&
         s.stream_begin_capture_to_graph && s.stream_begin_capture_to_graph_ptsz &&
         s.stream_update_capture_dependencies && s.stream_update_capture_dependencies_ptsz &&
         s.event_record_with_flags_ptsz && s.graph_add_empty_node && s.graph_add_node &&
         s.graph_destroy_node && s.graph_node_get_type && s.graph_node_get_dependencies &&
         s.graph_node_get_dependent_nodes && s.graph_add_dependencies &&
         s.graph_remove_dependencies && s.graph_get_edges && s.graph_get_root_nodes &&
         s.graph_node_find_in_clone && s.stream_create && s.stream_destroy && s.stream_sync &&
         s.malloc_fn && s.free_fn && s.memset_fn && s.memcpy2d_async && s.event_create &&
         s.event_destroy && s.graph_get_nodes && s.graph_destroy &&
         s.graph_instantiate_with_flags && s.graph_launch && s.stream_end_capture;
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

// 两侧都准备好才跑（产物 / 改名副本 / runtime 初始化）。
bool RequireBothSides(const Side& official, const Side& ours) {
  return official.ok && ours.ok;
}

// 驱动「取节点类型」（节点本来就是驱动对象 → 与「哪一份 runtime 建的图」无关；
// 与 test_cudart_graph_capture_chain.cc 的 DriverNodeType 同一手法）。
using DriverNodeGetTypeFn = CUresult (*)(CUgraphNode, CUgraphNodeType*);
DriverNodeGetTypeFn DriverNodeType() {
  static DriverNodeGetTypeFn fn = []() -> DriverNodeGetTypeFn {
    void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      return nullptr;
    }
    return reinterpret_cast<DriverNodeGetTypeFn>(dlsym(handle, "cuGraphNodeGetType"));
  }();
  return fn;
}

// 边数据哨兵（验证「驱动写了什么」）。
void FillEdgeSentinel(cudaGraphEdgeData* e, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    std::memset(&e[i], 0xAA, sizeof(cudaGraphEdgeData));
  }
}

// 零初始化的 cudaGraphNodeParams（它的默认构造被删除了 —— 联合体里有非平凡
// 构造的成员；用对齐缓冲区绕过，与 SA-0056 探针同一手法）。
void ZeroNodeParams(cudaGraphNodeParams* p) {
  alignas(cudaGraphNodeParams) char buf[sizeof(cudaGraphNodeParams)];
  std::memset(buf, 0, sizeof(buf));
  std::memcpy(p, buf, sizeof(buf));
}

// ── 捕获链跑一遍（BeginCaptureToGraph → memcpy → EndCapture → 实例化 → 启动）──
struct CaptureChainResult {
  int begin_rc = -1;
  int copy_rc = -1;
  int end_rc = -1;
  int inst_rc = -1;
  int launch_rc = -1;
  int sync_rc = -1;
  bool same_graph = false;
  size_t node_count = 0;
  std::vector<int> node_types;
};

CaptureChainResult RunCaptureToGraphChain(const Side& s, bool with_deps) {
  CaptureChainResult r;
  DriverNodeGetTypeFn node_type = DriverNodeType();

  cudaGraph_t g = nullptr;
  r.begin_rc = static_cast<int>(s.graph_create(&g, 0));
  if (r.begin_rc != kSuccess) {
    return r;
  }
  cudaGraphNode_t entry = nullptr;
  if (with_deps) {
    s.graph_add_empty_node(&entry, g, nullptr, 0);
  }
  void *pa = nullptr, *pb = nullptr;
  if (s.malloc_fn(&pa, 4096) != kSuccess || s.malloc_fn(&pb, 4096) != kSuccess) {
    s.graph_destroy(g);
    return r;
  }
  s.memset_fn(pa, 0, 4096);
  s.memset_fn(pb, 0, 4096);

  cudaStream_t st = nullptr;
  if (s.stream_create(&st) != kSuccess) {
    s.free_fn(pa);
    s.free_fn(pb);
    s.graph_destroy(g);
    return r;
  }
  r.begin_rc = static_cast<int>(s.stream_begin_capture_to_graph(
      st, g, with_deps ? &entry : nullptr, nullptr, with_deps ? 1 : 0,
      cudaStreamCaptureModeThreadLocal));
  r.copy_rc = static_cast<int>(
      s.memcpy2d_async(pb, 128, pa, 128, 64, 4, cudaMemcpyDeviceToDevice, st));
  cudaGraph_t ended = nullptr;
  r.end_rc = static_cast<int>(s.stream_end_capture(st, &ended));
  r.same_graph = (ended == g);

  s.graph_get_nodes(g, nullptr, &r.node_count);
  if (r.node_count > 0 && r.node_count < 64 && node_type != nullptr) {
    std::vector<cudaGraphNode_t> nodes(r.node_count);
    size_t cnt = r.node_count;
    s.graph_get_nodes(g, nodes.data(), &cnt);
    for (size_t i = 0; i < cnt; ++i) {
      CUgraphNodeType type = static_cast<CUgraphNodeType>(-1);
      node_type(reinterpret_cast<CUgraphNode>(nodes[i]), &type);
      r.node_types.push_back(static_cast<int>(type));
    }
  }

  cudaGraphExec_t e = nullptr;
  r.inst_rc = static_cast<int>(s.graph_instantiate_with_flags(&e, g, 0));
  if (e != nullptr) {
    cudaStream_t st2 = nullptr;
    if (s.stream_create(&st2) == kSuccess) {
      r.launch_rc = static_cast<int>(s.graph_launch(e, st2));
      r.sync_rc = static_cast<int>(s.stream_sync(st2));
      s.stream_destroy(st2);
    }
    s.graph_exec_destroy(e);
  }
  s.stream_destroy(st);
  s.free_fn(pa);
  s.free_fn(pb);
  if (ended != nullptr && ended != g) {
    s.graph_destroy(ended);
  }
  s.graph_destroy(g);
  return r;
}

bool SameCaptureChain(const CaptureChainResult& a, const CaptureChainResult& b) {
  return a.begin_rc == b.begin_rc && a.copy_rc == b.copy_rc && a.end_rc == b.end_rc &&
         a.inst_rc == b.inst_rc && a.launch_rc == b.launch_rc && a.sync_rc == b.sync_rc &&
         a.same_graph == b.same_graph && a.node_count == b.node_count &&
         a.node_types == b.node_types;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 25 个符号必须是【强定义】（T），不是弱桩（W）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphLifecycle, ProductExportsTwentyFiveStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kTwentyFiveSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// ── 产物**不得**在链接期引用驱动 API（本批 dlsym 的 19 个驱动符号）──────────
TEST(GraphLifecycle, ProductHasNoLinkTimeDriverDependency) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  const char* const driver_symbols[] = {
      "cuGraphCreate",
      "cuGraphInstantiateWithFlags",
      "cuGraphInstantiateWithParams",
      "cuGraphUpload",
      "cuGraphExecDestroy",
      "cuGraphClone",
      "cuStreamBeginCaptureToGraph",
      "cuStreamUpdateCaptureDependencies_v2",
      "cuGraphAddEmptyNode",
      "cuGraphAddNode_v2",
      "cuGraphDestroyNode",
      "cuGraphNodeGetType",
      "cuGraphNodeGetDependencies_v2",
      "cuGraphNodeGetDependentNodes_v2",
      "cuGraphAddDependencies_v2",
      "cuGraphRemoveDependencies_v2",
      "cuGraphGetEdges_v2",
      "cuGraphGetRootNodes",
      "cuGraphNodeFindInClone",
  };
  for (const char* symbol : driver_symbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 观测钩子：证明走的是本地路径（驱动 API 直通 / 翻译后调我们的基名）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphLifecycle, LocalImplementationIsUsed) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备（转发链路跑不起来）");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  LocalCountFn count =
      ProductSymbol<LocalCountFn>("opencuda_cudart_graph_lifecycle_local_count");
  ASSERT_TRUE(count != nullptr);

  const Side ours = LoadOurs();
  ASSERT_TRUE(ours.ok);

  // ① 基名（驱动直通）：一次调用 +1。
  const unsigned long long before1 = count();
  cudaGraph_t g = nullptr;
  ours.graph_create(&g, 0);
  const unsigned long long after1 = count();
  EXPECT_EQ(after1, before1 + 1);
  if (g != nullptr) {
    ours.graph_destroy(g);
  }

  // ② `_ptsz` 走「翻译 → 调本文件内的基名」：一次调用 +2（变体入口 +1、
  //    基名入口 +1 —— 两个入口都真实执行了，计数诚实；见 graph_lifecycle.h）。
  cudaGraphNode_t node = nullptr;
  ours.graph_create(&g, 0);
  ours.graph_add_empty_node(&node, g, nullptr, 0);
  cudaGraphExec_t exec = nullptr;
  ours.graph_instantiate_with_flags(&exec, g, 0);
  const unsigned long long before2 = count();
  ours.graph_upload_ptsz(exec, nullptr);
  const unsigned long long after2 = count();
  EXPECT_EQ(after2, before2 + 2);
  ours.graph_exec_destroy(exec);
  ours.graph_destroy(g);
}

// ════════════════════════════════════════════════════════════════════════════
// 全链：Create → AddEmptyNode → AddDependencies → Instantiate → Launch → Sync
// （任务书 §七.3 的硬性验收点）+ 拓扑读回与构造一致
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphLifecycle, FullChainMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(RequireBothSides(official, ours));

  // 归属反查：确认「官方那侧」拿到的确实是改名副本里的符号。
  EXPECT_TRUE(OwnerPathOf(reinterpret_cast<const void*>(official.graph_create))
                  .find("libcudart") != std::string::npos);

  // 两侧各跑一遍全链，逐段比对返回码与拓扑读回。
  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    ASSERT_TRUE(g != nullptr);

    cudaGraphNode_t a = nullptr, b = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_add_empty_node(&a, g, nullptr, 0)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_add_empty_node(&b, g, nullptr, 0)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_add_dependencies(g, &a, &b, nullptr, 1)), kSuccess);

    // GetEdges：先取数量，再取内容（含边数据哨兵）。
    size_t nedges = 99;
    EXPECT_EQ(static_cast<int>(s.graph_get_edges(g, nullptr, nullptr, nullptr, &nedges)),
              kSuccess);
    EXPECT_EQ(nedges, static_cast<size_t>(1));
    cudaGraphNode_t from[2] = {}, to[2] = {};
    cudaGraphEdgeData ed[2];
    FillEdgeSentinel(ed, 2);
    EXPECT_EQ(static_cast<int>(s.graph_get_edges(g, from, to, ed, &nedges)), kSuccess);
    EXPECT_TRUE(from[0] == a);
    EXPECT_TRUE(to[0] == b);
    // 边数据：官方与我们都写全零（默认边）。
    EXPECT_EQ(ed[0].from_port, static_cast<unsigned char>(0));
    EXPECT_EQ(ed[0].to_port, static_cast<unsigned char>(0));
    EXPECT_EQ(ed[0].type, static_cast<unsigned char>(0));

    // GetRootNodes：a 是根（无前驱）。
    size_t nroot = 99;
    EXPECT_EQ(static_cast<int>(s.graph_get_root_nodes(g, nullptr, &nroot)), kSuccess);
    EXPECT_EQ(nroot, static_cast<size_t>(1));
    cudaGraphNode_t root[2] = {};
    EXPECT_EQ(static_cast<int>(s.graph_get_root_nodes(g, root, &nroot)), kSuccess);
    EXPECT_TRUE(root[0] == a);

    // GetDependencies(b) = {a}；GetDependentNodes(a) = {b}。
    size_t ndeps = 99;
    EXPECT_EQ(static_cast<int>(s.graph_node_get_dependencies(b, nullptr, nullptr, &ndeps)),
              kSuccess);
    EXPECT_EQ(ndeps, static_cast<size_t>(1));
    cudaGraphNode_t deps[2] = {};
    EXPECT_EQ(static_cast<int>(s.graph_node_get_dependencies(b, deps, nullptr, &ndeps)),
              kSuccess);
    EXPECT_TRUE(deps[0] == a);
    size_t ndeps2 = 99;
    EXPECT_EQ(static_cast<int>(s.graph_node_get_dependent_nodes(a, nullptr, nullptr, &ndeps2)),
              kSuccess);
    EXPECT_EQ(ndeps2, static_cast<size_t>(1));

    // Instantiate（**A1 的 cudaGraphInstantiate**）→ Upload（A1）→ Launch → Sync。
    // （Launch/Sync 是夹具符号：cudaGraphLaunch=SA-0035、cudaStreamSynchronize=SA-0036；
    //   全链的目的就是让 A1 的 Create/Add/AddDependencies/Instantiate/Upload 串起来跑通。）
    cudaGraphExec_t e = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_instantiate(&e, g, 0)), kSuccess);
    ASSERT_TRUE(e != nullptr);
    cudaStream_t st = nullptr;
    ASSERT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_upload(e, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(e, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    s.stream_destroy(st);
    s.graph_exec_destroy(e);
    s.graph_destroy(g);
  }
}

// ── 拓扑变更：RemoveDependencies 后读回变化；非法组合的校验顺序 ─────────────
TEST(GraphLifecycle, EdgeMutationMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(RequireBothSides(official, ours));

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    s.graph_create(&g, 0);
    cudaGraphNode_t a = nullptr, b = nullptr;
    s.graph_add_empty_node(&a, g, nullptr, 0);
    s.graph_add_empty_node(&b, g, nullptr, 0);
    EXPECT_EQ(static_cast<int>(s.graph_add_dependencies(g, &a, &b, nullptr, 1)), kSuccess);

    size_t n1 = 99;
    s.graph_get_edges(g, nullptr, nullptr, nullptr, &n1);
    EXPECT_EQ(n1, static_cast<size_t>(1));

    // 删除已存在的边 → 0；边数归零。
    EXPECT_EQ(static_cast<int>(s.graph_remove_dependencies(g, &a, &b, nullptr, 1)), kSuccess);
    size_t n2 = 99;
    EXPECT_EQ(static_cast<int>(s.graph_get_edges(g, nullptr, nullptr, nullptr, &n2)), kSuccess);
    EXPECT_EQ(n2, static_cast<size_t>(0));

    // 再删一次（边已不存在）→ 1（实测：官方与我们都是 1）。
    EXPECT_EQ(static_cast<int>(s.graph_remove_dependencies(g, &a, &b, nullptr, 1)),
              kInvalidValue);

    // numDependencies=0 → 0（no-op）；自环 → 1（实测）。
    EXPECT_EQ(static_cast<int>(s.graph_add_dependencies(g, &a, &b, nullptr, 0)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_add_dependencies(g, &a, &a, nullptr, 1)), kInvalidValue);

    // 两个参数同时非法（graph=NULL + from=NULL）→ 1。
    EXPECT_EQ(static_cast<int>(s.graph_add_dependencies(nullptr, nullptr, &b, nullptr, 1)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_remove_dependencies(nullptr, nullptr, nullptr, nullptr, 0)),
              kInvalidValue);

    s.graph_destroy(g);
  }
}

// ── DestroyNode 删掉节点的边（**安全部分**）─────────────────────────────────
//
// ⚠ 对**已销毁节点**再 DestroyNode → 官方与我们都**段错误**（实测 exit=139，
//   SA-0056.md 场景 D-crash）→ §9.2.1 第 3 条：不进本文件。这里只测
//   「销毁带边的节点 → 边随节点消失」。
TEST(GraphLifecycle, DestroyNodeRemovesItsEdges) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(RequireBothSides(official, ours));

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    s.graph_create(&g, 0);
    cudaGraphNode_t a = nullptr, b = nullptr;
    s.graph_add_empty_node(&a, g, nullptr, 0);
    s.graph_add_empty_node(&b, g, nullptr, 0);
    s.graph_add_dependencies(g, &a, &b, nullptr, 1);

    EXPECT_EQ(static_cast<int>(s.graph_destroy_node(b)), kSuccess);
    size_t n = 99;
    EXPECT_EQ(static_cast<int>(s.graph_get_edges(g, nullptr, nullptr, nullptr, &n)), kSuccess);
    EXPECT_EQ(n, static_cast<size_t>(0));
    // 剩下的节点数 = 1（a 还在）。
    size_t nc = 99;
    s.graph_get_nodes(g, nullptr, &nc);
    EXPECT_EQ(nc, static_cast<size_t>(1));

    s.graph_destroy(g);
  }

  // NULL 节点 → 1（两侧）。
  EXPECT_EQ(static_cast<int>(official.graph_destroy_node(nullptr)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.graph_destroy_node(nullptr)), kInvalidValue);
}

// ── Clone + FindInClone 映射 ────────────────────────────────────────────────
TEST(GraphLifecycle, CloneFindInCloneMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(RequireBothSides(official, ours));

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    s.graph_create(&g, 0);
    cudaGraphNode_t a = nullptr, b = nullptr;
    s.graph_add_empty_node(&a, g, nullptr, 0);
    s.graph_add_empty_node(&b, g, nullptr, 0);

    cudaGraph_t c = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_clone(&c, g)), kSuccess);
    ASSERT_TRUE(c != nullptr);

    // 克隆图里能找到两个节点，类型都是 Empty(5)。
    cudaGraphNode_t ca = nullptr, cb = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_node_find_in_clone(&ca, a, c)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_node_find_in_clone(&cb, b, c)), kSuccess);
    DriverNodeGetTypeFn node_type = DriverNodeType();
    if (node_type != nullptr && ca != nullptr && cb != nullptr) {
      CUgraphNodeType ta = static_cast<CUgraphNodeType>(-1);
      CUgraphNodeType tb = static_cast<CUgraphNodeType>(-1);
      node_type(reinterpret_cast<CUgraphNode>(ca), &ta);
      node_type(reinterpret_cast<CUgraphNode>(cb), &tb);
      EXPECT_EQ(static_cast<int>(ta), static_cast<int>(cudaGraphNodeTypeEmpty));
      EXPECT_EQ(static_cast<int>(tb), static_cast<int>(cudaGraphNodeTypeEmpty));
    }

    // 别的图的节点在克隆图里找 → 1（实测）。
    cudaGraph_t g2 = nullptr;
    s.graph_create(&g2, 0);
    cudaGraphNode_t x = nullptr;
    s.graph_add_empty_node(&x, g2, nullptr, 0);
    cudaGraphNode_t out = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_node_find_in_clone(&out, x, c)), kInvalidValue);

    // 原图节点在**原图**里找（不是克隆图）→ 1（实测）。
    EXPECT_EQ(static_cast<int>(s.graph_node_find_in_clone(&out, a, g)), kInvalidValue);

    // NULL 出参 / NULL 节点 / NULL 克隆图 / 全 NULL → 都是 1。
    EXPECT_EQ(static_cast<int>(s.graph_node_find_in_clone(nullptr, a, c)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_node_find_in_clone(&out, nullptr, c)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_node_find_in_clone(&out, a, nullptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_node_find_in_clone(nullptr, nullptr, nullptr)),
              kInvalidValue);

    size_t ncnt = 99;
    s.graph_get_nodes(c, nullptr, &ncnt);
    EXPECT_EQ(ncnt, static_cast<size_t>(2));

    s.graph_destroy(g2);
    s.graph_destroy(c);
    s.graph_destroy(g);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 捕获入图：BeginCaptureToGraph → 录 memcpy → EndCapture → 实例化 → 启动
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphLifecycle, CaptureToGraphChainMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(RequireBothSides(official, ours));

  // 无依赖入口：捕获 1 个 memcpy 节点进新图。
  const CaptureChainResult official_plain = RunCaptureToGraphChain(official, false);
  const CaptureChainResult ours_plain = RunCaptureToGraphChain(ours, false);
  EXPECT_TRUE(SameCaptureChain(ours_plain, official_plain));
  // 钉死官方实测形状：begin/copy/end/inst/launch/sync 全 0；1 个 Memcpy(1) 节点。
  EXPECT_EQ(official_plain.begin_rc, kSuccess);
  EXPECT_EQ(official_plain.copy_rc, kSuccess);
  EXPECT_EQ(official_plain.end_rc, kSuccess);
  EXPECT_EQ(official_plain.node_count, static_cast<size_t>(1));
  ASSERT_EQ(official_plain.node_types.size(), static_cast<size_t>(1));
  EXPECT_EQ(official_plain.node_types[0], static_cast<int>(cudaGraphNodeTypeMemcpy));
  EXPECT_EQ(official_plain.inst_rc, kSuccess);
  EXPECT_EQ(official_plain.launch_rc, kSuccess);
  EXPECT_EQ(official_plain.sync_rc, kSuccess);

  // 有依赖入口（图里先放一个 Empty 节点作依赖）：捕获后图里 2 个节点。
  const CaptureChainResult official_deps = RunCaptureToGraphChain(official, true);
  const CaptureChainResult ours_deps = RunCaptureToGraphChain(ours, true);
  EXPECT_TRUE(SameCaptureChain(ours_deps, official_deps));
  EXPECT_EQ(official_deps.node_count, static_cast<size_t>(2));
}

// ── BeginCaptureToGraph 的错误路径（含两个参数同时非法）─────────────────────
TEST(GraphLifecycle, BeginCaptureToGraphErrorPathsMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(RequireBothSides(official, ours));

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    s.graph_create(&g, 0);
    cudaStream_t st = nullptr;
    s.stream_create(&st);

    // legacy 流（stream=0）→ 900（不允许被捕获）。
    EXPECT_EQ(static_cast<int>(
                  s.stream_begin_capture_to_graph(nullptr, g, nullptr, nullptr, 0,
                                                  cudaStreamCaptureModeThreadLocal)),
              kStreamCaptureUnsupported);
    // graph=NULL → 1。
    EXPECT_EQ(static_cast<int>(
                  s.stream_begin_capture_to_graph(st, nullptr, nullptr, nullptr, 0,
                                                  cudaStreamCaptureModeThreadLocal)),
              kInvalidValue);
    // 两个参数同时非法（legacy 流 + NULL 图）→ 1（官方先校验图）。
    EXPECT_EQ(static_cast<int>(
                  s.stream_begin_capture_to_graph(nullptr, nullptr, nullptr, nullptr, 0,
                                                  cudaStreamCaptureModeThreadLocal)),
              kInvalidValue);
    // numDependencies=1 但 deps 数组是 NULL 句柄 → 1（官方校验 deps 内容）。
    cudaGraphNode_t zeroed[1] = {nullptr};
    EXPECT_EQ(static_cast<int>(
                  s.stream_begin_capture_to_graph(st, g, zeroed, nullptr, 1,
                                                  cudaStreamCaptureModeThreadLocal)),
              kInvalidValue);
    // 非法 mode → 1。
    EXPECT_EQ(static_cast<int>(
                  s.stream_begin_capture_to_graph(st, g, nullptr, nullptr, 0,
                                                  static_cast<cudaStreamCaptureMode>(99))),
              kInvalidValue);

    // 防御性清理：确保流不处于捕获态（进程级状态，§9.2.1 第 2 条）。
    cudaGraph_t ended = nullptr;
    s.stream_end_capture(st, &ended);
    if (ended != nullptr) {
      s.graph_destroy(ended);
    }
    s.stream_destroy(st);
    s.graph_destroy(g);
  }
}

// ── UpdateCaptureDependencies：捕获中 / 捕获后 ──────────────────────────────
//
// 官方实测形状（SA-0056.md 场景 U）：捕获中 (NULL,NULL,0,0) → 0；**但随后
// memcpy 被 901 作废**（更新依赖把捕获的依赖集置空 → 后续入流操作作废捕获）；
// EndCapture → 901；捕获结束后再调 → 401；非捕获流 → 401；legacy 流 → 401；
// 捕获中非法 flags → 1。
TEST(GraphLifecycle, UpdateCaptureDependenciesMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(RequireBothSides(official, ours));

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    // ── 会话 1：干净序列（同步操作都在捕获开始**之前**完成）───────────────
    // ⚠ 探针里「捕获进行中做同步 memset（legacy 流）」会把捕获作废（后续
    //   memcpy → 901、EndCapture → 901，实测见 SA-0056.md 场景 U-note）——
    //   那是「同步操作 × 捕获」的交互，不是 UpdateCaptureDependencies 本身。
    //   本会话只测 Update 本身：捕获中 (NULL,NULL,0,0) → 0，捕获正常继续；
    //   捕获结束后 → 401。
    cudaGraph_t g = nullptr;
    s.graph_create(&g, 0);
    cudaStream_t st = nullptr;
    s.stream_create(&st);
    void *pa = nullptr, *pb = nullptr;
    s.malloc_fn(&pa, 4096);
    s.malloc_fn(&pb, 4096);
    s.memset_fn(pa, 0, 4096);
    s.memset_fn(pb, 0, 4096);

    // 非捕获流 → 401；legacy 流 → 401。
    EXPECT_EQ(static_cast<int>(
                  s.stream_update_capture_dependencies(st, nullptr, nullptr, 0, 0)),
              kIllegalState);
    EXPECT_EQ(static_cast<int>(
                  s.stream_update_capture_dependencies(nullptr, nullptr, nullptr, 0, 0)),
              kIllegalState);

    // 捕获中 → 0；捕获正常继续（memcpy 被录进图 → 0）。
    EXPECT_EQ(static_cast<int>(s.stream_begin_capture_to_graph(
                  st, g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(
                  s.stream_update_capture_dependencies(st, nullptr, nullptr, 0, 0)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(
                  s.memcpy2d_async(pb, 128, pa, 128, 64, 4, cudaMemcpyDeviceToDevice, st)),
              kSuccess);
    cudaGraph_t ended = nullptr;
    EXPECT_EQ(static_cast<int>(s.stream_end_capture(st, &ended)), kSuccess);
    if (ended != nullptr && ended != g) {
      s.graph_destroy(ended);
    }

    // 捕获结束后再调 → 401（流已退出捕获态）。
    EXPECT_EQ(static_cast<int>(
                  s.stream_update_capture_dependencies(st, nullptr, nullptr, 0, 0)),
              kIllegalState);

    s.stream_destroy(st);
    s.free_fn(pa);
    s.free_fn(pb);
    s.graph_destroy(g);

    // ── 会话 2：捕获中非法 flags → 1（实测）；结束捕获防御性清理 ───────────
    cudaGraph_t g2 = nullptr;
    s.graph_create(&g2, 0);
    cudaStream_t st2 = nullptr;
    s.stream_create(&st2);
    EXPECT_EQ(static_cast<int>(s.stream_begin_capture_to_graph(
                  st2, g2, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(
                  s.stream_update_capture_dependencies(st2, nullptr, nullptr, 0, 99)),
              kInvalidValue);
    cudaGraph_t ended2 = nullptr;
    s.stream_end_capture(st2, &ended2);  // 清理：确保流不处于捕获态
    if (ended2 != nullptr && ended2 != g2) {
      s.graph_destroy(ended2);
    }
    s.stream_destroy(st2);
    s.graph_destroy(g2);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 生命周期错误矩阵（全部「两个参数同时非法」也覆盖）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphLifecycle, LifecycleErrorMatrixMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(RequireBothSides(official, ours));

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    // 夹具：一张带一个空节点的图 + 一个 exec + 一条流。
    cudaGraph_t g = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    cudaGraphNode_t node = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_add_empty_node(&node, g, nullptr, 0)), kSuccess);
    cudaGraphExec_t exec = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_instantiate_with_flags(&exec, g, 0)), kSuccess);
    cudaStream_t st = nullptr;
    EXPECT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);

    // ── cudaGraphCreate ──
    EXPECT_EQ(static_cast<int>(s.graph_create(nullptr, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_create(&g, 999)), kInvalidValue);  // 非法 flags

    // ── cudaGraphInstantiate ──
    cudaGraphExec_t sentinel = reinterpret_cast<cudaGraphExec_t>(static_cast<uintptr_t>(0x1));
    EXPECT_EQ(static_cast<int>(s.graph_instantiate(nullptr, g, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_instantiate(&sentinel, nullptr, 0)), kInvalidValue);
    // 失败时官方**不写** pGraphExec → 原值保持（§9.2.1 第 5 条）。
    EXPECT_TRUE(sentinel == reinterpret_cast<cudaGraphExec_t>(static_cast<uintptr_t>(0x1)));
    EXPECT_EQ(static_cast<int>(s.graph_instantiate(nullptr, nullptr, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0xFFFFFFFFFFFFFFFFull)),
              kInvalidValue);  // 非法 flags

    // ── cudaGraphInstantiateWithParams（基名 + _ptsz）──
    cudaGraphInstantiateParams params;
    std::memset(&params, 0, sizeof(params));
    EXPECT_EQ(static_cast<int>(s.graph_instantiate_with_params(nullptr, g, &params)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_instantiate_with_params(&exec, nullptr, &params)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_instantiate_with_params(nullptr, nullptr, &params)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_instantiate_with_params(&exec, g, nullptr)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_instantiate_with_params_ptsz(nullptr, g, &params)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_instantiate_with_params_ptsz(nullptr, nullptr, &params)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_instantiate_with_params_ptsz(&exec, g, nullptr)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_instantiate_with_params_ptsz(nullptr, nullptr, nullptr)),
              kInvalidValue);

    // ── cudaGraphUpload ──
    EXPECT_EQ(static_cast<int>(s.graph_upload(nullptr, st)), kInvalidValue);
    // stream=NULL 是**合法的**（legacy 默认流）→ 0。
    EXPECT_EQ(static_cast<int>(s.graph_upload(exec, nullptr)), kSuccess);
    // 两个参数同时非法（exec=NULL + stream=NULL）→ 1。
    EXPECT_EQ(static_cast<int>(s.graph_upload(nullptr, nullptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_upload_ptsz(nullptr, nullptr)), kInvalidValue);
    // upload 是异步入队 → 同步 legacy（nullptr），别留未完成的活给后面的用例。
    EXPECT_EQ(static_cast<int>(s.stream_sync(nullptr)), kSuccess);

    // ── cudaGraphExecDestroy ──
    EXPECT_EQ(static_cast<int>(s.graph_exec_destroy(nullptr)), kInvalidValue);

    // ── cudaGraphClone ──
    EXPECT_EQ(static_cast<int>(s.graph_clone(nullptr, g)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_clone(&g, nullptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_clone(nullptr, nullptr)), kInvalidValue);

    // ── cudaGraphAddEmptyNode ──
    EXPECT_EQ(static_cast<int>(s.graph_add_empty_node(nullptr, g, nullptr, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_add_empty_node(&node, nullptr, nullptr, 0)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_add_empty_node(nullptr, nullptr, nullptr, 0)),
              kInvalidValue);

    // ── cudaGraphAddNode ──
    // ⚠ cudaGraphNodeParams 的默认构造被删除（联合体里有非平凡构造的成员）→
    //   用对齐缓冲区承载（与 SA-0056 探针同一手法）。
    alignas(cudaGraphNodeParams) char node_params_buf[sizeof(cudaGraphNodeParams)];
    cudaGraphNodeParams* node_params = reinterpret_cast<cudaGraphNodeParams*>(node_params_buf);
    ZeroNodeParams(node_params);
    node_params->type = cudaGraphNodeTypeEmpty;
    EXPECT_EQ(static_cast<int>(s.graph_add_node(nullptr, g, nullptr, nullptr, 0, node_params)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_add_node(&node, nullptr, nullptr, nullptr, 0, node_params)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_add_node(nullptr, nullptr, nullptr, nullptr, 0, nullptr)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_add_node(&node, g, nullptr, nullptr, 0, nullptr)),
              kInvalidValue);
    ZeroNodeParams(node_params);
    node_params->type = static_cast<cudaGraphNodeType>(99);
    EXPECT_EQ(static_cast<int>(s.graph_add_node(&node, g, nullptr, nullptr, 0, node_params)),
              kInvalidValue);

    // ── cudaGraphNodeGetType ──
    cudaGraphNodeType type = static_cast<cudaGraphNodeType>(99);
    EXPECT_EQ(static_cast<int>(s.graph_node_get_type(nullptr, &type)), kInvalidValue);
    // 失败时**不写** pType（实测：官方与我们都保持原值）。
    EXPECT_EQ(static_cast<int>(type), 99);
    EXPECT_EQ(static_cast<int>(s.graph_node_get_type(node, nullptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_node_get_type(nullptr, nullptr)), kInvalidValue);
    type = static_cast<cudaGraphNodeType>(99);
    EXPECT_EQ(static_cast<int>(s.graph_node_get_type(node, &type)), kSuccess);
    EXPECT_EQ(static_cast<int>(type), static_cast<int>(cudaGraphNodeTypeEmpty));

    // ── cudaGraphNodeGetDependencies / GetDependentNodes ──
    size_t n = 12345;
    EXPECT_EQ(static_cast<int>(s.graph_node_get_dependencies(nullptr, nullptr, nullptr, &n)),
              kInvalidValue);
    // 失败时 numDependencies **不被写**（实测：保持 12345）。
    EXPECT_EQ(n, static_cast<size_t>(12345));
    EXPECT_EQ(static_cast<int>(s.graph_node_get_dependencies(node, nullptr, nullptr, nullptr)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_node_get_dependencies(nullptr, nullptr, nullptr, nullptr)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_node_get_dependent_nodes(nullptr, nullptr, nullptr, &n)),
              kInvalidValue);
    EXPECT_EQ(n, static_cast<size_t>(12345));
    EXPECT_EQ(static_cast<int>(s.graph_node_get_dependent_nodes(node, nullptr, nullptr, nullptr)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  s.graph_node_get_dependent_nodes(nullptr, nullptr, nullptr, nullptr)),
              kInvalidValue);

    // ── cudaGraphGetEdges / GetRootNodes ──
    n = 12345;
    EXPECT_EQ(static_cast<int>(s.graph_get_edges(nullptr, nullptr, nullptr, nullptr, &n)),
              kInvalidValue);
    EXPECT_EQ(n, static_cast<size_t>(12345));  // 失败时不写 numEdges
    EXPECT_EQ(static_cast<int>(s.graph_get_edges(g, nullptr, nullptr, nullptr, nullptr)),
              kInvalidValue);
    n = 99;
    EXPECT_EQ(static_cast<int>(s.graph_get_edges(g, nullptr, nullptr, nullptr, &n)), kSuccess);
    EXPECT_EQ(n, static_cast<size_t>(0));
    n = 99;  // ⚠ 重置：上一行的 get_edges 把 n 写成了 0
    EXPECT_EQ(static_cast<int>(s.graph_get_root_nodes(nullptr, nullptr, &n)), kInvalidValue);
    EXPECT_EQ(n, static_cast<size_t>(99));  // 失败时不写
    EXPECT_EQ(static_cast<int>(s.graph_get_root_nodes(g, nullptr, nullptr)), kInvalidValue);

    // ── cudaGraphLaunch_ptsz ──
    EXPECT_EQ(static_cast<int>(s.graph_launch_ptsz(nullptr, nullptr)), kInvalidValue);

    s.stream_destroy(st);
    s.graph_exec_destroy(exec);
    s.graph_destroy(g);
  }
}

// ── InstantiateWithParams 的成功路径 + 出参写入语义 ────────────────────────
TEST(GraphLifecycle, InstantiateWithParamsSuccessMatchesOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(RequireBothSides(official, ours));

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    s.graph_create(&g, 0);
    cudaGraphNode_t node = nullptr;
    s.graph_add_empty_node(&node, g, nullptr, 0);

    // uploadStream=NULL（默认流）→ 0；result_out=Success(0)；errNode_out=NULL。
    cudaGraphInstantiateParams params;
    std::memset(&params, 0, sizeof(params));
    cudaGraphExec_t e1 = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_instantiate_with_params(&e1, g, &params)), kSuccess);
    EXPECT_TRUE(e1 != nullptr);
    EXPECT_EQ(static_cast<int>(params.result_out),
              static_cast<int>(cudaGraphInstantiateSuccess));
    EXPECT_TRUE(params.errNode_out == nullptr);
    if (e1 != nullptr) {
      s.graph_exec_destroy(e1);
    }

    // uploadStream=legacy 显式 → 0。
    std::memset(&params, 0, sizeof(params));
    params.uploadStream = reinterpret_cast<cudaStream_t>(0x1);
    cudaGraphExec_t e2 = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_instantiate_with_params(&e2, g, &params)), kSuccess);
    if (e2 != nullptr) {
      s.graph_exec_destroy(e2);
    }

    // _ptsz 同形状（uploadStream=NULL → per-thread 解释；结果一致）。
    std::memset(&params, 0, sizeof(params));
    cudaGraphExec_t e3 = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_instantiate_with_params_ptsz(&e3, g, &params)),
              kSuccess);
    EXPECT_TRUE(e3 != nullptr);
    EXPECT_EQ(static_cast<int>(params.result_out),
              static_cast<int>(cudaGraphInstantiateSuccess));
    EXPECT_TRUE(params.errNode_out == nullptr);
    if (e3 != nullptr) {
      s.graph_exec_destroy(e3);
    }

    s.graph_destroy(g);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// `_ptsz` 变体：返回码一致 + 走本地路径
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphLifecycle, PtzVariantsMatchOfficial) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(RequireBothSides(official, ours));

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    s.graph_create(&g, 0);
    cudaGraphNode_t node = nullptr;
    s.graph_add_empty_node(&node, g, nullptr, 0);
    cudaGraphExec_t exec = nullptr;
    s.graph_instantiate_with_flags(&exec, g, 0);
    cudaStream_t st = nullptr;
    s.stream_create(&st);

    // launch_ptsz：stream=0（→ per-thread）与显式流都 0；exec=NULL → 1。
    // ⚠ stream=0 的启动落在 **per-thread 流**上 → 必须显式同步它（0x2），
    //   否则留下未完成的异步工作污染后面的用例（本批实测踩到的坑）。
    const cudaStream_t per_thread = reinterpret_cast<cudaStream_t>(0x2);
    EXPECT_EQ(static_cast<int>(s.graph_launch_ptsz(exec, nullptr)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch_ptsz(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch_ptsz(nullptr, st)), kInvalidValue);
    s.stream_sync(per_thread);
    s.stream_sync(st);

    // upload_ptsz：同形状（同样要同步 per-thread）。
    EXPECT_EQ(static_cast<int>(s.graph_upload_ptsz(exec, nullptr)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_upload_ptsz(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_upload_ptsz(nullptr, st)), kInvalidValue);
    s.stream_sync(per_thread);
    s.stream_sync(st);

    // event_record_with_flags_ptsz：NULL event → 400；正常 → 0；stream=0 → 0；
    // 非法 flags → 1（全部实测，SA-0056.md 场景 E-ev）。
    cudaEvent_t ev = nullptr;
    EXPECT_EQ(static_cast<int>(s.event_create(&ev, 0)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.event_record_with_flags_ptsz(nullptr, st, 0)),
              kInvalidResourceHandle);
    EXPECT_EQ(static_cast<int>(s.event_record_with_flags_ptsz(ev, st, 0)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.event_record_with_flags_ptsz(ev, nullptr, 0)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.event_record_with_flags_ptsz(ev, st, 99)), kInvalidValue);
    // record 也是异步入队 → 两条流都同步（self-clean，§9.2.1 第 2 条）。
    s.stream_sync(per_thread);
    s.stream_sync(st);
    s.event_destroy(ev);

    s.stream_destroy(st);
    s.graph_exec_destroy(exec);
    s.graph_destroy(g);
  }
}

// ── BeginCaptureToGraph_ptsz：stream=0 → per-thread（与基名 legacy 不同）───
TEST(GraphLifecycle, BeginCaptureToGraphPtszUsesPerThreadStream) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  if (OpenOfficialCopy() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }
  if (!EnsureRuntimeReady()) {
    SKIP_TEST("官方 runtime 初始化失败");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(RequireBothSides(official, ours));

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    s.graph_create(&g, 0);
    void *pa = nullptr, *pb = nullptr;
    s.malloc_fn(&pa, 4096);
    s.malloc_fn(&pb, 4096);
    s.memset_fn(pa, 0, 4096);
    s.memset_fn(pb, 0, 4096);

    // _ptsz(stream=0) → 在 per-thread 流上捕获。
    EXPECT_EQ(static_cast<int>(s.stream_begin_capture_to_graph_ptsz(
                  nullptr, g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal)),
              kSuccess);
    // 后续操作必须用 per-thread 句柄（0x2）才在同一条流上（基名 + 0x2 原样）。
    const cudaStream_t per_thread = reinterpret_cast<cudaStream_t>(0x2);
    EXPECT_EQ(static_cast<int>(
                  s.memcpy2d_async(pb, 128, pa, 128, 64, 4, cudaMemcpyDeviceToDevice, per_thread)),
              kSuccess);
    cudaGraph_t ended = nullptr;
    EXPECT_EQ(static_cast<int>(s.stream_end_capture(per_thread, &ended)), kSuccess);

    size_t n = 99;
    s.graph_get_nodes(g, nullptr, &n);
    EXPECT_EQ(n, static_cast<size_t>(1));  // 1 个 memcpy 节点

    if (ended != nullptr && ended != g) {
      s.graph_destroy(ended);
    }
    s.free_fn(pa);
    s.free_fn(pb);
    s.graph_destroy(g);
  }
}

