// OpenCuda · 单元测试 · libcudart「图族 A2b：事件 / host / memset 节点的 Get/Set」
// （13 个符号）
//
// 任务：T-m7-graph-a2b-node-params · SA-0062
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 与 A1（SA-0056）同一判据：**行为完全一致**（返回码逐字相等、出参写入语义
// 一致、结构体 round-trip 读回一致），外加两条**行为级**验收（任务书 §六）：
//   * host 节点回调：launch 后**静态函数被调用**（计数 + userData 透传）；
//   * memset 节点：launch 后目的区**逐字节置位**（1D 与 2D pitch 两种形态）。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 与 test_cudart_graph_lifecycle.cc 同一手法：从**产物**（我们那份）与
// **改名副本**（官方那份）各 dlsym 一份，同一进程里对同一类输入各做一次 →
// 比对返回值与出参。⚠ 为什么必须用改名副本：见 cudart_test_support.h。
//
// ⚠ **不伪造句柄**（§9.2.1 第 4 条）：错误路径全部用「合法句柄 + NULL /
// 错误类型节点 / 外来节点」，不构造假指针。已销毁节点的二次操作**不进本文件**
// （官方段错误的路径，SA-0056.md §五.3 的教训）。
//
// ⚠ **图的全链不进差分**（ISSUE-0007）：本文件是单测不是差分；两侧并排跑
// 完整链条（Add → Instantiate → Launch → Sync）是单测的既有做法（A1 同款），
// 崩溃路径（重复 DestroyNode 等）一律不碰。
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 改名副本 / 产物没准备好 → SKIP（不是失败）；理由同 cudart_test_support.h。
// GPU 单测要拿 /tmp/opencuda-gpu.lock（任务书 §八）。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <atomic>
#include <cstddef>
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

// ── 13 个目标符号的函数指针类型（**显式**写，与官方声明逐字核对过）──────────
using EventRecordNodeSetEventFn = cudaError_t (*)(cudaGraphNode_t, cudaEvent_t);
using EventWaitNodeGetEventFn = cudaError_t (*)(cudaGraphNode_t, cudaEvent_t*);
using EventWaitNodeSetEventFn = cudaError_t (*)(cudaGraphNode_t, cudaEvent_t);
using ExecEventRecordNodeSetEventFn =
    cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, cudaEvent_t);
using ExecEventWaitNodeSetEventFn =
    cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, cudaEvent_t);
using AddHostNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*,
                                      size_t, const struct cudaHostNodeParams*);
using HostNodeGetParamsFn = cudaError_t (*)(cudaGraphNode_t, struct cudaHostNodeParams*);
using HostNodeSetParamsFn = cudaError_t (*)(cudaGraphNode_t, const struct cudaHostNodeParams*);
using ExecHostNodeSetParamsFn =
    cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, const struct cudaHostNodeParams*);
using AddMemsetNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*,
                                        size_t, const struct cudaMemsetParams*);
using MemsetNodeGetParamsFn = cudaError_t (*)(cudaGraphNode_t, struct cudaMemsetParams*);
using MemsetNodeSetParamsFn = cudaError_t (*)(cudaGraphNode_t, const struct cudaMemsetParams*);
using ExecMemsetNodeSetParamsFn =
    cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, const struct cudaMemsetParams*);

// 夹具（两侧都用同一侧的）。
using SetDeviceFn = cudaError_t (*)(int);
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);
using MemsetFn = cudaError_t (*)(void*, int, size_t);
using MemcpyFn = cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind);
using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
using StreamSyncFn = cudaError_t (*)(cudaStream_t);
using EventCreateFn = cudaError_t (*)(cudaEvent_t*, unsigned int);
using EventDestroyFn = cudaError_t (*)(cudaEvent_t);
using GraphCreateFn = cudaError_t (*)(cudaGraph_t*, unsigned int);
using GraphDestroyFn = cudaError_t (*)(cudaGraph_t);
using GraphInstantiateFn = cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
using GraphExecDestroyFn = cudaError_t (*)(cudaGraphExec_t);
using GraphLaunchFn = cudaError_t (*)(cudaGraphExec_t, cudaStream_t);
using GraphAddEmptyNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*,
                                            size_t);
using GraphAddNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*,
                                       const cudaGraphEdgeData*, size_t,
                                       struct cudaGraphNodeParams*);
using LocalCountFn = unsigned long long (*)(void);

// 这 13 个符号（产物级检查 + 计数口径）。
const char* const kThirteenSymbols[] = {
    "cudaGraphEventRecordNodeSetEvent",
    "cudaGraphEventWaitNodeGetEvent",
    "cudaGraphEventWaitNodeSetEvent",
    "cudaGraphExecEventRecordNodeSetEvent",
    "cudaGraphExecEventWaitNodeSetEvent",
    "cudaGraphAddHostNode",
    "cudaGraphHostNodeGetParams",
    "cudaGraphHostNodeSetParams",
    "cudaGraphExecHostNodeSetParams",
    "cudaGraphAddMemsetNode",
    "cudaGraphMemsetNodeGetParams",
    "cudaGraphMemsetNodeSetParams",
    "cudaGraphExecMemsetNodeSetParams",
};

// 本批 dlsym 的 13 个驱动符号（产物**不得**在链接期引用它们）。
const char* const kThirteenDriverSymbols[] = {
    "cuGraphEventRecordNodeSetEvent",
    "cuGraphEventWaitNodeGetEvent",
    "cuGraphEventWaitNodeSetEvent",
    "cuGraphExecEventRecordNodeSetEvent",
    "cuGraphExecEventWaitNodeSetEvent",
    "cuGraphAddHostNode",
    "cuGraphHostNodeGetParams",
    "cuGraphHostNodeSetParams",
    "cuGraphExecHostNodeSetParams",
    "cuGraphAddMemsetNode",
    "cuGraphMemsetNodeGetParams",
    "cuGraphMemsetNodeSetParams",
    "cuGraphExecMemsetNodeSetParams",
};

// 官方实测（2026-12-05，CUDA 13.0 · RTX 4070 Laptop sm_89）的行为常量。
// 完整实测表：docs/reports/surface/SA-0062.md。
constexpr int kSuccess = 0;
constexpr int kInvalidValue = 1;  // cudaErrorInvalidValue（本批错误路径全部是它）

// ── host 回调（静态函数；launch 时才被调用 —— 任务书 §二.2 的验证手段）──────
//
// 计数写进 userData 指向的 int（两侧各用自己的计数器 → 互不污染）。
void CUDART_CB HostFnA(void* ud) {
  if (ud != nullptr) {
    *static_cast<int*>(ud) += 1;
  }
}
void CUDART_CB HostFnB(void* ud) {
  if (ud != nullptr) {
    *static_cast<int*>(ud) += 1;
  }
}

// ── 「一侧」的完整符号集 ───────────────────────────────────────────────────
struct Side {
  const char* name = "";
  // 13 个目标符号。
  EventRecordNodeSetEventFn event_record_node_set_event = nullptr;
  EventWaitNodeGetEventFn event_wait_node_get_event = nullptr;
  EventWaitNodeSetEventFn event_wait_node_set_event = nullptr;
  ExecEventRecordNodeSetEventFn exec_event_record_node_set_event = nullptr;
  ExecEventWaitNodeSetEventFn exec_event_wait_node_set_event = nullptr;
  AddHostNodeFn graph_add_host_node = nullptr;
  HostNodeGetParamsFn graph_host_node_get_params = nullptr;
  HostNodeSetParamsFn graph_host_node_set_params = nullptr;
  ExecHostNodeSetParamsFn graph_exec_host_node_set_params = nullptr;
  AddMemsetNodeFn graph_add_memset_node = nullptr;
  MemsetNodeGetParamsFn graph_memset_node_get_params = nullptr;
  MemsetNodeSetParamsFn graph_memset_node_set_params = nullptr;
  ExecMemsetNodeSetParamsFn graph_exec_memset_node_set_params = nullptr;
  // 夹具。
  SetDeviceFn set_device = nullptr;
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  MemsetFn memset_fn = nullptr;
  MemcpyFn memcpy_fn = nullptr;
  StreamCreateFn stream_create = nullptr;
  StreamDestroyFn stream_destroy = nullptr;
  StreamSyncFn stream_sync = nullptr;
  EventCreateFn event_create = nullptr;
  EventDestroyFn event_destroy = nullptr;
  GraphCreateFn graph_create = nullptr;
  GraphDestroyFn graph_destroy = nullptr;
  GraphInstantiateFn graph_instantiate = nullptr;
  GraphExecDestroyFn graph_exec_destroy = nullptr;
  GraphLaunchFn graph_launch = nullptr;
  GraphAddEmptyNodeFn graph_add_empty_node = nullptr;
  GraphAddNodeFn graph_add_node = nullptr;
  bool ok = false;
};

#define OC_LOAD_SIDE(side, loader)                                                       \
  side.event_record_node_set_event =                                                     \
      loader<EventRecordNodeSetEventFn>("cudaGraphEventRecordNodeSetEvent");             \
  side.event_wait_node_get_event =                                                       \
      loader<EventWaitNodeGetEventFn>("cudaGraphEventWaitNodeGetEvent");                 \
  side.event_wait_node_set_event =                                                       \
      loader<EventWaitNodeSetEventFn>("cudaGraphEventWaitNodeSetEvent");                 \
  side.exec_event_record_node_set_event =                                                \
      loader<ExecEventRecordNodeSetEventFn>("cudaGraphExecEventRecordNodeSetEvent");     \
  side.exec_event_wait_node_set_event =                                                  \
      loader<ExecEventWaitNodeSetEventFn>("cudaGraphExecEventWaitNodeSetEvent");         \
  side.graph_add_host_node = loader<AddHostNodeFn>("cudaGraphAddHostNode");              \
  side.graph_host_node_get_params = loader<HostNodeGetParamsFn>("cudaGraphHostNodeGetParams"); \
  side.graph_host_node_set_params = loader<HostNodeSetParamsFn>("cudaGraphHostNodeSetParams"); \
  side.graph_exec_host_node_set_params =                                                 \
      loader<ExecHostNodeSetParamsFn>("cudaGraphExecHostNodeSetParams");                 \
  side.graph_add_memset_node = loader<AddMemsetNodeFn>("cudaGraphAddMemsetNode");        \
  side.graph_memset_node_get_params = loader<MemsetNodeGetParamsFn>("cudaGraphMemsetNodeGetParams"); \
  side.graph_memset_node_set_params = loader<MemsetNodeSetParamsFn>("cudaGraphMemsetNodeSetParams"); \
  side.graph_exec_memset_node_set_params =                                               \
      loader<ExecMemsetNodeSetParamsFn>("cudaGraphExecMemsetNodeSetParams");             \
  side.set_device = loader<SetDeviceFn>("cudaSetDevice");                                \
  side.malloc_fn = loader<MallocFn>("cudaMalloc");                                       \
  side.free_fn = loader<FreeFn>("cudaFree");                                             \
  side.memset_fn = loader<MemsetFn>("cudaMemset");                                       \
  side.memcpy_fn = loader<MemcpyFn>("cudaMemcpy");                                       \
  side.stream_create = loader<StreamCreateFn>("cudaStreamCreate");                       \
  side.stream_destroy = loader<StreamDestroyFn>("cudaStreamDestroy");                    \
  side.stream_sync = loader<StreamSyncFn>("cudaStreamSynchronize");                      \
  side.event_create = loader<EventCreateFn>("cudaEventCreate");                          \
  side.event_destroy = loader<EventDestroyFn>("cudaEventDestroy");                       \
  side.graph_create = loader<GraphCreateFn>("cudaGraphCreate");                          \
  side.graph_destroy = loader<GraphDestroyFn>("cudaGraphDestroy");                       \
  side.graph_instantiate = loader<GraphInstantiateFn>("cudaGraphInstantiate");           \
  side.graph_exec_destroy = loader<GraphExecDestroyFn>("cudaGraphExecDestroy");          \
  side.graph_launch = loader<GraphLaunchFn>("cudaGraphLaunch");                          \
  side.graph_add_empty_node = loader<GraphAddEmptyNodeFn>("cudaGraphAddEmptyNode");      \
  side.graph_add_node = loader<GraphAddNodeFn>("cudaGraphAddNode");

Side LoadOfficial() {
  Side s;
  s.name = "官方";
  OC_LOAD_SIDE(s, OfficialSymbol)
  s.ok = s.event_record_node_set_event && s.event_wait_node_get_event &&
         s.event_wait_node_set_event && s.exec_event_record_node_set_event &&
         s.exec_event_wait_node_set_event && s.graph_add_host_node &&
         s.graph_host_node_get_params && s.graph_host_node_set_params &&
         s.graph_exec_host_node_set_params && s.graph_add_memset_node &&
         s.graph_memset_node_get_params && s.graph_memset_node_set_params &&
         s.graph_exec_memset_node_set_params && s.set_device && s.malloc_fn && s.free_fn &&
         s.memset_fn && s.memcpy_fn && s.stream_create && s.stream_destroy && s.stream_sync &&
         s.event_create && s.event_destroy && s.graph_create && s.graph_destroy &&
         s.graph_instantiate && s.graph_exec_destroy && s.graph_launch &&
         s.graph_add_empty_node && s.graph_add_node;
  return s;
}

Side LoadOurs() {
  Side s;
  s.name = "我们";
  OC_LOAD_SIDE(s, ProductSymbol)
  s.ok = s.event_record_node_set_event && s.event_wait_node_get_event &&
         s.event_wait_node_set_event && s.exec_event_record_node_set_event &&
         s.exec_event_wait_node_set_event && s.graph_add_host_node &&
         s.graph_host_node_get_params && s.graph_host_node_set_params &&
         s.graph_exec_host_node_set_params && s.graph_add_memset_node &&
         s.graph_memset_node_get_params && s.graph_memset_node_set_params &&
         s.graph_exec_memset_node_set_params && s.set_device && s.malloc_fn && s.free_fn &&
         s.memset_fn && s.memcpy_fn && s.stream_create && s.stream_destroy && s.stream_sync &&
         s.event_create && s.event_destroy && s.graph_create && s.graph_destroy &&
         s.graph_instantiate && s.graph_exec_destroy && s.graph_launch &&
         s.graph_add_empty_node && s.graph_add_node;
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
bool RequireBothSides() {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;
  if (OpenProduct() == nullptr) {
    return false;
  }
  if (OpenOfficialCopy() == nullptr) {
    return false;
  }
  return true;
}

#define SKIP_IF_UNREADY()                                                                \
  if (!RequireBothSides()) {                                                             \
    SKIP_TEST("产物或改名副本未准备");                                                   \
  }                                                                                      \
  if (!EnsureRuntimeReady()) {                                                           \
    SKIP_TEST("官方 runtime 初始化失败");                                                \
  }

// 零初始化的 cudaGraphNodeParams（它的默认构造被删除了 —— 联合体里有非平凡
// 构造的成员；用对齐缓冲区绕过，与 SA-0056 探针同一手法）。
void ZeroNodeParams(cudaGraphNodeParams* p) {
  alignas(cudaGraphNodeParams) char buf[sizeof(cudaGraphNodeParams)];
  std::memset(buf, 0, sizeof(buf));
  std::memcpy(p, buf, sizeof(buf));
}

// 用 AddNode 建事件节点（两侧都有 AddNode 强定义 → 与「哪份 runtime」无关；
// 事件节点的 Add 基名在 A2a/SA-0061，不在本批 —— 用 AddNode 绕开依赖）。
int AddEventNode(const Side& s, cudaGraph_t g, cudaGraphNodeType type, cudaEvent_t e,
                 cudaGraphNode_t* out) {
  cudaGraphNodeParams* p = reinterpret_cast<cudaGraphNodeParams*>(
      std::malloc(sizeof(cudaGraphNodeParams)));
  ZeroNodeParams(p);
  p->type = type;
  if (type == cudaGraphNodeTypeEventRecord) {
    p->eventRecord.event = e;
  } else {
    p->eventWait.event = e;
  }
  const int rc = static_cast<int>(s.graph_add_node(out, g, nullptr, nullptr, 0, p));
  std::free(p);
  return rc;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 13 个符号必须是【强定义】（T），不是弱桩（W）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA2b, ProductExportsThirteenStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kThirteenSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// ── 产物**不得**在链接期引用驱动 API（本批 dlsym 的 13 个驱动符号）──────────
TEST(GraphA2b, ProductHasNoLinkTimeDriverDependency) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kThirteenDriverSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 观测钩子：证明走的是本地路径（驱动直通）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA2b, LocalImplementationIsUsed) {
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
      ProductSymbol<LocalCountFn>("opencuda_cudart_graph_a2b_local_count");
  ASSERT_TRUE(count != nullptr);

  const Side ours = LoadOurs();
  ASSERT_TRUE(ours.ok);

  // 本批 13 个入口都是一次调用 +1（没有 _ptsz / 没有二次入口）。
  // 用两条**错误路径**调用（合法进程状态，不建节点）：计数照样 +1。
  const unsigned long long before = count();
  struct cudaHostNodeParams hp;
  std::memset(&hp, 0, sizeof(hp));
  ours.graph_host_node_get_params(nullptr, &hp);
  cudaEvent_t e = nullptr;
  ours.event_wait_node_get_event(nullptr, &e);
  const unsigned long long after = count();
  EXPECT_EQ(after, before + 2);
}

// ════════════════════════════════════════════════════════════════════════════
// host 节点：Add/Get/Set round-trip（任务书 §六.3）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA2b, HostNodeRoundTripMatchesOfficial) {
  SKIP_IF_UNREADY();

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  // 归属反查：确认「官方那侧」拿到的确实是改名副本里的符号。
  EXPECT_TRUE(OwnerPathOf(reinterpret_cast<const void*>(official.graph_add_host_node))
                  .find("libcudart") != std::string::npos);

  int tag1 = 111, tag2 = 222;
  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    cudaGraph_t g = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    ASSERT_TRUE(g != nullptr);

    cudaHostNodeParams p1;
    p1.fn = &HostFnA;
    p1.userData = &tag1;
    cudaGraphNode_t node = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_add_host_node(&node, g, nullptr, 0, &p1)), kSuccess);
    ASSERT_TRUE(node != nullptr);

    // GetParams 读回 == 构造。
    cudaHostNodeParams got;
    std::memset(&got, 0, sizeof(got));
    got.fn = &HostFnB;  // 哨兵：验证驱动真的写了
    got.userData = reinterpret_cast<void*>(0xDEAD);
    EXPECT_EQ(static_cast<int>(s.graph_host_node_get_params(node, &got)), kSuccess);
    EXPECT_TRUE(got.fn == &HostFnA);
    EXPECT_TRUE(got.userData == &tag1);

    // SetParams 换新 → GetParams == 新值。
    cudaHostNodeParams p2;
    p2.fn = &HostFnB;
    p2.userData = &tag2;
    EXPECT_EQ(static_cast<int>(s.graph_host_node_set_params(node, &p2)), kSuccess);
    std::memset(&got, 0, sizeof(got));
    EXPECT_EQ(static_cast<int>(s.graph_host_node_get_params(node, &got)), kSuccess);
    EXPECT_TRUE(got.fn == &HostFnB);
    EXPECT_TRUE(got.userData == &tag2);

    // 实例化后再 Set（图级）→ 官方实测 0（不拒绝）。
    cudaGraphExec_t exec = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_host_node_set_params(node, &p1)), kSuccess);

    if (exec != nullptr) {
      s.graph_exec_destroy(exec);
    }
    s.graph_destroy(g);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// host 节点回调：launch 后被调用（计数 + userData 透传；任务书 §六.4）
// + 图级 Set 不影响已实例化的 exec（官方实测：exec 持快照）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA2b, HostCallbackRunsOnLaunch) {
  SKIP_IF_UNREADY();

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  int calls_a[2] = {0, 0};  // 每侧一个计数器（userData 指向它）
  int calls_b[2] = {0, 0};

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    int* ca = &calls_a[side];
    int* cb = &calls_b[side];

    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);

    cudaHostNodeParams p;
    p.fn = &HostFnA;
    p.userData = ca;
    cudaGraphNode_t node = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_host_node(&node, g, nullptr, 0, &p)), kSuccess);

    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);

    cudaStream_t st = nullptr;
    ASSERT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);

    // launch ×2 → 回调各被调 1 次（共 2）。
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    EXPECT_EQ(*ca, 2);
    EXPECT_EQ(*cb, 0);

    // 图级 SetParams 换 fnB → 再 launch：exec 持**快照**，仍调 fnA
    // （官方实测 last_fn 仍是 fn1 —— SA-0062.md §四.2 host-callback）。
    cudaHostNodeParams p2;
    p2.fn = &HostFnB;
    p2.userData = cb;
    EXPECT_EQ(static_cast<int>(s.graph_host_node_set_params(node, &p2)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    EXPECT_EQ(*ca, 3);
    EXPECT_EQ(*cb, 0);

    s.stream_destroy(st);
    s.graph_exec_destroy(exec);
    s.graph_destroy(g);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// memset 节点：Add/Get/Set round-trip（任务书 §六.3）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA2b, MemsetNodeRoundTripMatchesOfficial) {
  SKIP_IF_UNREADY();

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    void* dst = nullptr;
    ASSERT_EQ(static_cast<int>(s.malloc_fn(&dst, 4096)), kSuccess);

    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);

    cudaMemsetParams p1;
    p1.dst = dst;
    p1.pitch = 0;
    p1.value = 0x5A;
    p1.elementSize = 1;
    p1.width = 256;
    p1.height = 1;
    cudaGraphNode_t node = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_add_memset_node(&node, g, nullptr, 0, &p1)), kSuccess);
    ASSERT_TRUE(node != nullptr);

    // GetParams 读回 == 构造（六字段逐个）。
    cudaMemsetParams got;
    std::memset(&got, 0xAA, sizeof(got));
    EXPECT_EQ(static_cast<int>(s.graph_memset_node_get_params(node, &got)), kSuccess);
    EXPECT_TRUE(got.dst == dst);
    EXPECT_EQ(got.pitch, static_cast<size_t>(0));
    EXPECT_EQ(got.value, 0x5Au);
    EXPECT_EQ(got.elementSize, 1u);
    EXPECT_EQ(got.width, static_cast<size_t>(256));
    EXPECT_EQ(got.height, static_cast<size_t>(1));

    // SetParams 换新 → GetParams == 新值。
    cudaMemsetParams p2;
    p2.dst = dst;
    p2.pitch = 64;
    p2.value = 0xA5;
    p2.elementSize = 4;
    p2.width = 8;
    p2.height = 2;
    EXPECT_EQ(static_cast<int>(s.graph_memset_node_set_params(node, &p2)), kSuccess);
    std::memset(&got, 0xAA, sizeof(got));
    EXPECT_EQ(static_cast<int>(s.graph_memset_node_get_params(node, &got)), kSuccess);
    EXPECT_TRUE(got.dst == dst);
    EXPECT_EQ(got.pitch, static_cast<size_t>(64));
    EXPECT_EQ(got.value, 0xA5u);
    EXPECT_EQ(got.elementSize, 4u);
    EXPECT_EQ(got.width, static_cast<size_t>(8));
    EXPECT_EQ(got.height, static_cast<size_t>(2));

    // 实例化后再 Set（图级）→ 官方实测 0（不拒绝）。
    cudaGraphExec_t exec = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_memset_node_set_params(node, &p1)), kSuccess);

    if (exec != nullptr) {
      s.graph_exec_destroy(exec);
    }
    s.graph_destroy(g);
    s.free_fn(dst);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// memset 节点：launch 后目的区逐字节置位（1D + 2D pitch；任务书 §六.5）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA2b, MemsetLaunchFillsBytes) {
  SKIP_IF_UNREADY();

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    void* dst = nullptr;
    ASSERT_EQ(static_cast<int>(s.malloc_fn(&dst, 4096)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.memset_fn(dst, 0xAA, 4096)), kSuccess);

    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);

    // 1D：elementSize=1, value=0x5A, width=64, height=1, pitch=0。
    cudaMemsetParams p1;
    p1.dst = dst;
    p1.pitch = 0;
    p1.value = 0x5A;
    p1.elementSize = 1;
    p1.width = 64;
    p1.height = 1;
    cudaGraphNode_t n1 = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_add_memset_node(&n1, g, nullptr, 0, &p1)), kSuccess);

    // 2D：elementSize=4, value=0xAABBCCDD, width=4, height=2, pitch=32。
    unsigned char* d2 = reinterpret_cast<unsigned char*>(dst) + 512;
    cudaMemsetParams p2;
    p2.dst = d2;
    p2.pitch = 32;
    p2.value = 0xAABBCCDD;
    p2.elementSize = 4;
    p2.width = 4;
    p2.height = 2;
    cudaGraphNode_t n2 = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_add_memset_node(&n2, g, nullptr, 0, &p2)), kSuccess);

    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);
    cudaStream_t st = nullptr;
    ASSERT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);

    // 1D 读回：前 64 字节全 0x5A，第 64 字节起保持 0xAA。
    unsigned char host1[128] = {0};
    EXPECT_EQ(static_cast<int>(s.memcpy_fn(host1, dst, 128, cudaMemcpyDeviceToHost)), kSuccess);
    int ok1 = 1;
    for (int i = 0; i < 64; ++i) {
      if (host1[i] != 0x5A) ok1 = 0;
    }
    EXPECT_EQ(ok1, 1);
    EXPECT_EQ(host1[64], 0xAA);

    // 2D 读回：row0 = [0..15] 每 4 字节 = DD CC BB AA；row1 = [32..47] 同；
    // 间隙（16..31 / 48..63）保持 0xAA。
    unsigned char host2[64] = {0};
    EXPECT_EQ(static_cast<int>(s.memcpy_fn(host2, d2, 64, cudaMemcpyDeviceToHost)), kSuccess);
    int ok2 = 1;
    for (int row = 0; row < 2; ++row) {
      for (int col = 0; col < 4; ++col) {
        const unsigned char* e = host2 + row * 32 + col * 4;
        if (!(e[0] == 0xDD && e[1] == 0xCC && e[2] == 0xBB && e[3] == 0xAA)) ok2 = 0;
      }
      for (int i = 16; i < 32; ++i) {
        if (host2[row * 32 + i] != 0xAA) ok2 = 0;
      }
    }
    EXPECT_EQ(ok2, 1);

    s.stream_destroy(st);
    s.graph_exec_destroy(exec);
    s.graph_destroy(g);
    s.free_fn(dst);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 事件节点：Get/Set round-trip + record 节点 Set（任务书 §六.3）
//
// 事件节点的 Add 基名在 A2a（SA-0061，在途）→ 本文件用两侧都已有的
// cudaGraphAddNode（A1，SA-0056）建事件节点，不依赖 A2a 落树。
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA2b, EventNodeGetSetMatchesOfficial) {
  SKIP_IF_UNREADY();

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    cudaEvent_t a = nullptr, b = nullptr;
    ASSERT_EQ(static_cast<int>(s.event_create(&a, cudaEventDisableTiming)), kSuccess);
    ASSERT_EQ(static_cast<int>(s.event_create(&b, cudaEventDisableTiming)), kSuccess);

    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);

    // wait 节点：GetEvent 读回 == 构造；SetEvent 换新 → 读回 == 新值。
    cudaGraphNode_t wait_node = nullptr;
    EXPECT_EQ(AddEventNode(s, g, cudaGraphNodeTypeWaitEvent, a, &wait_node), kSuccess);
    ASSERT_TRUE(wait_node != nullptr);
    cudaEvent_t got = reinterpret_cast<cudaEvent_t>(0xDEAD);
    EXPECT_EQ(static_cast<int>(s.event_wait_node_get_event(wait_node, &got)), kSuccess);
    EXPECT_TRUE(got == a);
    EXPECT_EQ(static_cast<int>(s.event_wait_node_set_event(wait_node, b)), kSuccess);
    got = reinterpret_cast<cudaEvent_t>(0xDEAD);
    EXPECT_EQ(static_cast<int>(s.event_wait_node_get_event(wait_node, &got)), kSuccess);
    EXPECT_TRUE(got == b);

    // record 节点：SetEvent 换新 → 0（官方不拒绝；生效性由 launch 链保证，
    // 纯直通实现与官方走**同一个驱动函数** → 行为一致由构造保证）。
    cudaGraphNode_t rec_node = nullptr;
    EXPECT_EQ(AddEventNode(s, g, cudaGraphNodeTypeEventRecord, a, &rec_node), kSuccess);
    EXPECT_EQ(static_cast<int>(s.event_record_node_set_event(rec_node, b)), kSuccess);

    // 实例化后再 Set（图级）→ 官方实测 0。
    cudaGraphExec_t exec = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.event_wait_node_set_event(wait_node, a)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.event_record_node_set_event(rec_node, a)), kSuccess);

    // 对**非事件节点**调 Get/Set（合法句柄 + 非法状态）→ 官方实测 1。
    cudaGraphNode_t empty = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_empty_node(&empty, g, nullptr, 0)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.event_wait_node_get_event(empty, &got)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.event_wait_node_set_event(empty, b)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.event_record_node_set_event(empty, b)), kInvalidValue);

    if (exec != nullptr) {
      s.graph_exec_destroy(exec);
    }
    s.graph_destroy(g);
    s.event_destroy(a);
    s.event_destroy(b);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// Exec 版 Set：launch 前 / launch 后 / 生效值（任务书 §六.3 + §七 第 5 行）
//
// 官方实测（SA-0062.md §四.1/§四.2/§四.3）：
//   * Exec*Set 在 launch **后**调用也返回 0（官方不拒绝）；
//   * launch 前改 host/memset 参数 → 新值在 launch 时**生效**；
//   * 外来节点（不属于该 exec）→ 1。
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA2b, ExecSetParamsMatchesOfficial) {
  SKIP_IF_UNREADY();

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    int calls_a = 0, calls_b = 0;

    // ── 先搭完整的图（host + memset + wait + record 四类节点）──────────────
    // ⚠ 节点必须**全部在 instantiate 之前**加入：instantiate 之后 Add 也返回 0
    //   （官方实测，SA-0062.md §四.4），但新节点**不在** exec 里 → 对它的
    //   Exec*Set 会返回 1（节点不属于该 exec）。
    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);

    cudaHostNodeParams p;
    p.fn = &HostFnA;
    p.userData = &calls_a;
    cudaGraphNode_t host_node = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_host_node(&host_node, g, nullptr, 0, &p)), kSuccess);

    void* dst = nullptr;
    ASSERT_EQ(static_cast<int>(s.malloc_fn(&dst, 4096)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.memset_fn(dst, 0xAA, 4096)), kSuccess);
    cudaMemsetParams mp1;
    mp1.dst = dst;
    mp1.pitch = 0;
    mp1.value = 0x11;
    mp1.elementSize = 1;
    mp1.width = 32;
    mp1.height = 1;
    cudaGraphNode_t memset_node = nullptr;
    ASSERT_EQ(
        static_cast<int>(s.graph_add_memset_node(&memset_node, g, nullptr, 0, &mp1)), kSuccess);

    cudaEvent_t ea = nullptr, eb = nullptr, ec = nullptr;
    ASSERT_EQ(static_cast<int>(s.event_create(&ea, cudaEventDisableTiming)), kSuccess);
    ASSERT_EQ(static_cast<int>(s.event_create(&eb, cudaEventDisableTiming)), kSuccess);
    ASSERT_EQ(static_cast<int>(s.event_create(&ec, cudaEventDisableTiming)), kSuccess);
    cudaGraphNode_t wait_node = nullptr, rec_node = nullptr;
    ASSERT_EQ(AddEventNode(s, g, cudaGraphNodeTypeWaitEvent, ea, &wait_node), kSuccess);
    ASSERT_EQ(AddEventNode(s, g, cudaGraphNodeTypeEventRecord, eb, &rec_node), kSuccess);

    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);

    // ── launch 前的 exec 版 Set（四类各一）─────────────────────────────────
    // host：换 fnB → launch 调 fnB（新值生效）。
    cudaHostNodeParams p2;
    p2.fn = &HostFnB;
    p2.userData = &calls_b;
    EXPECT_EQ(static_cast<int>(s.graph_exec_host_node_set_params(exec, host_node, &p2)),
              kSuccess);
    // memset：换 value 0x22 → launch 后首字节 == 0x22。
    cudaMemsetParams mp2 = mp1;
    mp2.value = 0x22;
    EXPECT_EQ(static_cast<int>(s.graph_exec_memset_node_set_params(exec, memset_node, &mp2)),
              kSuccess);
    // 事件：record + wait 各换 ec → 0。
    EXPECT_EQ(static_cast<int>(s.exec_event_wait_node_set_event(exec, wait_node, ec)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(s.exec_event_record_node_set_event(exec, rec_node, ec)),
              kSuccess);

    // ── launch → 验证生效值 ────────────────────────────────────────────────
    cudaStream_t st = nullptr;
    ASSERT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    EXPECT_EQ(calls_a, 0);  // exec 持的是 Set 后的 fnB → fnA 不被调用
    EXPECT_EQ(calls_b, 1);
    unsigned char host[32] = {0};
    EXPECT_EQ(static_cast<int>(s.memcpy_fn(host, dst, 32, cudaMemcpyDeviceToHost)), kSuccess);
    EXPECT_EQ(host[0], 0x22);  // exec 版 Set 的新值生效

    // ── launch **后**再 Set → 官方实测 0（不拒绝），且对后续 launch 生效 ───
    cudaHostNodeParams p3;
    p3.fn = &HostFnA;
    p3.userData = &calls_a;
    EXPECT_EQ(static_cast<int>(s.graph_exec_host_node_set_params(exec, host_node, &p3)),
              kSuccess);
    cudaMemsetParams mp3 = mp1;
    mp3.value = 0x33;
    EXPECT_EQ(static_cast<int>(s.graph_exec_memset_node_set_params(exec, memset_node, &mp3)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(s.exec_event_wait_node_set_event(exec, wait_node, ea)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(s.exec_event_record_node_set_event(exec, rec_node, ea)),
              kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    EXPECT_EQ(calls_a, 1);  // post-launch 的 Set 也生效（fnA 被调）
    EXPECT_EQ(calls_b, 1);
    std::memset(host, 0, sizeof(host));
    EXPECT_EQ(static_cast<int>(s.memcpy_fn(host, dst, 32, cudaMemcpyDeviceToHost)), kSuccess);
    EXPECT_EQ(host[0], 0x33);

    // ── 外来节点（另一张图的节点）→ 官方实测 1 ─────────────────────────────
    cudaGraph_t g2 = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g2, 0)), kSuccess);
    cudaGraphNode_t foreign = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_empty_node(&foreign, g2, nullptr, 0)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_exec_host_node_set_params(exec, foreign, &p)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_exec_memset_node_set_params(exec, foreign, &mp1)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.exec_event_wait_node_set_event(exec, foreign, ec)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.exec_event_record_node_set_event(exec, foreign, ec)),
              kInvalidValue);

    s.graph_destroy(g2);
    s.stream_destroy(st);
    s.graph_exec_destroy(exec);
    s.graph_destroy(g);
    s.free_fn(dst);
    s.event_destroy(ea);
    s.event_destroy(eb);
    s.event_destroy(ec);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 错误路径矩阵：13 个符号 × NULL / 双 NULL / 类型不对（任务书 §六.6）
//
// 官方实测（SA-0062.md §五.1）：本批**全部**错误路径都是 1
// （cudaErrorInvalidValue），且「两个同时非法」不改变码值（驱动先校验哪个
// 都报同一个码）→ 矩阵两侧逐项比对 + 与实测常量比对。
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA2b, ErrorPathMatrixMatchesOfficial) {
  SKIP_IF_UNREADY();

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  // 每侧先搭一个「资源图」：host 节点 + memset 节点 + 事件节点 + 空节点 + exec。
  struct Fixture {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t host_node = nullptr;
    cudaGraphNode_t memset_node = nullptr;
    cudaGraphNode_t wait_node = nullptr;
    cudaGraphNode_t rec_node = nullptr;
    cudaGraphNode_t foreign = nullptr;
    cudaGraph_t g2 = nullptr;
    cudaEvent_t ev = nullptr;
    void* dst = nullptr;
    cudaHostNodeParams hp;
    cudaMemsetParams mp;
    bool ok = false;
  };

  auto Build = [&](const Side& s) {
    Fixture f;
    f.ok = static_cast<int>(s.graph_create(&f.g, 0)) == kSuccess;
    if (!f.ok) return f;
    f.hp.fn = &HostFnA;
    f.hp.userData = nullptr;
    f.mp.dst = nullptr;
    f.mp.pitch = 0;
    f.mp.value = 0x5A;
    f.mp.elementSize = 1;
    f.mp.width = 16;
    f.mp.height = 1;
    f.ok &= static_cast<int>(s.graph_add_host_node(&f.host_node, f.g, nullptr, 0, &f.hp)) ==
            kSuccess;
    f.ok &= static_cast<int>(s.event_create(&f.ev, cudaEventDisableTiming)) == kSuccess;
    f.ok &= AddEventNode(s, f.g, cudaGraphNodeTypeWaitEvent, f.ev, &f.wait_node) == kSuccess;
    f.ok &= AddEventNode(s, f.g, cudaGraphNodeTypeEventRecord, f.ev, &f.rec_node) == kSuccess;
    f.ok &= static_cast<int>(s.malloc_fn(&f.dst, 4096)) == kSuccess;
    f.mp.dst = f.dst;
    f.ok &=
        static_cast<int>(s.graph_add_memset_node(&f.memset_node, f.g, nullptr, 0, &f.mp)) ==
        kSuccess;
    f.ok &= static_cast<int>(s.graph_instantiate(&f.exec, f.g, 0)) == kSuccess;
    f.ok &= static_cast<int>(s.graph_create(&f.g2, 0)) == kSuccess;
    f.ok &= static_cast<int>(s.graph_add_empty_node(&f.foreign, f.g2, nullptr, 0)) == kSuccess;
    return f;
  };

  const Fixture fo = Build(official);
  const Fixture fu = Build(ours);
  ASSERT_TRUE(fo.ok && fu.ok);

  // 矩阵：两侧并排跑同一序列 → 逐条比对（码值 + 与官方实测常量）。
  struct Row {
    const char* name;
    int official_rc;
    int ours_rc;
  };
  std::vector<Row> rows;

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    const Fixture& f = (side == 0) ? fo : fu;
    cudaEvent_t e = f.ev;
    struct cudaHostNodeParams hp = f.hp;
    struct cudaMemsetParams mp = f.mp;
    cudaEvent_t out = nullptr;
    cudaGraphNode_t tmp_node = nullptr;

    struct LocalRow {
      const char* name;
      int rc;
    };
    std::vector<LocalRow> local;
    local.push_back({"rec_set_node_null",
                     static_cast<int>(s.event_record_node_set_event(nullptr, e))});
    local.push_back({"rec_set_event_null",
                     static_cast<int>(s.event_record_node_set_event(f.rec_node, nullptr))});
    local.push_back({"rec_set_both_null",
                     static_cast<int>(s.event_record_node_set_event(nullptr, nullptr))});
    local.push_back({"wait_get_node_null",
                     static_cast<int>(s.event_wait_node_get_event(nullptr, &out))});
    local.push_back({"wait_get_out_null",
                     static_cast<int>(s.event_wait_node_get_event(f.wait_node, nullptr))});
    local.push_back({"wait_get_both_null",
                     static_cast<int>(s.event_wait_node_get_event(nullptr, nullptr))});
    local.push_back({"wait_set_node_null",
                     static_cast<int>(s.event_wait_node_set_event(nullptr, e))});
    local.push_back({"wait_set_event_null",
                     static_cast<int>(s.event_wait_node_set_event(f.wait_node, nullptr))});
    local.push_back({"wait_set_both_null",
                     static_cast<int>(s.event_wait_node_set_event(nullptr, nullptr))});
    local.push_back({"exec_rec_set_exec_null",
                     static_cast<int>(s.exec_event_record_node_set_event(nullptr, f.rec_node, e))});
    local.push_back({"exec_rec_set_node_null",
                     static_cast<int>(s.exec_event_record_node_set_event(f.exec, nullptr, e))});
    local.push_back({"exec_rec_set_both_null",
                     static_cast<int>(s.exec_event_record_node_set_event(nullptr, nullptr, e))});
    local.push_back({"exec_rec_set_event_null",
                     static_cast<int>(s.exec_event_record_node_set_event(f.exec, f.rec_node, nullptr))});
    local.push_back({"exec_rec_set_foreign",
                     static_cast<int>(s.exec_event_record_node_set_event(f.exec, f.foreign, e))});
    local.push_back({"exec_wait_set_exec_null",
                     static_cast<int>(s.exec_event_wait_node_set_event(nullptr, f.wait_node, e))});
    local.push_back({"exec_wait_set_node_null",
                     static_cast<int>(s.exec_event_wait_node_set_event(f.exec, nullptr, e))});
    local.push_back({"exec_wait_set_both_null",
                     static_cast<int>(s.exec_event_wait_node_set_event(nullptr, nullptr, e))});
    local.push_back({"exec_wait_set_event_null",
                     static_cast<int>(s.exec_event_wait_node_set_event(f.exec, f.wait_node, nullptr))});
    local.push_back({"exec_wait_set_foreign",
                     static_cast<int>(s.exec_event_wait_node_set_event(f.exec, f.foreign, e))});

    // host 节点 4 个。
    local.push_back({"add_host_out_null",
                     static_cast<int>(s.graph_add_host_node(nullptr, f.g, nullptr, 0, &hp))});
    local.push_back({"add_host_graph_null",
                     static_cast<int>(s.graph_add_host_node(&tmp_node, nullptr, nullptr, 0, &hp))});
    local.push_back({"add_host_params_null",
                     static_cast<int>(s.graph_add_host_node(&tmp_node, f.g, nullptr, 0, nullptr))});
    local.push_back({"add_host_all_null",
                     static_cast<int>(s.graph_add_host_node(nullptr, nullptr, nullptr, 0, nullptr))});
    local.push_back({"host_get_node_null",
                     static_cast<int>(s.graph_host_node_get_params(nullptr, &hp))});
    local.push_back({"host_get_out_null",
                     static_cast<int>(s.graph_host_node_get_params(f.host_node, nullptr))});
    local.push_back({"host_get_both_null",
                     static_cast<int>(s.graph_host_node_get_params(nullptr, nullptr))});
    local.push_back({"host_set_node_null",
                     static_cast<int>(s.graph_host_node_set_params(nullptr, &hp))});
    local.push_back({"host_set_params_null",
                     static_cast<int>(s.graph_host_node_set_params(f.host_node, nullptr))});
    local.push_back({"host_set_both_null",
                     static_cast<int>(s.graph_host_node_set_params(nullptr, nullptr))});
    local.push_back({"exec_host_set_exec_null",
                     static_cast<int>(s.graph_exec_host_node_set_params(nullptr, f.host_node, &hp))});
    local.push_back({"exec_host_set_node_null",
                     static_cast<int>(s.graph_exec_host_node_set_params(f.exec, nullptr, &hp))});
    local.push_back({"exec_host_set_params_null",
                     static_cast<int>(s.graph_exec_host_node_set_params(f.exec, f.host_node, nullptr))});
    local.push_back({"exec_host_set_all_null", static_cast<int>(
                     s.graph_exec_host_node_set_params(nullptr, nullptr, nullptr))});
    local.push_back({"exec_host_set_foreign",
                     static_cast<int>(s.graph_exec_host_node_set_params(f.exec, f.foreign, &hp))});

    // memset 节点 4 个。
    local.push_back({"add_memset_out_null",
                     static_cast<int>(s.graph_add_memset_node(nullptr, f.g, nullptr, 0, &mp))});
    local.push_back({"add_memset_graph_null",
                     static_cast<int>(s.graph_add_memset_node(&tmp_node, nullptr, nullptr, 0, &mp))});
    local.push_back({"add_memset_params_null",
                     static_cast<int>(s.graph_add_memset_node(&tmp_node, f.g, nullptr, 0, nullptr))});
    local.push_back({"add_memset_all_null", static_cast<int>(
                     s.graph_add_memset_node(nullptr, nullptr, nullptr, 0, nullptr))});
    local.push_back({"memset_get_node_null",
                     static_cast<int>(s.graph_memset_node_get_params(nullptr, &mp))});
    local.push_back({"memset_get_out_null",
                     static_cast<int>(s.graph_memset_node_get_params(f.memset_node, nullptr))});
    local.push_back({"memset_set_node_null",
                     static_cast<int>(s.graph_memset_node_set_params(nullptr, &mp))});
    local.push_back({"memset_set_params_null",
                     static_cast<int>(s.graph_memset_node_set_params(f.memset_node, nullptr))});
    local.push_back({"exec_memset_set_exec_null", static_cast<int>(
                     s.graph_exec_memset_node_set_params(nullptr, f.memset_node, &mp))});
    local.push_back({"exec_memset_set_node_null", static_cast<int>(
                     s.graph_exec_memset_node_set_params(f.exec, nullptr, &mp))});
    local.push_back({"exec_memset_set_params_null", static_cast<int>(
                     s.graph_exec_memset_node_set_params(f.exec, f.memset_node, nullptr))});
    local.push_back({"exec_memset_set_all_null", static_cast<int>(
                     s.graph_exec_memset_node_set_params(nullptr, nullptr, nullptr))});

    if (side == 0) {
      for (const auto& r : local) {
        rows.push_back({r.name, r.rc, 0});
      }
    } else {
      ASSERT_EQ(local.size(), rows.size());
      for (size_t i = 0; i < local.size(); ++i) {
        EXPECT_EQ(std::string(local[i].name), std::string(rows[i].name));
        EXPECT_EQ(local[i].rc, rows[i].official_rc);
        // 官方实测：本批全部错误路径都是 1（cudaErrorInvalidValue）。
        EXPECT_EQ(local[i].rc, kInvalidValue);
      }
    }
  }

  // 清理（整图销毁带走全部节点；exec 先销毁）。
  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    const Fixture& f = (side == 0) ? fo : fu;
    if (f.exec != nullptr) s.graph_exec_destroy(f.exec);
    if (f.g2 != nullptr) s.graph_destroy(f.g2);
    if (f.g != nullptr) s.graph_destroy(f.g);
    if (f.dst != nullptr) s.free_fn(f.dst);
    if (f.ev != nullptr) s.event_destroy(f.ev);
  }
}
