// OpenCuda · 单元测试 · libcudart「图族 A3b：kernel 节点家族」（7 个符号）
//
// 任务：T-m7-graph-a3b-kernel-nodes · SA-0064
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 与图族 A1/A2a（SA-0056/SA-0061）同一验收哲学：**行为完全一致**：
//   * 返回码**逐字相等**（含全部错误路径与「两个参数同时非法」的校验顺序）；
//   * 出参的**写入语义**一致（失败时哪些出参被写/不写 —— §9.2.1 第 5 条）；
//   * 结构体转换 round-trip（任务书 §四「结构体 round-trip（不 launch）」：
//     runtime 56B → 驱动 72B → runtime 56B 逐字段相等 + kern/ctx 置 NULL）；
//   * attribute 枚举映射的行为验证（16 个 attr ID 逐个两侧同码 —— 枚举值
//     逐值相同已由 graph_a3b.cc 的 static_assert 钉死，这里验**行为**）。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 与 test_cudart_graph_a2a.cc 同一手法：从**产物**（我们那份）与**改名副本**
// （官方那份）各 dlsym 一份，同一进程里对同一类输入各做一次 → 比对返回值与
// 出参。⚠ 为什么必须用改名副本：见 cudart_test_support.h。
// 实测常量全部来自 docs/reports/surface/SA-0064.md 的探针表
// （2026-12-05 · CUDA 13.0 · RTX 4070 Laptop sm_89）。
//
// ── ⚠ 不进本文件的路径（都有探针证据，见 SA-0064.md §五）────────────────────
//
// 1. **官方段错误的 4 类路径**（§9.2.1 第 3 条：官方崩 → 不进单测/差分）：
//      * AddKernelNode：func 非 NULL 但非法（伪造指针 0x1234 → 官方内部
//        cuKernelGetFunction 段错误，独立进程实测 exit=139）；
//      * ExecKernelNodeSetParams：params=NULL（官方直接解引用 → exit=139）；
//      * SetAttribute：value=NULL（官方直接解引用 → exit=139）。
//    这些属「伪造句柄 / 两个同时非法且官方崩」类 —— 本文件只测两侧都不崩的
//    路径；我们对这些路径的行为（回 1 / 直通驱动）记录在 SA-0064.md。
// 2. **成功路径**（任务书 §四 的 PM 决策）：官方 runtime 对 func 做内部
//    stub→句柄转换（实测：合法原始 CUfunction 喂官方也回 400），纯 g++ 造不出
//    「官方认可的 func」→ AddKernelNode/ExecSetParams 成功路径不进单测；
//    驱动层成功路径已用 PTX 夹具在探针里验证（SA-0064.md §六）。
// 3. **图的全链**（ISSUE-0007：harness 双段段错误）不进差分；本文件也不串
//    「建节点 → launch」的链（launch 需要官方认可的 func，造不出）。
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

// ── 这 7 个符号的函数指针类型（**显式**写，不用 decltype）──────────────────
using GraphAddKernelNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                             const cudaGraphNode_t*, size_t,
                                             const struct cudaKernelNodeParams*);
using GraphKernelNodeGetParamsFn =
    cudaError_t (*)(cudaGraphNode_t, struct cudaKernelNodeParams*);
using GraphKernelNodeSetParamsFn =
    cudaError_t (*)(cudaGraphNode_t, const struct cudaKernelNodeParams*);
using GraphExecKernelNodeSetParamsFn =
    cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, const struct cudaKernelNodeParams*);
using GraphKernelNodeGetAttributeFn =
    cudaError_t (*)(cudaGraphNode_t, cudaKernelNodeAttrID, cudaKernelNodeAttrValue*);
using GraphKernelNodeSetAttributeFn =
    cudaError_t (*)(cudaGraphNode_t, cudaKernelNodeAttrID, const cudaKernelNodeAttrValue*);
using GraphKernelNodeCopyAttributesFn = cudaError_t (*)(cudaGraphNode_t, cudaGraphNode_t);

// 结构体转换钩子（产物导出，dlsym 取；任务书 §四 的「结构体 round-trip」）。
using ParamsToDriverFn = void (*)(const struct cudaKernelNodeParams*, CUDA_KERNEL_NODE_PARAMS_v2*);
using ParamsFromDriverFn =
    void (*)(const CUDA_KERNEL_NODE_PARAMS_v2*, struct cudaKernelNodeParams*);

// 夹具（两侧都用同一侧的）。
using SetDeviceFn = cudaError_t (*)(int);
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);
using GraphCreateFn = cudaError_t (*)(cudaGraph_t*, unsigned int);
using GraphDestroyFn = cudaError_t (*)(cudaGraph_t);
using GraphAddEmptyNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                            const cudaGraphNode_t*, size_t);
using GraphInstantiateFn = cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
using GraphExecDestroyFn = cudaError_t (*)(cudaGraphExec_t);
using GraphLaunchFn = cudaError_t (*)(cudaGraphExec_t, cudaStream_t);
using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
using StreamSyncFn = cudaError_t (*)(cudaStream_t);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
using LocalCountFn = unsigned long long (*)(void);

// 这 7 个符号（产物级检查 + 计数口径）。
const char* const kSevenSymbols[] = {
    "cudaGraphAddKernelNode",
    "cudaGraphKernelNodeGetParams",
    "cudaGraphKernelNodeSetParams",
    "cudaGraphExecKernelNodeSetParams",
    "cudaGraphKernelNodeGetAttribute",
    "cudaGraphKernelNodeSetAttribute",
    "cudaGraphKernelNodeCopyAttributes",
};

// 官方实测（2026-12-05，CUDA 13.0 · RTX 4070 Laptop sm_89）的行为常量。
// 完整实测表：docs/reports/surface/SA-0064.md。
constexpr int kSuccess = 0;
constexpr int kInvalidValue = 1;               // cudaErrorInvalidValue
constexpr int kInvalidDeviceFunction = 98;     // cudaErrorInvalidDeviceFunction（官方对
                                               // func==NULL 的自校验码；**驱动没有这个码**）
constexpr int kDeviceUninitialized = 201;      // cudaErrorDeviceUninitialized

// attribute ID 映射表（runtime ↔ driver 逐值相同；static_assert 在 graph_a3b.cc）。
struct AttrPair {
  const char* name;
  cudaKernelNodeAttrID rt;
  CUkernelNodeAttrID drv;
};
const AttrPair kAttrPairs[] = {
    {"Ignore", cudaLaunchAttributeIgnore, CU_LAUNCH_ATTRIBUTE_IGNORE},
    {"AccessPolicyWindow", cudaLaunchAttributeAccessPolicyWindow,
     CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW},
    {"Cooperative", cudaLaunchAttributeCooperative, CU_LAUNCH_ATTRIBUTE_COOPERATIVE},
    {"SynchronizationPolicy", cudaLaunchAttributeSynchronizationPolicy,
     CU_LAUNCH_ATTRIBUTE_SYNCHRONIZATION_POLICY},
    {"ClusterDimension", cudaLaunchAttributeClusterDimension,
     CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION},
    {"ClusterSchedulingPolicyPreference", cudaLaunchAttributeClusterSchedulingPolicyPreference,
     CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE},
    {"ProgrammaticStreamSerialization", cudaLaunchAttributeProgrammaticStreamSerialization,
     CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION},
    {"ProgrammaticEvent", cudaLaunchAttributeProgrammaticEvent,
     CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT},
    {"Priority", cudaLaunchAttributePriority, CU_LAUNCH_ATTRIBUTE_PRIORITY},
    {"MemSyncDomainMap", cudaLaunchAttributeMemSyncDomainMap,
     CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN_MAP},
    {"MemSyncDomain", cudaLaunchAttributeMemSyncDomain, CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN},
    {"PreferredClusterDimension", cudaLaunchAttributePreferredClusterDimension,
     CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION},
    {"LaunchCompletionEvent", cudaLaunchAttributeLaunchCompletionEvent,
     CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT},
    {"DeviceUpdatableKernelNode", cudaLaunchAttributeDeviceUpdatableKernelNode,
     CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE},
    {"PreferredSharedMemoryCarveout", cudaLaunchAttributePreferredSharedMemoryCarveout,
     CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT},
    {"NvlinkUtilCentricScheduling", cudaLaunchAttributeNvlinkUtilCentricScheduling,
     CU_LAUNCH_ATTRIBUTE_NVLINK_UTIL_CENTRIC_SCHEDULING},
};

// ── 「一侧」的完整符号集 ───────────────────────────────────────────────────
struct Side {
  const char* name = "";
  // 7 个目标符号。
  GraphAddKernelNodeFn graph_add_kernel_node = nullptr;
  GraphKernelNodeGetParamsFn graph_kernel_node_get_params = nullptr;
  GraphKernelNodeSetParamsFn graph_kernel_node_set_params = nullptr;
  GraphExecKernelNodeSetParamsFn graph_exec_kernel_node_set_params = nullptr;
  GraphKernelNodeGetAttributeFn graph_kernel_node_get_attribute = nullptr;
  GraphKernelNodeSetAttributeFn graph_kernel_node_set_attribute = nullptr;
  GraphKernelNodeCopyAttributesFn graph_kernel_node_copy_attributes = nullptr;
  // 夹具。
  SetDeviceFn set_device = nullptr;
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  GraphCreateFn graph_create = nullptr;
  GraphDestroyFn graph_destroy = nullptr;
  GraphAddEmptyNodeFn graph_add_empty_node = nullptr;
  GraphInstantiateFn graph_instantiate = nullptr;
  GraphExecDestroyFn graph_exec_destroy = nullptr;
  GraphLaunchFn graph_launch = nullptr;
  StreamCreateFn stream_create = nullptr;
  StreamSyncFn stream_sync = nullptr;
  StreamDestroyFn stream_destroy = nullptr;
  bool ok = false;
};

#define OC_LOAD_SIDE(side, loader)                                                          \
  side.graph_add_kernel_node = loader<GraphAddKernelNodeFn>("cudaGraphAddKernelNode");      \
  side.graph_kernel_node_get_params =                                                       \
      loader<GraphKernelNodeGetParamsFn>("cudaGraphKernelNodeGetParams");                   \
  side.graph_kernel_node_set_params =                                                       \
      loader<GraphKernelNodeSetParamsFn>("cudaGraphKernelNodeSetParams");                   \
  side.graph_exec_kernel_node_set_params =                                                  \
      loader<GraphExecKernelNodeSetParamsFn>("cudaGraphExecKernelNodeSetParams");           \
  side.graph_kernel_node_get_attribute =                                                    \
      loader<GraphKernelNodeGetAttributeFn>("cudaGraphKernelNodeGetAttribute");             \
  side.graph_kernel_node_set_attribute =                                                    \
      loader<GraphKernelNodeSetAttributeFn>("cudaGraphKernelNodeSetAttribute");             \
  side.graph_kernel_node_copy_attributes =                                                  \
      loader<GraphKernelNodeCopyAttributesFn>("cudaGraphKernelNodeCopyAttributes");         \
  side.set_device = loader<SetDeviceFn>("cudaSetDevice");                                   \
  side.malloc_fn = loader<MallocFn>("cudaMalloc");                                          \
  side.free_fn = loader<FreeFn>("cudaFree");                                                \
  side.graph_create = loader<GraphCreateFn>("cudaGraphCreate");                             \
  side.graph_destroy = loader<GraphDestroyFn>("cudaGraphDestroy");                          \
  side.graph_add_empty_node = loader<GraphAddEmptyNodeFn>("cudaGraphAddEmptyNode");         \
  side.graph_instantiate = loader<GraphInstantiateFn>("cudaGraphInstantiate");              \
  side.graph_exec_destroy = loader<GraphExecDestroyFn>("cudaGraphExecDestroy");             \
  side.graph_launch = loader<GraphLaunchFn>("cudaGraphLaunch");                             \
  side.stream_create = loader<StreamCreateFn>("cudaStreamCreate");                          \
  side.stream_sync = loader<StreamSyncFn>("cudaStreamSynchronize");                         \
  side.stream_destroy = loader<StreamDestroyFn>("cudaStreamDestroy");

Side LoadOfficial() {
  Side s;
  s.name = "官方";
  OC_LOAD_SIDE(s, OfficialSymbol)
  s.ok = s.graph_add_kernel_node && s.graph_kernel_node_get_params &&
         s.graph_kernel_node_set_params && s.graph_exec_kernel_node_set_params &&
         s.graph_kernel_node_get_attribute && s.graph_kernel_node_set_attribute &&
         s.graph_kernel_node_copy_attributes && s.set_device && s.malloc_fn && s.free_fn &&
         s.graph_create && s.graph_destroy && s.graph_add_empty_node && s.graph_instantiate &&
         s.graph_exec_destroy && s.graph_launch && s.stream_create && s.stream_sync &&
         s.stream_destroy;
  return s;
}

Side LoadOurs() {
  Side s;
  s.name = "我们";
  OC_LOAD_SIDE(s, ProductSymbol)
  s.ok = s.graph_add_kernel_node && s.graph_kernel_node_get_params &&
         s.graph_kernel_node_set_params && s.graph_exec_kernel_node_set_params &&
         s.graph_kernel_node_get_attribute && s.graph_kernel_node_set_attribute &&
         s.graph_kernel_node_copy_attributes && s.set_device && s.malloc_fn && s.free_fn &&
         s.graph_create && s.graph_destroy && s.graph_add_empty_node && s.graph_instantiate &&
         s.graph_exec_destroy && s.graph_launch && s.stream_create && s.stream_sync &&
         s.stream_destroy;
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

// 每个行为测试的标准前置（产物 + 改名副本 + runtime 初始化）。
// 返回 nullptr = 两侧就绪；否则 = 应跳过的原因（调用方用 SKIP_TEST 报）。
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
  if (!official->ok || !ours->ok) {
    return "某一侧符号不全";
  }
  return nullptr;
}

// ── params 夹具 ─────────────────────────────────────────────────────────────
//
// ⚠ 不用 memset：cudaKernelNodeParams 含 dim3（带构造函数）→ -Wclass-memaccess。
// 逐字段赋值（哨兵值逐个可区分 —— round-trip 比较才有意义）。
cudaKernelNodeParams MakeSentinelParams() {
  cudaKernelNodeParams p = {};
  p.func = reinterpret_cast<void*>(0x1234);  // 仅占位（转换测试不过驱动）
  p.gridDim = dim3(11, 22, 33);
  p.blockDim = dim3(44, 55, 66);
  p.sharedMemBytes = 777;
  p.kernelParams = reinterpret_cast<void**>(0xAAAA);
  p.extra = reinterpret_cast<void**>(0xBBBB);
  return p;
}

cudaKernelNodeParams MakeNullFuncParams() {
  cudaKernelNodeParams p = {};
  p.func = nullptr;
  p.gridDim = dim3(2, 3, 4);
  p.blockDim = dim3(5, 6, 7);
  p.sharedMemBytes = 123;
  return p;
}

// 哨兵是否原样保持（逐字段；指针比较用 EXPECT_TRUE —— Describe 不支持指针）。
bool ParamsSentinelKept(const cudaKernelNodeParams& p) {
  return p.func == reinterpret_cast<void*>(0x1234) && p.gridDim.x == 11 && p.gridDim.y == 22 &&
         p.gridDim.z == 33 && p.blockDim.x == 44 && p.blockDim.y == 55 && p.blockDim.z == 66 &&
         p.sharedMemBytes == 777 &&
         p.kernelParams == reinterpret_cast<void**>(0xAAAA) &&
         p.extra == reinterpret_cast<void**>(0xBBBB);
}

// 建一张图 + 一个空节点（真句柄；两侧都用自己那一侧的夹具）。
// 返回图句柄；节点经 out_node 带出（可为 nullptr）。
cudaGraph_t MakeGraphWithEmpty(const Side& s, cudaGraphNode_t* out_node) {
  cudaGraph_t graph = nullptr;
  if (s.graph_create(&graph, 0) != cudaSuccess) {
    return nullptr;
  }
  cudaGraphNode_t node = nullptr;
  if (s.graph_add_empty_node(&node, graph, nullptr, 0) != cudaSuccess) {
    s.graph_destroy(graph);
    return nullptr;
  }
  if (out_node != nullptr) {
    *out_node = node;
  }
  return graph;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 7 个符号必须是【强定义】（T），不是弱桩（W）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3b, ProductExportsSevenStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kSevenSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// ── 产物**不得**在链接期引用驱动 API（本批 dlsym 的 7 个驱动符号）──────────
TEST(GraphA3b, ProductHasNoLinkTimeDriverDependency) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  // ⚠ 4 个 params 系是 **_v2**（cuda.h:160-163 重命名表 + 导出表核对）；
  //   3 个 attribute 系无 _v2（导出表实测基名即当前形态）。
  const char* const driver_symbols[] = {
      "cuGraphAddKernelNode_v2",
      "cuGraphKernelNodeGetParams_v2",
      "cuGraphKernelNodeSetParams_v2",
      "cuGraphExecKernelNodeSetParams_v2",
      "cuGraphKernelNodeGetAttribute",
      "cuGraphKernelNodeSetAttribute",
      "cuGraphKernelNodeCopyAttributes",
  };
  for (const char* symbol : driver_symbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 观测钩子：证明走的是本地路径（驱动直通 + 转换），不是转发
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3b, LocalImplementationIsUsed) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  LocalCountFn count = ProductSymbol<LocalCountFn>("opencuda_cudart_graph_a3b_local_count");
  ASSERT_TRUE(count != nullptr);

  // 7 个入口各一次「不改状态」的调用（全 NULL 入参 → 全部回错误码）→ +7。
  const unsigned long long before = count();
  cudaKernelNodeParams null_func_params = MakeNullFuncParams();
  EXPECT_EQ(static_cast<int>(ours.graph_add_kernel_node(nullptr, nullptr, nullptr, 0, nullptr)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.graph_kernel_node_get_params(nullptr, nullptr)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.graph_kernel_node_set_params(nullptr, nullptr)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.graph_exec_kernel_node_set_params(nullptr, nullptr, nullptr)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(
                ours.graph_kernel_node_get_attribute(nullptr, cudaLaunchAttributeIgnore, nullptr)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(
                ours.graph_kernel_node_set_attribute(nullptr, cudaLaunchAttributeIgnore, nullptr)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.graph_kernel_node_copy_attributes(nullptr, nullptr)),
            kInvalidValue);
  EXPECT_EQ(count(), before + 7);
  (void)null_func_params;
}

// ════════════════════════════════════════════════════════════════════════════
// cudaGraphAddKernelNode：错误路径矩阵（任务书 §七「两个参数同时非法」）
// ════════════════════════════════════════════════════════════════════════════
//
// 官方实测的校验顺序（SA-0064.md §四.1）：
//   params NULL → 1（先于 func）；func NULL → 98（先于图/出参校验）。
// func 非 NULL 但非法 → 官方段错误（不进本文件，见文件头）。
TEST(GraphA3b, AddKernelNodeErrorPathsMatchOfficial) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    // ① params NULL + 新图 → 1（出参不写）。
    {
      cudaGraph_t graph = MakeGraphWithEmpty(s, nullptr);
      ASSERT_TRUE(graph != nullptr);
      cudaGraphNode_t node = reinterpret_cast<cudaGraphNode_t>(0xABCD);
      const int rc = static_cast<int>(s.graph_add_kernel_node(&node, graph, nullptr, 0, nullptr));
      EXPECT_EQ(rc, kInvalidValue);
      EXPECT_TRUE(node == reinterpret_cast<cudaGraphNode_t>(0xABCD));  // 出参不写
      s.graph_destroy(graph);
    }
    // ② params NULL + 图 NULL（两个同时非法）→ 1。
    {
      const int rc = static_cast<int>(s.graph_add_kernel_node(nullptr, nullptr, nullptr, 0,
                                                               nullptr));
      EXPECT_EQ(rc, kInvalidValue);
    }
    // ③ func NULL + 新图 → 98（出参不写）。
    {
      cudaGraph_t graph = MakeGraphWithEmpty(s, nullptr);
      ASSERT_TRUE(graph != nullptr);
      cudaKernelNodeParams p = MakeNullFuncParams();
      cudaGraphNode_t node = reinterpret_cast<cudaGraphNode_t>(0xABCD);
      const int rc = static_cast<int>(s.graph_add_kernel_node(&node, graph, nullptr, 0, &p));
      EXPECT_EQ(rc, kInvalidDeviceFunction);
      EXPECT_TRUE(node == reinterpret_cast<cudaGraphNode_t>(0xABCD));
      s.graph_destroy(graph);
    }
    // ④ func NULL + **带节点的图** → 98（官方实测：图内容不影响该码）。
    {
      cudaGraphNode_t empty = nullptr;
      cudaGraph_t graph = MakeGraphWithEmpty(s, &empty);
      ASSERT_TRUE(graph != nullptr);
      cudaKernelNodeParams p = MakeNullFuncParams();
      cudaGraphNode_t node = reinterpret_cast<cudaGraphNode_t>(0xABCD);
      const int rc = static_cast<int>(s.graph_add_kernel_node(&node, graph, nullptr, 0, &p));
      EXPECT_EQ(rc, kInvalidDeviceFunction);
      EXPECT_TRUE(node == reinterpret_cast<cudaGraphNode_t>(0xABCD));
      s.graph_destroy(graph);
    }
    // ⑤ func NULL + 图 NULL（两个同时非法）→ 98。
    {
      cudaKernelNodeParams p = MakeNullFuncParams();
      const int rc = static_cast<int>(s.graph_add_kernel_node(nullptr, nullptr, nullptr, 0, &p));
      EXPECT_EQ(rc, kInvalidDeviceFunction);
    }
    // ⑥ 出参 NULL + func NULL（两个同时非法）→ 98。
    {
      cudaGraph_t graph = MakeGraphWithEmpty(s, nullptr);
      ASSERT_TRUE(graph != nullptr);
      cudaKernelNodeParams p = MakeNullFuncParams();
      const int rc = static_cast<int>(s.graph_add_kernel_node(nullptr, graph, nullptr, 0, &p));
      EXPECT_EQ(rc, kInvalidDeviceFunction);
      s.graph_destroy(graph);
    }
    // ⑦ func NULL + gridDim=0（校验顺序参考：func 先于 grid）→ 98。
    {
      cudaGraph_t graph = MakeGraphWithEmpty(s, nullptr);
      ASSERT_TRUE(graph != nullptr);
      cudaKernelNodeParams p = MakeNullFuncParams();
      p.gridDim = dim3(0, 0, 0);
      const int rc = static_cast<int>(s.graph_add_kernel_node(nullptr, graph, nullptr, 0, &p));
      EXPECT_EQ(rc, kInvalidDeviceFunction);
      s.graph_destroy(graph);
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// cudaGraphKernelNodeGetParams：错误路径（官方全回 1；失败不写出参）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3b, GetParamsErrorPathsMatchOfficial) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    // ① node NULL → 1。
    {
      cudaKernelNodeParams p = MakeSentinelParams();
      EXPECT_EQ(static_cast<int>(s.graph_kernel_node_get_params(nullptr, &p)), kInvalidValue);
      EXPECT_TRUE(ParamsSentinelKept(p));  // 失败不写出参
    }
    // ② 出参 NULL（真空节点）→ 1。
    {
      cudaGraphNode_t empty = nullptr;
      cudaGraph_t graph = MakeGraphWithEmpty(s, &empty);
      ASSERT_TRUE(graph != nullptr);
      EXPECT_EQ(static_cast<int>(s.graph_kernel_node_get_params(empty, nullptr)), kInvalidValue);
      s.graph_destroy(graph);
    }
    // ③ 双 NULL → 1。
    {
      EXPECT_EQ(static_cast<int>(s.graph_kernel_node_get_params(nullptr, nullptr)),
                kInvalidValue);
    }
    // ④ 非 kernel 节点（空节点）+ 哨兵出参 → 1 且出参不写。
    {
      cudaGraphNode_t empty = nullptr;
      cudaGraph_t graph = MakeGraphWithEmpty(s, &empty);
      ASSERT_TRUE(graph != nullptr);
      cudaKernelNodeParams p = MakeSentinelParams();
      EXPECT_EQ(static_cast<int>(s.graph_kernel_node_get_params(empty, &p)), kInvalidValue);
      EXPECT_TRUE(ParamsSentinelKept(p));
      s.graph_destroy(graph);
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// cudaGraphKernelNodeSetParams：错误路径（func 守卫先于节点校验 → 98）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3b, SetParamsErrorPathsMatchOfficial) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    // ① node NULL + params(func NULL) → 98（func 校验先于节点句柄）。
    {
      cudaKernelNodeParams p = MakeNullFuncParams();
      EXPECT_EQ(static_cast<int>(s.graph_kernel_node_set_params(nullptr, &p)),
                kInvalidDeviceFunction);
    }
    // ② params NULL（真空节点）→ 1。
    {
      cudaGraphNode_t empty = nullptr;
      cudaGraph_t graph = MakeGraphWithEmpty(s, &empty);
      ASSERT_TRUE(graph != nullptr);
      EXPECT_EQ(static_cast<int>(s.graph_kernel_node_set_params(empty, nullptr)), kInvalidValue);
      s.graph_destroy(graph);
    }
    // ③ 双 NULL → 1。
    {
      EXPECT_EQ(static_cast<int>(s.graph_kernel_node_set_params(nullptr, nullptr)),
                kInvalidValue);
    }
    // ④ 空节点（非 kernel）+ params(func NULL) → 98（func 校验先于节点类型）。
    {
      cudaGraphNode_t empty = nullptr;
      cudaGraph_t graph = MakeGraphWithEmpty(s, &empty);
      ASSERT_TRUE(graph != nullptr);
      cudaKernelNodeParams p = MakeNullFuncParams();
      EXPECT_EQ(static_cast<int>(s.graph_kernel_node_set_params(empty, &p)),
                kInvalidDeviceFunction);
      s.graph_destroy(graph);
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// cudaGraphExecKernelNodeSetParams：错误路径（含「launch 之后」场景）
// ════════════════════════════════════════════════════════════════════════════
//
// 官方实测（SA-0064.md §四.3）：exec NULL / node NULL / 双 NULL / 真 exec +
// 真节点（launch 前后都是）+ func NULL → 全部 98。
// ⚠ params NULL 时官方段错误（不进本文件）。
TEST(GraphA3b, ExecSetParamsErrorPathsMatchOfficial) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaKernelNodeParams p = MakeNullFuncParams();

    // ① exec NULL + 真节点 → 98。
    {
      cudaGraphNode_t empty = nullptr;
      cudaGraph_t graph = MakeGraphWithEmpty(s, &empty);
      ASSERT_TRUE(graph != nullptr);
      EXPECT_EQ(static_cast<int>(s.graph_exec_kernel_node_set_params(nullptr, empty, &p)),
                kInvalidDeviceFunction);
      s.graph_destroy(graph);
    }
    // ② 真 exec + node NULL → 98。
    {
      cudaGraph_t graph = MakeGraphWithEmpty(s, nullptr);
      ASSERT_TRUE(graph != nullptr);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_instantiate(&exec, graph, 0)), kSuccess);
      EXPECT_EQ(static_cast<int>(s.graph_exec_kernel_node_set_params(exec, nullptr, &p)),
                kInvalidDeviceFunction);
      s.graph_exec_destroy(exec);
      s.graph_destroy(graph);
    }
    // ③ 双 NULL → 98。
    {
      EXPECT_EQ(static_cast<int>(s.graph_exec_kernel_node_set_params(nullptr, nullptr, &p)),
                kInvalidDeviceFunction);
    }
    // ④ 真 exec + 真节点（空节点）+ func NULL → 98。
    {
      cudaGraphNode_t empty = nullptr;
      cudaGraph_t graph = MakeGraphWithEmpty(s, &empty);
      ASSERT_TRUE(graph != nullptr);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_instantiate(&exec, graph, 0)), kSuccess);
      EXPECT_EQ(static_cast<int>(s.graph_exec_kernel_node_set_params(exec, empty, &p)),
                kInvalidDeviceFunction);
      s.graph_exec_destroy(exec);
      s.graph_destroy(graph);
    }
    // ⑤ **launch 之后**（任务书 §七 场景）：空图实例化 → launch → sync →
    //    再对源图节点做 exec 更新 → 98（与 launch 前同码）。
    {
      cudaGraphNode_t empty = nullptr;
      cudaGraph_t graph = MakeGraphWithEmpty(s, &empty);
      ASSERT_TRUE(graph != nullptr);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_instantiate(&exec, graph, 0)), kSuccess);
      cudaStream_t stream = nullptr;
      ASSERT_EQ(static_cast<int>(s.stream_create(&stream)), kSuccess);
      ASSERT_EQ(static_cast<int>(s.graph_launch(exec, stream)), kSuccess);
      ASSERT_EQ(static_cast<int>(s.stream_sync(stream)), kSuccess);  // 异步入队必须同步（§九.4 教训）
      EXPECT_EQ(static_cast<int>(s.graph_exec_kernel_node_set_params(exec, empty, &p)),
                kInvalidDeviceFunction);
      s.stream_destroy(stream);
      s.graph_exec_destroy(exec);
      s.graph_destroy(graph);
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// attribute 三件套：错误路径 + 16 个 attr ID 的行为验证（枚举映射 round-trip）
// ════════════════════════════════════════════════════════════════════════════
//
// 官方实测（SA-0064.md §四.4/§四.5）：Get/Set/Copy 的错误路径**全部回 1**
// （node NULL / value NULL / 双 NULL / 坏 attr / 非 kernel 节点），与驱动逐项
// 一致 → 纯直通天然同码。16 个 attr ID 逐个两侧同码 = 枚举映射的行为验证
// （枚举值逐值相同已由 graph_a3b.cc 的 static_assert ×16 钉死）。
// ⚠ SetAttribute 的 value=NULL 官方段错误（不进本文件）。
TEST(GraphA3b, AttributeTriadErrorPathsMatchOfficial) {
  Side official;
  Side ours;
  if (const char* oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    // 公共夹具：一张图 + 一个空节点（非 kernel 节点 → attribute 操作全回 1）。
    cudaGraphNode_t empty = nullptr;
    cudaGraph_t graph = MakeGraphWithEmpty(s, &empty);
    ASSERT_TRUE(graph != nullptr);
    cudaGraphNode_t empty2 = nullptr;
    cudaGraph_t graph2 = MakeGraphWithEmpty(s, &empty2);
    ASSERT_TRUE(graph2 != nullptr);

    // ① GetAttribute：NULL / 坏 attr / 空节点 × 16 个 ID。
    for (const AttrPair& a : kAttrPairs) {
      cudaKernelNodeAttrValue v = {};
      // 哨兵：逐字节 0xCD（值联合体是 POD union，可 memset）。
      std::memset(&v, 0xCD, sizeof(v));
      EXPECT_EQ(static_cast<int>(s.graph_kernel_node_get_attribute(nullptr, a.rt, &v)),
                kInvalidValue);
      EXPECT_EQ(static_cast<int>(s.graph_kernel_node_get_attribute(empty, a.rt, nullptr)),
                kInvalidValue);
      EXPECT_EQ(static_cast<int>(
                    s.graph_kernel_node_get_attribute(nullptr, a.rt, nullptr)),
                kInvalidValue);
      EXPECT_EQ(static_cast<int>(s.graph_kernel_node_get_attribute(empty, a.rt, &v)),
                kInvalidValue);
      // 失败不写出参（哨兵原样保持）。
      bool kept = true;
      for (size_t i = 0; i < sizeof(v); ++i) {
        if (reinterpret_cast<unsigned char*>(&v)[i] != 0xCD) {
          kept = false;
          break;
        }
      }
      EXPECT_TRUE(kept);
    }
    // 坏 attr（99，两侧同码）。
    {
      cudaKernelNodeAttrValue v = {};
      EXPECT_EQ(static_cast<int>(
                    s.graph_kernel_node_get_attribute(empty, static_cast<cudaKernelNodeAttrID>(99),
                                                      &v)),
                kInvalidValue);
    }

    // ② SetAttribute：NULL node / 空节点 / 坏 attr × 16 个 ID（value 非 NULL）。
    for (const AttrPair& a : kAttrPairs) {
      cudaKernelNodeAttrValue v = {};
      v.cooperative = 1;
      EXPECT_EQ(static_cast<int>(s.graph_kernel_node_set_attribute(nullptr, a.rt, &v)),
                kInvalidValue);
      EXPECT_EQ(static_cast<int>(s.graph_kernel_node_set_attribute(empty, a.rt, &v)),
                kInvalidValue);
    }
    {
      cudaKernelNodeAttrValue v = {};
      EXPECT_EQ(static_cast<int>(
                    s.graph_kernel_node_set_attribute(empty,
                                                      static_cast<cudaKernelNodeAttrID>(99), &v)),
                kInvalidValue);
    }

    // ③ CopyAttributes：四种组合全回 1。
    EXPECT_EQ(static_cast<int>(s.graph_kernel_node_copy_attributes(nullptr, nullptr)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_kernel_node_copy_attributes(nullptr, empty)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_kernel_node_copy_attributes(empty, nullptr)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_kernel_node_copy_attributes(empty, empty2)),
              kInvalidValue);

    s.graph_destroy(graph);
    s.graph_destroy(graph2);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 结构体转换 round-trip（任务书 §四：runtime 56B → 驱动 72B → runtime 56B）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3b, KernelNodeParamsConversionRoundtrip) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }
  ParamsToDriverFn to_driver =
      ProductSymbol<ParamsToDriverFn>("opencuda_cudart_graph_a3b_params_to_driver");
  ParamsFromDriverFn from_driver =
      ProductSymbol<ParamsFromDriverFn>("opencuda_cudart_graph_a3b_params_from_driver");
  ASSERT_TRUE(to_driver != nullptr);
  ASSERT_TRUE(from_driver != nullptr);

  // ① 哨兵值 round-trip：逐字段可区分 → 转换不串字段。
  {
    const cudaKernelNodeParams src = MakeSentinelParams();
    CUDA_KERNEL_NODE_PARAMS_v2 dst;
    std::memset(&dst, 0xAA, sizeof(dst));  // 驱动结构体是 POD（无构造函数）→ 可 memset
    to_driver(&src, &dst);
    // 入向：前 10 个字段逐一相等 + kern/ctx 置 NULL。
    EXPECT_TRUE(dst.func == reinterpret_cast<CUfunction>(src.func));
    EXPECT_EQ(dst.gridDimX, 11u);
    EXPECT_EQ(dst.gridDimY, 22u);
    EXPECT_EQ(dst.gridDimZ, 33u);
    EXPECT_EQ(dst.blockDimX, 44u);
    EXPECT_EQ(dst.blockDimY, 55u);
    EXPECT_EQ(dst.blockDimZ, 66u);
    EXPECT_EQ(dst.sharedMemBytes, 777u);
    EXPECT_TRUE(dst.kernelParams == src.kernelParams);
    EXPECT_TRUE(dst.extra == src.extra);
    EXPECT_TRUE(dst.kern == nullptr);  // runtime 无此字段 → 置 NULL
    EXPECT_TRUE(dst.ctx == nullptr);   // NULL = 当前上下文
    // 出向：round-trip 后逐字段相等。
    cudaKernelNodeParams back = {};
    from_driver(&dst, &back);
    EXPECT_TRUE(back.func == src.func);
    EXPECT_EQ(back.gridDim.x, src.gridDim.x);
    EXPECT_EQ(back.gridDim.y, src.gridDim.y);
    EXPECT_EQ(back.gridDim.z, src.gridDim.z);
    EXPECT_EQ(back.blockDim.x, src.blockDim.x);
    EXPECT_EQ(back.blockDim.y, src.blockDim.y);
    EXPECT_EQ(back.blockDim.z, src.blockDim.z);
    EXPECT_EQ(back.sharedMemBytes, src.sharedMemBytes);
    EXPECT_TRUE(back.kernelParams == src.kernelParams);
    EXPECT_TRUE(back.extra == src.extra);
  }

  // ② 部分填充 round-trip（常见形态：只填 func/grid/block，其余留零）。
  //    ⚠ dim3 的默认构造是 (1,1,1) → `= {}` 不会把 grid/block 清零，必须显式给。
  {
    cudaKernelNodeParams src = {};
    src.func = reinterpret_cast<void*>(0x5678);
    src.gridDim = dim3(7, 0, 0);
    src.blockDim = dim3(32, 0, 0);
    CUDA_KERNEL_NODE_PARAMS_v2 dst;
    std::memset(&dst, 0xAA, sizeof(dst));
    to_driver(&src, &dst);
    EXPECT_EQ(dst.gridDimX, 7u);
    EXPECT_EQ(dst.gridDimY, 0u);
    EXPECT_EQ(dst.gridDimZ, 0u);
    EXPECT_EQ(dst.blockDimX, 32u);
    EXPECT_EQ(dst.blockDimY, 0u);
    EXPECT_EQ(dst.blockDimZ, 0u);
    EXPECT_EQ(dst.sharedMemBytes, 0u);
    EXPECT_TRUE(dst.kernelParams == nullptr);
    EXPECT_TRUE(dst.extra == nullptr);
    EXPECT_TRUE(dst.kern == nullptr);
    EXPECT_TRUE(dst.ctx == nullptr);
    cudaKernelNodeParams back = {};
    back.func = reinterpret_cast<void*>(0x9999);  // 脏初值 → 验证出向真写了
    from_driver(&dst, &back);
    EXPECT_TRUE(back.func == src.func);
    EXPECT_EQ(back.gridDim.x, 7u);
    EXPECT_EQ(back.blockDim.x, 32u);
    EXPECT_EQ(back.sharedMemBytes, 0u);
  }

  // ③ 尺寸事实（与 graph_a3b.cc 的 static_assert 同源；这里再验一次运行时值）。
  EXPECT_EQ(sizeof(cudaKernelNodeParams), 56u);
  EXPECT_EQ(sizeof(CUDA_KERNEL_NODE_PARAMS_v2), 72u);
  EXPECT_EQ(sizeof(CUDA_KERNEL_NODE_PARAMS_v3), 72u);
}

// ════════════════════════════════════════════════════════════════════════════
// attribute 枚举映射：16 个 ID 逐值相同（运行时复核；编译期已 static_assert）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3b, AttributeEnumMappingIsIdentity) {
  for (const AttrPair& a : kAttrPairs) {
    EXPECT_EQ(static_cast<int>(a.rt), static_cast<int>(a.drv));
  }
  // 值联合体两侧同尺寸（64B）；attr ID 枚举同尺寸（4B）。
  EXPECT_EQ(sizeof(cudaKernelNodeAttrValue), 64u);
  EXPECT_EQ(sizeof(CUkernelNodeAttrValue), 64u);
  EXPECT_EQ(sizeof(cudaKernelNodeAttrID), 4u);
  EXPECT_EQ(sizeof(CUkernelNodeAttrID), 4u);
}
