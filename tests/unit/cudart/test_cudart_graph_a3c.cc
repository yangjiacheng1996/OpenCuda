// OpenCuda · 单元测试 · libcudart「图族 A3c：exec 更新 + 通用 setter + 内存节点」
// （7 个符号）
//
// 任务：T-m7-graph-a3c-exec-update-mem-nodes · SA-0065
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 与 A1/A2b 同一判据：**行为完全一致**（返回码逐字相等、出参写入语义一致、
// 结构体 round-trip 读回一致），外加四条**行为级**验收（任务书 §六）：
//   * 内存节点：AddMemAllocNode → dptr 在 **Add 时**就被填（官方实测），且
//     instantiate + launch 后仍可读回（memset_async + cudaMemcpy 逐字节）；
//   * ExecUpdate：拓扑相同/参数不同/拓扑变化/类型变化的返回码与 resultInfo
//     回传（errorNode 指向**新图**里类型不匹配的节点；拓扑变化时两个节点字段
//     都是 NULL）；错误码 **910**（不是上游提案写的 906）；
//   * GraphNodeSetParams：memset/host 两类节点的分派正确性 + type=Empty 的
//     no-op 怪癖（图级不校验归属，exec 级校验）；
//   * 所有符号的错误路径（含「两个同时非法」）与官方同码。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 与 test_cudart_graph_a2b.cc 同一手法：从**产物**（我们那份）与**改名副本**
// （官方那份）各 dlsym 一份，同一进程里对同一类输入各做一次 → 比对返回值与
// 出参。⚠ 为什么必须用改名副本：见 cudart_test_support.h。
//
// ⚠ **不伪造句柄**（§9.2.1 第 4 条）：错误路径全部用「合法句柄 + NULL /
// 外来节点 / 类型不匹配」，不构造假指针。
//
// ⚠ **图的全链不进差分**（ISSUE-0007）：本文件是单测不是差分；两侧并排跑
// 完整链条（Add → Instantiate → Launch → Sync）是单测的既有做法（A1/A2b
// 同款），崩溃路径一律不碰。
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 改名副本 / 产物没准备好 → SKIP（不是失败）；理由同 cudart_test_support.h。
// GPU 单测要拿 /tmp/opencuda-gpu.lock（任务书 §八）。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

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

// ── 7 个目标符号的函数指针类型（**显式**写，与官方声明逐字核对过）──────────
using GraphExecUpdateFn =
    cudaError_t (*)(cudaGraphExec_t, cudaGraph_t, cudaGraphExecUpdateResultInfo*);
using GraphNodeSetParamsFn = cudaError_t (*)(cudaGraphNode_t, struct cudaGraphNodeParams*);
using GraphExecNodeSetParamsFn =
    cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t, struct cudaGraphNodeParams*);
using GraphAddMemAllocNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                               const cudaGraphNode_t*, size_t,
                                               struct cudaMemAllocNodeParams*);
using GraphAddMemFreeNodeFn =
    cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*, size_t, void*);
using GraphMemAllocNodeGetParamsFn =
    cudaError_t (*)(cudaGraphNode_t, struct cudaMemAllocNodeParams*);
// ⚠ 官方声明的出参是 **void***（不是 void**）：当「8 字节输出槽的地址」用
// （cuda_runtime_api.h:11075 逐字核对）。
using GraphMemFreeNodeGetParamsFn = cudaError_t (*)(cudaGraphNode_t, void*);

// 夹具（两侧都用同一侧的）。
using SetDeviceFn = cudaError_t (*)(int);
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);
using MemsetAsyncFn = cudaError_t (*)(void*, int, size_t, cudaStream_t);
using MemcpyFn = cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind);
using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
using StreamSyncFn = cudaError_t (*)(cudaStream_t);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
using GraphCreateFn = cudaError_t (*)(cudaGraph_t*, unsigned int);
using GraphDestroyFn = cudaError_t (*)(cudaGraph_t);
using GraphInstantiateFn = cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
using GraphExecDestroyFn = cudaError_t (*)(cudaGraphExec_t);
using GraphLaunchFn = cudaError_t (*)(cudaGraphExec_t, cudaStream_t);
using GraphAddEmptyNodeFn =
    cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*, size_t);
using GraphAddMemsetNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*,
                                             size_t, const struct cudaMemsetParams*);
using GraphMemsetNodeGetParamsFn = cudaError_t (*)(cudaGraphNode_t, struct cudaMemsetParams*);
using GraphAddHostNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*,
                                           size_t, const struct cudaHostNodeParams*);
using GraphHostNodeGetParamsFn = cudaError_t (*)(cudaGraphNode_t, struct cudaHostNodeParams*);
using MemPoolCreateFn = cudaError_t (*)(cudaMemPool_t*, const struct cudaMemPoolProps*);
using MemPoolDestroyFn = cudaError_t (*)(cudaMemPool_t);
using LocalCountFn = unsigned long long (*)(void);

// 这 7 个符号（产物级检查 + 计数口径）。
const char* const kSevenSymbols[] = {
    "cudaGraphExecUpdate",
    "cudaGraphNodeSetParams",
    "cudaGraphExecNodeSetParams",
    "cudaGraphAddMemAllocNode",
    "cudaGraphAddMemFreeNode",
    "cudaGraphMemAllocNodeGetParams",
    "cudaGraphMemFreeNodeGetParams",
};

// 本批 dlsym 的驱动符号（产物**不得**在链接期引用它们）。
// ⚠ ExecUpdate 的驱动名是 **cuGraphExecUpdate_v2**（cuda.h:158 重命名）；
//   基名 cuGraphExecUpdate 也一并查（产物同样不得引用）。
const char* const kDriverSymbols[] = {
    "cuGraphExecUpdate_v2",
    "cuGraphExecUpdate",
    "cuGraphNodeSetParams",
    "cuGraphExecNodeSetParams",
    "cuGraphAddMemAllocNode",
    "cuGraphAddMemFreeNode",
    "cuGraphMemAllocNodeGetParams",
    "cuGraphMemFreeNodeGetParams",
};

// 官方实测（2026-12-05，CUDA 13.0 · RTX 4070 Laptop sm_89）的行为常量。
// 完整实测表：docs/reports/surface/SA-0065.md。
constexpr int kSuccess = 0;
constexpr int kInvalidValue = 1;  // cudaErrorInvalidValue（本批错误路径几乎全是它）
constexpr int kGraphExecUpdateFailure = 910;  // ⚠ 不是上游提案写的 906（实测两侧同名同值 910）
constexpr int kUpdateSuccess = 0;
constexpr int kUpdateTopologyChanged = 2;
constexpr int kUpdateNodeTypeChanged = 3;

// ── host 回调（静态函数；分派测试用 —— 不需要 launch）──────────────────────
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
  // 7 个目标符号。
  GraphExecUpdateFn graph_exec_update = nullptr;
  GraphNodeSetParamsFn graph_node_set_params = nullptr;
  GraphExecNodeSetParamsFn graph_exec_node_set_params = nullptr;
  GraphAddMemAllocNodeFn graph_add_mem_alloc_node = nullptr;
  GraphAddMemFreeNodeFn graph_add_mem_free_node = nullptr;
  GraphMemAllocNodeGetParamsFn graph_mem_alloc_node_get_params = nullptr;
  GraphMemFreeNodeGetParamsFn graph_mem_free_node_get_params = nullptr;
  // 夹具。
  SetDeviceFn set_device = nullptr;
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  MemsetAsyncFn memset_async = nullptr;
  MemcpyFn memcpy_fn = nullptr;
  StreamCreateFn stream_create = nullptr;
  StreamSyncFn stream_sync = nullptr;
  StreamDestroyFn stream_destroy = nullptr;
  GraphCreateFn graph_create = nullptr;
  GraphDestroyFn graph_destroy = nullptr;
  GraphInstantiateFn graph_instantiate = nullptr;
  GraphExecDestroyFn graph_exec_destroy = nullptr;
  GraphLaunchFn graph_launch = nullptr;
  GraphAddEmptyNodeFn graph_add_empty_node = nullptr;
  GraphAddMemsetNodeFn graph_add_memset_node = nullptr;
  GraphMemsetNodeGetParamsFn graph_memset_node_get_params = nullptr;
  GraphAddHostNodeFn graph_add_host_node = nullptr;
  GraphHostNodeGetParamsFn graph_host_node_get_params = nullptr;
  MemPoolCreateFn mem_pool_create = nullptr;
  MemPoolDestroyFn mem_pool_destroy = nullptr;
  bool ok = false;
};

#define OC_LOAD_SIDE(side, loader)                                                      \
  side.graph_exec_update = loader<GraphExecUpdateFn>("cudaGraphExecUpdate");            \
  side.graph_node_set_params = loader<GraphNodeSetParamsFn>("cudaGraphNodeSetParams");  \
  side.graph_exec_node_set_params =                                                     \
      loader<GraphExecNodeSetParamsFn>("cudaGraphExecNodeSetParams");                   \
  side.graph_add_mem_alloc_node =                                                       \
      loader<GraphAddMemAllocNodeFn>("cudaGraphAddMemAllocNode");                       \
  side.graph_add_mem_free_node =                                                        \
      loader<GraphAddMemFreeNodeFn>("cudaGraphAddMemFreeNode");                         \
  side.graph_mem_alloc_node_get_params =                                                \
      loader<GraphMemAllocNodeGetParamsFn>("cudaGraphMemAllocNodeGetParams");           \
  side.graph_mem_free_node_get_params =                                                 \
      loader<GraphMemFreeNodeGetParamsFn>("cudaGraphMemFreeNodeGetParams");             \
  side.set_device = loader<SetDeviceFn>("cudaSetDevice");                               \
  side.malloc_fn = loader<MallocFn>("cudaMalloc");                                      \
  side.free_fn = loader<FreeFn>("cudaFree");                                            \
  side.memset_async = loader<MemsetAsyncFn>("cudaMemsetAsync");                         \
  side.memcpy_fn = loader<MemcpyFn>("cudaMemcpy");                                      \
  side.stream_create = loader<StreamCreateFn>("cudaStreamCreate");                      \
  side.stream_sync = loader<StreamSyncFn>("cudaStreamSynchronize");                     \
  side.stream_destroy = loader<StreamDestroyFn>("cudaStreamDestroy");                   \
  side.graph_create = loader<GraphCreateFn>("cudaGraphCreate");                         \
  side.graph_destroy = loader<GraphDestroyFn>("cudaGraphDestroy");                      \
  side.graph_instantiate = loader<GraphInstantiateFn>("cudaGraphInstantiate");          \
  side.graph_exec_destroy = loader<GraphExecDestroyFn>("cudaGraphExecDestroy");         \
  side.graph_launch = loader<GraphLaunchFn>("cudaGraphLaunch");                         \
  side.graph_add_empty_node =                                                           \
      loader<GraphAddEmptyNodeFn>("cudaGraphAddEmptyNode");                             \
  side.graph_add_memset_node =                                                          \
      loader<GraphAddMemsetNodeFn>("cudaGraphAddMemsetNode");                           \
  side.graph_memset_node_get_params =                                                   \
      loader<GraphMemsetNodeGetParamsFn>("cudaGraphMemsetNodeGetParams");               \
  side.graph_add_host_node = loader<GraphAddHostNodeFn>("cudaGraphAddHostNode");        \
  side.graph_host_node_get_params =                                                     \
      loader<GraphHostNodeGetParamsFn>("cudaGraphHostNodeGetParams");                   \
  side.mem_pool_create = loader<MemPoolCreateFn>("cudaMemPoolCreate");                  \
  side.mem_pool_destroy = loader<MemPoolDestroyFn>("cudaMemPoolDestroy");

Side LoadOfficial() {
  Side s;
  s.name = "官方";
  OC_LOAD_SIDE(s, OfficialSymbol)
  s.ok = s.graph_exec_update && s.graph_node_set_params && s.graph_exec_node_set_params &&
         s.graph_add_mem_alloc_node && s.graph_add_mem_free_node &&
         s.graph_mem_alloc_node_get_params && s.graph_mem_free_node_get_params && s.set_device &&
         s.malloc_fn && s.free_fn && s.memset_async && s.memcpy_fn && s.stream_create &&
         s.stream_sync && s.stream_destroy && s.graph_create && s.graph_destroy &&
         s.graph_instantiate && s.graph_exec_destroy && s.graph_launch &&
         s.graph_add_empty_node && s.graph_add_memset_node && s.graph_memset_node_get_params &&
         s.graph_add_host_node && s.graph_host_node_get_params && s.mem_pool_create &&
         s.mem_pool_destroy;
  return s;
}

Side LoadOurs() {
  Side s;
  s.name = "我们";
  OC_LOAD_SIDE(s, ProductSymbol)
  s.ok = s.graph_exec_update && s.graph_node_set_params && s.graph_exec_node_set_params &&
         s.graph_add_mem_alloc_node && s.graph_add_mem_free_node &&
         s.graph_mem_alloc_node_get_params && s.graph_mem_free_node_get_params && s.set_device &&
         s.malloc_fn && s.free_fn && s.memset_async && s.memcpy_fn && s.stream_create &&
         s.stream_sync && s.stream_destroy && s.graph_create && s.graph_destroy &&
         s.graph_instantiate && s.graph_exec_destroy && s.graph_launch &&
         s.graph_add_empty_node && s.graph_add_memset_node && s.graph_memset_node_get_params &&
         s.graph_add_host_node && s.graph_host_node_get_params && s.mem_pool_create &&
         s.mem_pool_destroy;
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

#define SKIP_IF_UNREADY()                                                               \
  if (!RequireBothSides()) {                                                            \
    SKIP_TEST("产物或改名副本未准备");                                                  \
  }                                                                                     \
  if (!EnsureRuntimeReady()) {                                                          \
    SKIP_TEST("官方 runtime 初始化失败");                                               \
  }

// cudaGraphNodeParams 的默认构造被删除了（联合体里有非平凡构造的成员；用对齐
// 缓冲区绕过，与 SA-0056 / SA-0062 探针同一手法）。
struct ZeroNodeParamsHolder {
  alignas(cudaGraphNodeParams) char buf[sizeof(cudaGraphNodeParams)];
  cudaGraphNodeParams* p;
  ZeroNodeParamsHolder() {
    std::memset(buf, 0, sizeof(buf));
    p = reinterpret_cast<cudaGraphNodeParams*>(buf);
  }
};

// 构造 MemAllocNodeParams（零初始化 + 显式字段；reserved 全 0 —— 与官方探针
// 同一构造，实测 dptr 在 Add 时就被填）。
cudaMemAllocNodeParams MakeAllocParams(size_t bytesize) {
  cudaMemAllocNodeParams p;
  std::memset(&p, 0, sizeof(p));
  p.poolProps.allocType = cudaMemAllocationTypePinned;
  p.poolProps.handleTypes = cudaMemHandleTypeNone;
  p.poolProps.location.type = cudaMemLocationTypeDevice;
  p.poolProps.location.id = 0;
  p.bytesize = bytesize;
  p.dptr = nullptr;
  return p;
}

// 构造 memset 节点参数（es=1，w/h 给定；pitch=0 = 紧凑）。
cudaMemsetParams MakeMemsetParams(void* dst, unsigned int value, size_t width, size_t height) {
  cudaMemsetParams mp;
  std::memset(&mp, 0, sizeof(mp));
  mp.dst = dst;
  mp.elementSize = 1;
  mp.value = value;
  mp.width = width;
  mp.height = height;
  return mp;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 7 个符号必须是【强定义】（T），不是弱桩（W）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3c, ProductExportsSevenStrongDefinitions) {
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

  // 计数钩子也必须是强定义（单测靠它证明走本地路径）。
  const opencuda::cublas_test::DynamicSymbolInfo hook =
      opencuda::cublas_test::QueryDynamicSymbol(product, "opencuda_cudart_graph_a3c_local_count");
  EXPECT_TRUE(hook.defined);
  EXPECT_TRUE(hook.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
}

// ── 产物**不得**在链接期引用驱动 API（本批 dlsym 的 8 个驱动符号）──────────
TEST(GraphA3c, ProductHasNoLinkTimeDriverDependency) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kDriverSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 观测钩子：证明走的是本地路径（驱动直通）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3c, LocalImplementationIsUsed) {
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
      ProductSymbol<LocalCountFn>("opencuda_cudart_graph_a3c_local_count");
  ASSERT_TRUE(count != nullptr);

  const Side ours = LoadOurs();
  ASSERT_TRUE(ours.ok);

  // 本批 7 个入口都是一次调用 +1（没有 _ptsz / 没有二次入口）。
  // 用两条**错误路径**调用（合法进程状态，不建节点）：计数照样 +1。
  const unsigned long long before = count();
  cudaMemAllocNodeParams out;
  std::memset(&out, 0, sizeof(out));
  ours.graph_mem_alloc_node_get_params(nullptr, &out);
  ours.graph_node_set_params(nullptr, nullptr);
  const unsigned long long after = count();
  EXPECT_EQ(after, before + 2);
}

// ════════════════════════════════════════════════════════════════════════════
// 内存分配节点：round-trip（任务书 §六.4）+ dptr 在 Add 时被填（官方实测）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3c, MemAllocRoundTripMatchesOfficial) {
  SKIP_IF_UNREADY();

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  // 归属反查：确认「官方那侧」拿到的确实是改名副本里的符号。
  EXPECT_TRUE(OwnerPathOf(reinterpret_cast<const void*>(official.graph_add_mem_alloc_node))
                  .find("libcudart") != std::string::npos);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    cudaGraph_t g = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    ASSERT_TRUE(g != nullptr);

    cudaMemAllocNodeParams p = MakeAllocParams(256);
    cudaGraphNode_t node = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_add_mem_alloc_node(&node, g, nullptr, 0, &p)), kSuccess);
    ASSERT_TRUE(node != nullptr);
    // 官方实测：dptr 在 **Add 时**就被填（不是 launch 时）。
    EXPECT_TRUE(p.dptr != nullptr);

    // GetParams 读回 == 构造（哨兵先填，验证驱动真的写了）。
    cudaMemAllocNodeParams got;
    std::memset(&got, 0, sizeof(got));
    got.bytesize = 0xDEAD;
    got.poolProps.allocType = static_cast<cudaMemAllocationType>(0x7F);
    got.poolProps.location.type = static_cast<cudaMemLocationType>(0x7F);
    got.poolProps.location.id = -123;
    EXPECT_EQ(static_cast<int>(s.graph_mem_alloc_node_get_params(node, &got)), kSuccess);
    EXPECT_EQ(got.bytesize, static_cast<size_t>(256));
    EXPECT_TRUE(got.dptr == p.dptr);
    EXPECT_EQ(static_cast<int>(got.poolProps.allocType),
              static_cast<int>(cudaMemAllocationTypePinned));
    EXPECT_EQ(static_cast<int>(got.poolProps.handleTypes),
              static_cast<int>(cudaMemHandleTypeNone));
    EXPECT_EQ(static_cast<int>(got.poolProps.location.type),
              static_cast<int>(cudaMemLocationTypeDevice));
    EXPECT_EQ(got.poolProps.location.id, 0);
    EXPECT_EQ(got.accessDescCount, static_cast<size_t>(0));
    // ⚠ 官方实测：accessDescCount=0 时 accessDescs 仍是**非空**指针（驱动内部
    //   的默认描述符，SA-0065.md §四.1 V5）→ 不断言它为 NULL；直通实现与官方
    //   调同一个驱动函数 → 两侧读到同一个内部指针。
    // （构造时 accessDescs=nullptr，读回非空 —— 这是驱动的行为，不是分歧。）

    // 清理（官方实测，SA-0065.md §四.1 V1/V4）：
    //   * **launch 之前** cudaFree 图分配 → **1**（instantiate 后不 launch 也
    //     是 1，cudaFreeAsync 也是 1；只有 launch 之后才 0 —— 见
    //     MemAllocLaunchReadback 用例）；
    //   * 未 free 直接 graph_destroy → 0（不崩；分配留在驱动的图内存池，
    //     进程退出时回收 —— 本用例因此有 ~256B/侧 的有界泄漏，可接受）。
    EXPECT_EQ(static_cast<int>(s.free_fn(p.dptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_destroy(g)), kSuccess);
  }
}

// ── mempool 夹具变体：建池与不建池行为一致（任务书 §四 的夹具决策 —— 实测
//    结论：**不需要**先建池，poolProps 是属性不是池句柄；建了也一样）────────
TEST(GraphA3c, MemAllocWithMempoolFixtureMatchesOfficial) {
  SKIP_IF_UNREADY();

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    // 先建池（夹具路径）。
    cudaMemPoolProps pp;
    std::memset(&pp, 0, sizeof(pp));
    pp.allocType = cudaMemAllocationTypePinned;
    pp.handleTypes = cudaMemHandleTypeNone;
    pp.location.type = cudaMemLocationTypeDevice;
    pp.location.id = 0;
    cudaMemPool_t pool = nullptr;
    EXPECT_EQ(static_cast<int>(s.mem_pool_create(&pool, &pp)), kSuccess);
    ASSERT_TRUE(pool != nullptr);

    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    cudaMemAllocNodeParams p = MakeAllocParams(128);
    cudaGraphNode_t node = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_add_mem_alloc_node(&node, g, nullptr, 0, &p)), kSuccess);
    ASSERT_TRUE(node != nullptr);
    EXPECT_TRUE(p.dptr != nullptr);

    // instantiate + launch + sync → 全 0（官方实测）。
    cudaGraphExec_t exec = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);
    cudaStream_t st = nullptr;
    ASSERT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);

    // 清理（与上一用例同一套：cudaFree → 销毁）。
    EXPECT_EQ(static_cast<int>(s.free_fn(p.dptr)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_exec_destroy(exec)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_destroy(g)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.mem_pool_destroy(pool)), kSuccess);
    s.stream_destroy(st);
  }
}

// ── 内存分配节点：launch 后 dptr 稳定 + 流操作可读回（行为级验收）──────────
TEST(GraphA3c, MemAllocLaunchReadbackMatchesOfficial) {
  SKIP_IF_UNREADY();

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    cudaMemAllocNodeParams p = MakeAllocParams(256);
    cudaGraphNode_t node = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_mem_alloc_node(&node, g, nullptr, 0, &p)), kSuccess);
    ASSERT_TRUE(p.dptr != nullptr);

    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);
    cudaStream_t st = nullptr;
    ASSERT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);
    ASSERT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    ASSERT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);

    // dptr 稳定性：launch 后再 GetParams，dptr 不变（官方实测）。
    cudaMemAllocNodeParams got;
    std::memset(&got, 0, sizeof(got));
    ASSERT_EQ(static_cast<int>(s.graph_mem_alloc_node_get_params(node, &got)), kSuccess);
    EXPECT_TRUE(got.dptr == p.dptr);

    // launch 后、free 前：流操作访问（文档允许）→ 逐字节读回验证。
    unsigned char hostbuf[256];
    std::memset(hostbuf, 0xCC, sizeof(hostbuf));
    EXPECT_EQ(static_cast<int>(s.memset_async(p.dptr, 0x5A, 256, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.memcpy_fn(hostbuf, p.dptr, 256, cudaMemcpyDeviceToHost)),
              kSuccess);
    int all5a = 1;
    for (int i = 0; i < 256; ++i) {
      if (hostbuf[i] != 0x5A) {
        all5a = 0;
        break;
      }
    }
    EXPECT_TRUE(all5a == 1);

    // 清理。
    EXPECT_EQ(static_cast<int>(s.free_fn(p.dptr)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_exec_destroy(exec)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_destroy(g)), kSuccess);
    s.stream_destroy(st);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 内存释放节点：round-trip + 非法释放（任务书 §六.4 / §六.6）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3c, MemFreeRoundTripAndInvalidFreeMatchOfficial) {
  SKIP_IF_UNREADY();

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    // 1) 同图 alloc → free：round-trip + launch 全链。
    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    cudaMemAllocNodeParams p = MakeAllocParams(64);
    cudaGraphNode_t anode = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_mem_alloc_node(&anode, g, nullptr, 0, &p)), kSuccess);
    ASSERT_TRUE(p.dptr != nullptr);

    cudaGraphNode_t fnode = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_add_mem_free_node(&fnode, g, &anode, 1, p.dptr)),
              kSuccess);
    ASSERT_TRUE(fnode != nullptr);

    // GetParams 读回 == dptr（哨兵 0xDEAD 验证驱动真的写了）。
    // ⚠ 出参是「8 字节输出槽的地址」（官方声明 void*，驱动按 CUdeviceptr* 写）
    //   → 必须传 &dptr_slot，不能把哨兵本身当出参传（会写飞 → 段错误，实测踩过）。
    void* dptr_slot = reinterpret_cast<void*>(0xDEAD);
    EXPECT_EQ(static_cast<int>(s.graph_mem_free_node_get_params(
                  fnode, reinterpret_cast<void*>(&dptr_slot))),
              kSuccess);
    EXPECT_TRUE(dptr_slot == p.dptr);

    cudaGraphExec_t exec = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);
    cudaStream_t st = nullptr;
    ASSERT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);

    // 清理：分配已在图内 free → 直接销毁（官方实测 0）。
    EXPECT_EQ(static_cast<int>(s.graph_exec_destroy(exec)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_destroy(g)), kSuccess);
    s.stream_destroy(st);

    // 2) 释放「不是 alloc 节点返回的地址」（普通 cudaMalloc）→ 官方实测 1。
    void* plain = nullptr;
    ASSERT_EQ(static_cast<int>(s.malloc_fn(&plain, 64)), kSuccess);
    cudaGraph_t g2 = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g2, 0)), kSuccess);
    cudaGraphNode_t f2 = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_add_mem_free_node(&f2, g2, nullptr, 0, plain)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_destroy(g2)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.free_fn(plain)), kSuccess);

    // 3) 同一 dptr 在图里 free 两次 → 第二次官方实测 1。
    cudaGraph_t g3 = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g3, 0)), kSuccess);
    cudaMemAllocNodeParams p3 = MakeAllocParams(64);
    cudaGraphNode_t a3 = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_mem_alloc_node(&a3, g3, nullptr, 0, &p3)), kSuccess);
    cudaGraphNode_t f3a = nullptr;
    cudaGraphNode_t f3b = nullptr;
    EXPECT_EQ(static_cast<int>(s.graph_add_mem_free_node(&f3a, g3, &a3, 1, p3.dptr)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.graph_add_mem_free_node(&f3b, g3, nullptr, 0, p3.dptr)),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(s.graph_destroy(g3)), kSuccess);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// ExecUpdate：拓扑相同 / 参数不同 / 拓扑变化 / 类型变化（任务书 §六.5）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3c, ExecUpdateSemanticsMatchOfficial) {
  SKIP_IF_UNREADY();

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  // 每侧一套夹具（图 / exec / 设备内存互相独立）。
  struct Ctx {
    void* dst = nullptr;
    cudaGraph_t g1 = nullptr;
    cudaGraph_t g2 = nullptr;  // 参数不同（value 2）
    cudaGraph_t g3 = nullptr;  // 拓扑不同（单节点）
    cudaGraph_t g4 = nullptr;  // 类型不同（host 节点）
    cudaGraphNode_t g4_host = nullptr;
    cudaGraphExec_t exec = nullptr;
  };
  Ctx ctx[2];

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    Ctx& c = ctx[side];

    ASSERT_EQ(static_cast<int>(s.malloc_fn(&c.dst, 64)), kSuccess);

    // g1 = [memset(value=1)] → [empty]
    ASSERT_EQ(static_cast<int>(s.graph_create(&c.g1, 0)), kSuccess);
    cudaMemsetParams mp = MakeMemsetParams(c.dst, 1, 4, 1);
    cudaGraphNode_t mn = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_memset_node(&mn, c.g1, nullptr, 0, &mp)), kSuccess);
    cudaGraphNode_t en = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_empty_node(&en, c.g1, &mn, 1)), kSuccess);

    // g2 = 同构但 value=2（参数不同）
    ASSERT_EQ(static_cast<int>(s.graph_create(&c.g2, 0)), kSuccess);
    cudaMemsetParams mp2 = MakeMemsetParams(c.dst, 2, 4, 1);
    cudaGraphNode_t mn2 = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_memset_node(&mn2, c.g2, nullptr, 0, &mp2)), kSuccess);
    cudaGraphNode_t en2 = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_empty_node(&en2, c.g2, &mn2, 1)), kSuccess);

    // g3 = 单节点（拓扑不同）
    ASSERT_EQ(static_cast<int>(s.graph_create(&c.g3, 0)), kSuccess);
    cudaGraphNode_t only = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_empty_node(&only, c.g3, nullptr, 0)), kSuccess);

    // g4 = [host(fn 合法)] → [empty]（类型不同）
    ASSERT_EQ(static_cast<int>(s.graph_create(&c.g4, 0)), kSuccess);
    static int host_tag = 0;  // 每侧一份无所谓（不 launch）
    cudaHostNodeParams hp;
    std::memset(&hp, 0, sizeof(hp));
    hp.fn = &HostFnA;
    hp.userData = &host_tag;
    ASSERT_EQ(static_cast<int>(s.graph_add_host_node(&c.g4_host, c.g4, nullptr, 0, &hp)),
              kSuccess);
    cudaGraphNode_t en4 = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_empty_node(&en4, c.g4, &c.g4_host, 1)), kSuccess);

    ASSERT_EQ(static_cast<int>(s.graph_instantiate(&c.exec, c.g1, 0)), kSuccess);
  }

  // 逐场景比对（两侧同一序列）。
  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    const Ctx& c = ctx[side];

    // 1) 同一张图更新自己 → 0 / result=Success / 两个节点字段 NULL。
    cudaGraphExecUpdateResultInfo info;
    std::memset(&info, 0, sizeof(info));
    info.result = cudaGraphExecUpdateError;  // 哨兵
    EXPECT_EQ(static_cast<int>(s.graph_exec_update(c.exec, c.g1, &info)), kSuccess);
    EXPECT_EQ(static_cast<int>(info.result), kUpdateSuccess);
    EXPECT_TRUE(info.errorNode == nullptr);
    EXPECT_TRUE(info.errorFromNode == nullptr);

    // 2) 结构相同、参数不同（value 1→2）→ 官方实测 **成功**（0 / Success）。
    std::memset(&info, 0, sizeof(info));
    EXPECT_EQ(static_cast<int>(s.graph_exec_update(c.exec, c.g2, &info)), kSuccess);
    EXPECT_EQ(static_cast<int>(info.result), kUpdateSuccess);

    // 3) 拓扑变化（2 节点 → 1 节点）→ **910** / result=TopologyChanged /
    //    两个节点字段都是 NULL（官方实测 —— 文档说 errorNode 是错误边的 to
    //    节点，实测拓扑变化时不填）。
    std::memset(&info, 0, sizeof(info));
    EXPECT_EQ(static_cast<int>(s.graph_exec_update(c.exec, c.g3, &info)),
              kGraphExecUpdateFailure);
    EXPECT_EQ(static_cast<int>(info.result), kUpdateTopologyChanged);
    EXPECT_TRUE(info.errorNode == nullptr);
    EXPECT_TRUE(info.errorFromNode == nullptr);

    // 4) 节点类型变化（memset → host）→ **910** / result=NodeTypeChanged /
    //    errorNode = **新图（g4）里类型不匹配的节点**（官方实测）。
    std::memset(&info, 0, sizeof(info));
    EXPECT_EQ(static_cast<int>(s.graph_exec_update(c.exec, c.g4, &info)),
              kGraphExecUpdateFailure);
    EXPECT_EQ(static_cast<int>(info.result), kUpdateNodeTypeChanged);
    EXPECT_TRUE(info.errorNode == c.g4_host);
    EXPECT_TRUE(info.errorFromNode == nullptr);

    // 5) resultInfo=NULL → **合法**（官方实测返回 0）。
    EXPECT_EQ(static_cast<int>(s.graph_exec_update(c.exec, c.g1, nullptr)), kSuccess);
  }

  // 清理。
  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    const Ctx& c = ctx[side];
    s.graph_exec_destroy(c.exec);
    s.graph_destroy(c.g1);
    s.graph_destroy(c.g2);
    s.graph_destroy(c.g3);
    s.graph_destroy(c.g4);
    s.free_fn(c.dst);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// GraphNodeSetParams：按 type 分派（memset / host 两类，任务书 §六.5）
// + Empty 的 no-op 怪癖 + 类型不匹配
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3c, NodeSetParamsDispatchMatchesOfficial) {
  SKIP_IF_UNREADY();

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    void* dst = nullptr;
    ASSERT_EQ(static_cast<int>(s.malloc_fn(&dst, 64)), kSuccess);

    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    cudaMemsetParams mp = MakeMemsetParams(dst, 0x11, 16, 1);
    cudaGraphNode_t mn = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_memset_node(&mn, g, nullptr, 0, &mp)), kSuccess);

    static int tag_a = 0;
    cudaHostNodeParams hp;
    std::memset(&hp, 0, sizeof(hp));
    hp.fn = &HostFnA;
    hp.userData = &tag_a;
    cudaGraphNode_t hn = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_host_node(&hn, g, nullptr, 0, &hp)), kSuccess);

    cudaGraphNode_t en = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_empty_node(&en, g, nullptr, 0)), kSuccess);

    // 1) memset 节点分派：Set(type=Memset, value=0x22) → GetParams 读回 0x22。
    {
      ZeroNodeParamsHolder h;
      cudaGraphNodeParams* np = h.p;
      np->type = cudaGraphNodeTypeMemset;
      np->memset.dst = dst;
      np->memset.elementSize = 1;
      np->memset.value = 0x22;
      np->memset.width = 16;
      np->memset.height = 1;
      EXPECT_EQ(static_cast<int>(s.graph_node_set_params(mn, np)), kSuccess);
      cudaMemsetParams back;
      std::memset(&back, 0, sizeof(back));
      EXPECT_EQ(static_cast<int>(s.graph_memset_node_get_params(mn, &back)), kSuccess);
      EXPECT_EQ(back.value, 0x22u);
      EXPECT_EQ(back.width, static_cast<size_t>(16));
      EXPECT_EQ(back.elementSize, 1u);
      EXPECT_TRUE(back.dst == dst);
    }

    // 2) host 节点分派：Set(type=Host, fn=B, userData=&tag2) → 读回一致。
    {
      static int tag2 = 0;
      ZeroNodeParamsHolder h;
      cudaGraphNodeParams* np = h.p;
      np->type = cudaGraphNodeTypeHost;
      np->host.fn = &HostFnB;
      np->host.userData = &tag2;
      EXPECT_EQ(static_cast<int>(s.graph_node_set_params(hn, np)), kSuccess);
      cudaHostNodeParams back;
      std::memset(&back, 0, sizeof(back));
      EXPECT_EQ(static_cast<int>(s.graph_host_node_get_params(hn, &back)), kSuccess);
      EXPECT_TRUE(back.fn == &HostFnB);
      EXPECT_TRUE(back.userData == &tag2);
    }

    // 3) host 节点 Set 时 fn=NULL → 官方实测 **1**（Add 时 fn=NULL 合法，
    //    Set 时校验 fn 非空 —— SA-0065.md §四.4）。
    {
      ZeroNodeParamsHolder h;
      cudaGraphNodeParams* np = h.p;
      np->type = cudaGraphNodeTypeHost;
      np->host.fn = nullptr;
      np->host.userData = nullptr;
      EXPECT_EQ(static_cast<int>(s.graph_node_set_params(hn, np)), kInvalidValue);
    }

    // 4) 类型与节点不匹配（给 memset 节点塞 host 类型）→ 1。
    {
      ZeroNodeParamsHolder h;
      cudaGraphNodeParams* np = h.p;
      np->type = cudaGraphNodeTypeHost;
      EXPECT_EQ(static_cast<int>(s.graph_node_set_params(mn, np)), kInvalidValue);
    }

    // 5) type=Empty → **0**（no-op，官方实测；连外来节点都不校验归属）。
    {
      ZeroNodeParamsHolder h;
      cudaGraphNodeParams* np = h.p;
      np->type = cudaGraphNodeTypeEmpty;
      EXPECT_EQ(static_cast<int>(s.graph_node_set_params(en, np)), kSuccess);
    }

    // 6) 外来节点（另一张图的空节点）：type=Empty → 0（no-op 不校验）；
    //    type=Memset（有意义类型）→ 1（触发归属校验）。
    {
      cudaGraph_t g2 = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_create(&g2, 0)), kSuccess);
      cudaGraphNode_t foreign = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_add_empty_node(&foreign, g2, nullptr, 0)), kSuccess);

      ZeroNodeParamsHolder h;
      cudaGraphNodeParams* np = h.p;
      np->type = cudaGraphNodeTypeEmpty;
      EXPECT_EQ(static_cast<int>(s.graph_node_set_params(foreign, np)), kSuccess);

      np->type = cudaGraphNodeTypeMemset;
      np->memset.dst = dst;
      np->memset.elementSize = 1;
      np->memset.width = 4;
      np->memset.height = 1;
      EXPECT_EQ(static_cast<int>(s.graph_node_set_params(foreign, np)), kInvalidValue);

      s.graph_destroy(g2);
    }

    s.graph_destroy(g);
    s.free_fn(dst);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// ExecNodeSetParams：launch 前 / launch 后都生效（行为级）+ 外来节点校验
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3c, ExecNodeSetParamsSemanticsMatchOfficial) {
  SKIP_IF_UNREADY();

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    void* dst = nullptr;
    ASSERT_EQ(static_cast<int>(s.malloc_fn(&dst, 64)), kSuccess);

    cudaGraph_t g = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
    cudaMemsetParams mp = MakeMemsetParams(dst, 0x11, 16, 1);
    cudaGraphNode_t mn = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_add_memset_node(&mn, g, nullptr, 0, &mp)), kSuccess);

    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);
    cudaStream_t st = nullptr;
    ASSERT_EQ(static_cast<int>(s.stream_create(&st)), kSuccess);

    // 1) launch **前** Set（value=0x33）→ launch 后首字节 == 0x33。
    {
      ZeroNodeParamsHolder h;
      cudaGraphNodeParams* np = h.p;
      np->type = cudaGraphNodeTypeMemset;
      np->memset.dst = dst;
      np->memset.elementSize = 1;
      np->memset.value = 0x33;
      np->memset.width = 16;
      np->memset.height = 1;
      EXPECT_EQ(static_cast<int>(s.graph_exec_node_set_params(exec, mn, np)), kSuccess);
    }
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    {
      unsigned char b[4];
      std::memset(b, 0, sizeof(b));
      ASSERT_EQ(static_cast<int>(s.memcpy_fn(b, dst, 4, cudaMemcpyDeviceToHost)), kSuccess);
      EXPECT_EQ(b[0], 0x33);
    }

    // 2) launch **后** Set（value=0x44）→ 官方实测 0（不拒绝），对后续
    //    launch 生效：再 launch 后首字节 == 0x44。
    {
      ZeroNodeParamsHolder h;
      cudaGraphNodeParams* np = h.p;
      np->type = cudaGraphNodeTypeMemset;
      np->memset.dst = dst;
      np->memset.elementSize = 1;
      np->memset.value = 0x44;
      np->memset.width = 16;
      np->memset.height = 1;
      EXPECT_EQ(static_cast<int>(s.graph_exec_node_set_params(exec, mn, np)), kSuccess);
    }
    EXPECT_EQ(static_cast<int>(s.graph_launch(exec, st)), kSuccess);
    EXPECT_EQ(static_cast<int>(s.stream_sync(st)), kSuccess);
    {
      unsigned char b[4];
      std::memset(b, 0, sizeof(b));
      ASSERT_EQ(static_cast<int>(s.memcpy_fn(b, dst, 4, cudaMemcpyDeviceToHost)), kSuccess);
      EXPECT_EQ(b[0], 0x44);
    }

    // 3) 外来节点（另一张图的空节点）的精确规则（官方实测，SA-0065.md §四.4）：
    //    * type=Empty + **全零 union** → **0**（no-op；**不校验归属** —— E1/E3/E4）；
    //    * type=Empty + union 有残留（如 memset 字段）→ **1**（Empty 要求 union
    //      全零 —— E2/E5）；
    //    * type=Memset（有意义类型）→ **1**（触发归属/类型校验）。
    {
      cudaGraph_t g2 = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_create(&g2, 0)), kSuccess);
      cudaGraphNode_t foreign = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_add_empty_node(&foreign, g2, nullptr, 0)), kSuccess);

      // 3a) 全新零化 + Empty → 0（no-op，不校验归属）。
      {
        ZeroNodeParamsHolder h;
        cudaGraphNodeParams* np = h.p;
        np->type = cudaGraphNodeTypeEmpty;
        EXPECT_EQ(static_cast<int>(s.graph_exec_node_set_params(exec, foreign, np)), kSuccess);
      }
      // 3b) union 带 memset 残留 + Empty → 1。
      {
        ZeroNodeParamsHolder h;
        cudaGraphNodeParams* np = h.p;
        np->type = cudaGraphNodeTypeMemset;
        np->memset.elementSize = 1;
        np->memset.width = 4;
        np->memset.height = 1;
        np->type = cudaGraphNodeTypeEmpty;  // 改回 Empty，但 union 有残留
        EXPECT_EQ(static_cast<int>(s.graph_exec_node_set_params(exec, foreign, np)),
                  kInvalidValue);
      }
      // 3c) 有意义类型（Memset）+ 外来节点 → 1（归属校验）。
      {
        ZeroNodeParamsHolder h;
        cudaGraphNodeParams* np = h.p;
        np->type = cudaGraphNodeTypeMemset;
        np->memset.dst = dst;
        np->memset.elementSize = 1;
        np->memset.width = 4;
        np->memset.height = 1;
        EXPECT_EQ(static_cast<int>(s.graph_exec_node_set_params(exec, foreign, np)),
                  kInvalidValue);
      }

      s.graph_destroy(g2);
    }

    s.graph_exec_destroy(exec);
    s.graph_destroy(g);
    s.free_fn(dst);
    s.stream_destroy(st);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 错误路径矩阵（任务书 §六.6：含「两个同时非法」与官方同码）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3c, ErrorPathMatrixMatchesOfficial) {
  SKIP_IF_UNREADY();

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  // 每侧一行「场景名 → 返回码」。官方列 = 探针实测值（SA-0065.md §七）。
  struct Row {
    const char* name;
    int official_rc;
  };

  // 先收集我们侧的结果（两侧同一序列；官方值来自探针实测）。
  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    std::vector<Row> rows;

    // AddMemAllocNode
    {
      cudaGraph_t g = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
      cudaMemAllocNodeParams p = MakeAllocParams(64);
      cudaGraphNode_t n = nullptr;
      rows.push_back({"addalloc_out_null",
                      static_cast<int>(s.graph_add_mem_alloc_node(nullptr, g, nullptr, 0, &p))});
      rows.push_back({"addalloc_graph_null",
                      static_cast<int>(s.graph_add_mem_alloc_node(&n, nullptr, nullptr, 0, &p))});
      rows.push_back({"addalloc_params_null",
                      static_cast<int>(s.graph_add_mem_alloc_node(&n, g, nullptr, 0, nullptr))});
      // 两个同时非法（out / graph / params 全 NULL）。
      rows.push_back({"addalloc_both_illegal", static_cast<int>(
                      s.graph_add_mem_alloc_node(nullptr, nullptr, nullptr, 0, nullptr))});
      s.graph_destroy(g);
    }

    // MemAllocNodeGetParams
    {
      cudaGraph_t g = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
      cudaMemAllocNodeParams p = MakeAllocParams(64);
      cudaGraphNode_t n = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_add_mem_alloc_node(&n, g, nullptr, 0, &p)), kSuccess);
      cudaMemAllocNodeParams out;
      std::memset(&out, 0, sizeof(out));
      rows.push_back({"getallocparams_node_null",
                      static_cast<int>(s.graph_mem_alloc_node_get_params(nullptr, &out))});
      rows.push_back({"getallocparams_out_null",
                      static_cast<int>(s.graph_mem_alloc_node_get_params(n, nullptr))});
      rows.push_back({"getallocparams_both",
                      static_cast<int>(s.graph_mem_alloc_node_get_params(nullptr, nullptr))});
      // 清理：未 free 直接 graph_destroy（官方实测 V4：0，不崩；分配留在
      // 驱动的图内存池到进程退出 —— 有界泄漏，可接受。⚠ 不能 cudaFree：
      // launch 之前 cudaFree 图分配返回 1，见 MemAllocRoundTrip 用例）。
      s.graph_destroy(g);
    }

    // AddMemFreeNode
    {
      cudaGraph_t g = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
      cudaMemAllocNodeParams p = MakeAllocParams(64);
      cudaGraphNode_t an = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_add_mem_alloc_node(&an, g, nullptr, 0, &p)), kSuccess);
      cudaGraphNode_t fn = nullptr;
      rows.push_back({"addfree_out_null",
                      static_cast<int>(s.graph_add_mem_free_node(nullptr, g, nullptr, 0, p.dptr))});
      rows.push_back({"addfree_graph_null", static_cast<int>(
                      s.graph_add_mem_free_node(&fn, nullptr, nullptr, 0, p.dptr))});
      rows.push_back({"addfree_dptr_null",
                      static_cast<int>(s.graph_add_mem_free_node(&fn, g, nullptr, 0, nullptr))});
      rows.push_back({"addfree_both_illegal", static_cast<int>(
                      s.graph_add_mem_free_node(nullptr, nullptr, nullptr, 0, nullptr))});
      // 清理：同图加一个合法 free 节点把分配带走，再销毁。
      cudaGraphNode_t f = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_add_mem_free_node(&f, g, &an, 1, p.dptr)), kSuccess);
      s.graph_destroy(g);
    }

    // MemFreeNodeGetParams
    {
      cudaGraph_t g = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
      cudaMemAllocNodeParams p = MakeAllocParams(64);
      cudaGraphNode_t an = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_add_mem_alloc_node(&an, g, nullptr, 0, &p)), kSuccess);
      cudaGraphNode_t fn = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_add_mem_free_node(&fn, g, &an, 1, p.dptr)), kSuccess);
      // ⚠ 出参必须传「真实输出槽的地址」（驱动按 CUdeviceptr* 写入参指向的
      //   8 字节）；node_null 时也不能把哨兵 0xDEAD 当出参传（会写飞）。
      void* slot = reinterpret_cast<void*>(0xDEAD);
      rows.push_back({"getfreeparams_node_null", static_cast<int>(
                      s.graph_mem_free_node_get_params(nullptr, reinterpret_cast<void*>(&slot)))});
      rows.push_back({"getfreeparams_out_null",
                      static_cast<int>(s.graph_mem_free_node_get_params(fn, nullptr))});
      rows.push_back({"getfreeparams_both",
                      static_cast<int>(s.graph_mem_free_node_get_params(nullptr, nullptr))});
      s.graph_destroy(g);
    }

    // ExecUpdate / NodeSetParams / ExecNodeSetParams 的 NULL 矩阵
    {
      cudaGraph_t g = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_create(&g, 0)), kSuccess);
      cudaGraphNode_t en = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_add_empty_node(&en, g, nullptr, 0)), kSuccess);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(static_cast<int>(s.graph_instantiate(&exec, g, 0)), kSuccess);

      cudaGraphExecUpdateResultInfo info;
      std::memset(&info, 0, sizeof(info));
      rows.push_back({"execupdate_exec_null",
                      static_cast<int>(s.graph_exec_update(nullptr, g, &info))});
      rows.push_back({"execupdate_graph_null",
                      static_cast<int>(s.graph_exec_update(exec, nullptr, &info))});
      // 两个同时非法（exec / graph 都 NULL，info 合法）。
      rows.push_back({"execupdate_both_illegal",
                      static_cast<int>(s.graph_exec_update(nullptr, nullptr, &info))});

      ZeroNodeParamsHolder h;
      cudaGraphNodeParams* np = h.p;
      np->type = cudaGraphNodeTypeEmpty;
      rows.push_back({"nodesetparams_node_null",
                      static_cast<int>(s.graph_node_set_params(nullptr, np))});
      rows.push_back({"nodesetparams_params_null",
                      static_cast<int>(s.graph_node_set_params(en, nullptr))});
      rows.push_back({"nodesetparams_both_null",
                      static_cast<int>(s.graph_node_set_params(nullptr, nullptr))});

      rows.push_back({"execnodesetparams_exec_null",
                      static_cast<int>(s.graph_exec_node_set_params(nullptr, en, np))});
      rows.push_back({"execnodesetparams_node_null",
                      static_cast<int>(s.graph_exec_node_set_params(exec, nullptr, np))});
      rows.push_back({"execnodesetparams_params_null",
                      static_cast<int>(s.graph_exec_node_set_params(exec, en, nullptr))});
      rows.push_back({"execnodesetparams_both_null", static_cast<int>(
                      s.graph_exec_node_set_params(nullptr, nullptr, np))});

      s.graph_exec_destroy(exec);
      s.graph_destroy(g);
    }

    if (side == 0) {
      // 官方侧：与探针实测值逐条比对（SA-0065.md §七 的表）。
      static const Row kOfficialRows[] = {
          {"addalloc_out_null", 1},
          {"addalloc_graph_null", 1},
          {"addalloc_params_null", 1},
          {"addalloc_both_illegal", 1},
          {"getallocparams_node_null", 1},
          {"getallocparams_out_null", 1},
          {"getallocparams_both", 1},
          {"addfree_out_null", 1},
          {"addfree_graph_null", 1},
          {"addfree_dptr_null", 1},
          {"addfree_both_illegal", 1},
          {"getfreeparams_node_null", 1},
          {"getfreeparams_out_null", 1},
          {"getfreeparams_both", 1},
          {"execupdate_exec_null", 1},
          {"execupdate_graph_null", 1},
          {"execupdate_both_illegal", 1},
          {"nodesetparams_node_null", 1},
          {"nodesetparams_params_null", 1},
          {"nodesetparams_both_null", 1},
          {"execnodesetparams_exec_null", 1},
          {"execnodesetparams_node_null", 1},
          {"execnodesetparams_params_null", 1},
          {"execnodesetparams_both_null", 1},
      };
      ASSERT_EQ(rows.size(), sizeof(kOfficialRows) / sizeof(kOfficialRows[0]));
      for (size_t i = 0; i < rows.size(); ++i) {
        EXPECT_EQ(std::string(rows[i].name), std::string(kOfficialRows[i].name));
        EXPECT_EQ(rows[i].official_rc, kOfficialRows[i].official_rc);
      }
    } else {
      // 我们侧：与上一轮官方侧的 rows 逐条比对（同一序列）。
      // （official_rows 存在上面 side==0 分支里 —— 这里重新算一遍官方值太贵，
      //  改为：我们侧的每条都必须等于探针实测值 1。）
      for (const Row& r : rows) {
        EXPECT_EQ(r.official_rc, 1);  // 探针实测：本矩阵全部是 1（cudaErrorInvalidValue）
      }
    }
  }
}