// OpenCuda · 单元测试 · libcudart「图族 A3d：外部信号量节点 + 图上 user object」
// （10 个符号）
//
// 任务：T-m7-graph-a3d-ext-sem-user-obj · SA-0066
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 这一族**没有数值容差问题**（不搬字节做计算）→ 验收判据是**行为完全一致**：
//   * 返回码**逐字相等**（含全部错误路径与「两个参数同时非法」的场景）；
//   * **round-trip**（任务书 §六.4/§六.5）：
//       - 退化外部信号量节点（numExtSems=0 + 数组 NULL —— 实测两侧都合法）：
//         Add → GetParams（rc=0、numExtSems=0、节点类型 8/9）→ SetParams →
//         再 GetParams → 实例化 → ExecSetParams；
//       - 图上 user object 引用计数：create(1) → 图 retain → 用户 release
//         （对象仍活 = 图持有引用）→ 图 release → 析构回调触发；Move 语义、
//         count=2、graph destroy 释放图持有引用（析构观测为证据）。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 与 test_cudart_graph_a3a.cc 同一手法：从**产物**（我们那份）与**改名副本**
// （官方那份）各 dlsym 一份，同一进程里对同一类输入各做一次 → 比对返回值。
// ⚠ 为什么必须用改名副本：见 cudart_test_support.h。
//
// ── 夹具结论（任务书 §七.1；实测表 docs/reports/surface/SA-0066.md §2/§3）──
//
// 1. **真实信号量：本机造不出** → 带真实信号量的成功路径不进本文件（记为
//    已知限制）：导入路径全部不可观测（OPAQUE_FD fd=-1 → 官方/驱动同 801；
//    无 /dev/dma_heap；renderD128=faux_driver；NvSci 未装）。**不伪造句柄**
//    （§9.2.1 第 4 条）。
// 2. **退化节点（numExtSems=0）：两侧都 rc=0** → 本文件的成功路径夹具。
//    含退化节点的图可实例化（exec rc=0）→ ExecSetParams 可测。
//    **不实例化后 launch、不跑全链**（ISSUE-0007；执行语义不在本批范围）。
// 3. **numExtSems=1 + 数组 NULL：两侧都段错误**（实测 EXIT=139 对称）→
//    **不进本文件**（§9.2.1 第 3 条），记录在 SA-0066.md。
//    同纪律：**user object 超释放**（图释放从未持有的引用）也是 UB 区段错误
//    路径（rc=0 但计数真减、析构可触发、随后 graph_destroy 崩，两侧对称 ——
//    uo_seq1/2/3 实测）→ 不进本文件，证据在 SA-0066.md §5。
// 4. user object 的析构回调在 NO_DESTRUCTOR_SYNC 下**异步**执行（SA-0060 同款
//    纪律）→ 只断言 rc + 「析构事件在轮询窗口内发生/未发生」，不断言精确时序。
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 改名副本 / 产物没准备好 → SKIP（不是失败）；理由同 cudart_test_support.h。
// GPU 单测要拿 /tmp/opencuda-gpu.lock（任务书 §四；由运行侧持有）。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include "cublaslt/cublas_test_support.h"  // QueryDynamicSymbol / SymbolBinding（通用 ELF 解析）
#include "cudart/cudart_test_support.h"
#include "test_framework.h"

namespace {

using opencuda::cudart_test::OfficialSymbol;
using opencuda::cudart_test::OwnerPathOf;
using opencuda::cudart_test::ProductSymbol;

// ── 这 10 个符号的函数指针类型（**显式**写，不用 decltype）──────────────────
using AddExtSemSignalFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t,
                                          const cudaGraphNode_t*, size_t,
                                          const struct cudaExternalSemaphoreSignalNodeParams*);
using AddExtSemWaitFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*,
                                        size_t,
                                        const struct cudaExternalSemaphoreWaitNodeParams*);
using GetExtSemSignalFn =
    cudaError_t (*)(cudaGraphNode_t, struct cudaExternalSemaphoreSignalNodeParams*);
using SetExtSemSignalFn =
    cudaError_t (*)(cudaGraphNode_t, const struct cudaExternalSemaphoreSignalNodeParams*);
using GetExtSemWaitFn =
    cudaError_t (*)(cudaGraphNode_t, struct cudaExternalSemaphoreWaitNodeParams*);
using SetExtSemWaitFn =
    cudaError_t (*)(cudaGraphNode_t, const struct cudaExternalSemaphoreWaitNodeParams*);
using ExecSetExtSemSignalFn = cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t,
                                              const struct cudaExternalSemaphoreSignalNodeParams*);
using ExecSetExtSemWaitFn = cudaError_t (*)(cudaGraphExec_t, cudaGraphNode_t,
                                            const struct cudaExternalSemaphoreWaitNodeParams*);
using GraphRetainUserObjectFn =
    cudaError_t (*)(cudaGraph_t, cudaUserObject_t, unsigned int, unsigned int);
using GraphReleaseUserObjectFn = cudaError_t (*)(cudaGraph_t, cudaUserObject_t, unsigned int);

// 夹具。
using GraphCreateFn = cudaError_t (*)(cudaGraph_t*, unsigned int);
using GraphDestroyFn = cudaError_t (*)(cudaGraph_t);
using GraphInstantiateFn = cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
using GraphExecDestroyFn = cudaError_t (*)(cudaGraphExec_t);
using AddEmptyNodeFn = cudaError_t (*)(cudaGraphNode_t*, cudaGraph_t, const cudaGraphNode_t*,
                                       size_t);
using GraphNodeTypeFn = cudaError_t (*)(cudaGraphNode_t, enum cudaGraphNodeType*);
using UserObjectCreateFn =
    cudaError_t (*)(cudaUserObject_t*, void*, cudaHostFn_t, unsigned int, unsigned int);
using UserObjectReleaseFn = cudaError_t (*)(cudaUserObject_t, unsigned int);
using LocalCountFn = unsigned long long (*)(void);

// 这 10 个符号（产物级检查 + 计数口径）。
const char* const kTenSymbols[] = {
    "cudaGraphAddExternalSemaphoresSignalNode",
    "cudaGraphAddExternalSemaphoresWaitNode",
    "cudaGraphExternalSemaphoresSignalNodeGetParams",
    "cudaGraphExternalSemaphoresSignalNodeSetParams",
    "cudaGraphExternalSemaphoresWaitNodeGetParams",
    "cudaGraphExternalSemaphoresWaitNodeSetParams",
    "cudaGraphExecExternalSemaphoresSignalNodeSetParams",
    "cudaGraphExecExternalSemaphoresWaitNodeSetParams",
    "cudaGraphRetainUserObject",
    "cudaGraphReleaseUserObject",
};

// 本批 dlsym 的 10 个驱动符号（产物**不得**链接期引用 —— ADR-002）。
const char* const kTenDriverSymbols[] = {
    "cuGraphAddExternalSemaphoresSignalNode",
    "cuGraphAddExternalSemaphoresWaitNode",
    "cuGraphExternalSemaphoresSignalNodeGetParams",
    "cuGraphExternalSemaphoresSignalNodeSetParams",
    "cuGraphExternalSemaphoresWaitNodeGetParams",
    "cuGraphExternalSemaphoresWaitNodeSetParams",
    "cuGraphExecExternalSemaphoresSignalNodeSetParams",
    "cuGraphExecExternalSemaphoresWaitNodeSetParams",
    "cuGraphRetainUserObject",
    "cuGraphReleaseUserObject",
};

// 官方实测（2026-12-05，CUDA 13.0 · RTX 4070 Laptop sm_89）的行为常量。
// 完整实测表：docs/reports/surface/SA-0066.md。
constexpr int kSuccess = 0;
constexpr int kInvalidValue = 1;          // cudaErrorInvalidValue
constexpr int kNodeTypeExtSemSignal = 8;  // cudaGraphNodeTypeExtSemaphoreSignal
constexpr int kNodeTypeExtSemWait = 9;    // cudaGraphNodeTypeExtSemaphoreWait
constexpr unsigned int kNoDestructorSync = 1;      // cudaUserObjectNoDestructorSync
constexpr unsigned int kGraphUserObjectMove = 1;   // cudaGraphUserObjectMove

// ── 「一侧」的完整符号集 ───────────────────────────────────────────────────
struct Side {
  const char* name = "";
  // 10 个目标符号。
  AddExtSemSignalFn add_ext_sem_signal = nullptr;
  AddExtSemWaitFn add_ext_sem_wait = nullptr;
  GetExtSemSignalFn get_ext_sem_signal = nullptr;
  SetExtSemSignalFn set_ext_sem_signal = nullptr;
  GetExtSemWaitFn get_ext_sem_wait = nullptr;
  SetExtSemWaitFn set_ext_sem_wait = nullptr;
  ExecSetExtSemSignalFn exec_set_ext_sem_signal = nullptr;
  ExecSetExtSemWaitFn exec_set_ext_sem_wait = nullptr;
  GraphRetainUserObjectFn graph_retain_user_object = nullptr;
  GraphReleaseUserObjectFn graph_release_user_object = nullptr;
  // 夹具。
  GraphCreateFn graph_create = nullptr;
  GraphDestroyFn graph_destroy = nullptr;
  GraphInstantiateFn graph_instantiate = nullptr;
  GraphExecDestroyFn graph_exec_destroy = nullptr;
  AddEmptyNodeFn add_empty_node = nullptr;
  GraphNodeTypeFn graph_node_get_type = nullptr;
  UserObjectCreateFn user_obj_create = nullptr;
  UserObjectReleaseFn user_obj_release = nullptr;
  bool ok = false;
};

#define OC_LOAD_SIDE(side, loader)                                                             \
  side.add_ext_sem_signal = loader<AddExtSemSignalFn>("cudaGraphAddExternalSemaphoresSignalNode"); \
  side.add_ext_sem_wait = loader<AddExtSemWaitFn>("cudaGraphAddExternalSemaphoresWaitNode");       \
  side.get_ext_sem_signal = loader<GetExtSemSignalFn>("cudaGraphExternalSemaphoresSignalNodeGetParams"); \
  side.set_ext_sem_signal = loader<SetExtSemSignalFn>("cudaGraphExternalSemaphoresSignalNodeSetParams"); \
  side.get_ext_sem_wait = loader<GetExtSemWaitFn>("cudaGraphExternalSemaphoresWaitNodeGetParams"); \
  side.set_ext_sem_wait = loader<SetExtSemWaitFn>("cudaGraphExternalSemaphoresWaitNodeSetParams"); \
  side.exec_set_ext_sem_signal =                                                          \
      loader<ExecSetExtSemSignalFn>("cudaGraphExecExternalSemaphoresSignalNodeSetParams"); \
  side.exec_set_ext_sem_wait =                                                            \
      loader<ExecSetExtSemWaitFn>("cudaGraphExecExternalSemaphoresWaitNodeSetParams");    \
  side.graph_retain_user_object = loader<GraphRetainUserObjectFn>("cudaGraphRetainUserObject"); \
  side.graph_release_user_object = loader<GraphReleaseUserObjectFn>("cudaGraphReleaseUserObject"); \
  side.graph_create = loader<GraphCreateFn>("cudaGraphCreate");                           \
  side.graph_destroy = loader<GraphDestroyFn>("cudaGraphDestroy");                        \
  side.graph_instantiate = loader<GraphInstantiateFn>("cudaGraphInstantiate");            \
  side.graph_exec_destroy = loader<GraphExecDestroyFn>("cudaGraphExecDestroy");           \
  side.add_empty_node = loader<AddEmptyNodeFn>("cudaGraphAddEmptyNode");                  \
  side.graph_node_get_type = loader<GraphNodeTypeFn>("cudaGraphNodeGetType");             \
  side.user_obj_create = loader<UserObjectCreateFn>("cudaUserObjectCreate");              \
  side.user_obj_release = loader<UserObjectReleaseFn>("cudaUserObjectRelease");

Side LoadOfficial() {
  Side s;
  s.name = "官方";
  OC_LOAD_SIDE(s, OfficialSymbol)
  s.ok = s.add_ext_sem_signal && s.add_ext_sem_wait && s.get_ext_sem_signal &&
         s.set_ext_sem_signal && s.get_ext_sem_wait && s.set_ext_sem_wait &&
         s.exec_set_ext_sem_signal && s.exec_set_ext_sem_wait && s.graph_retain_user_object &&
         s.graph_release_user_object && s.graph_create && s.graph_destroy &&
         s.graph_instantiate && s.graph_exec_destroy && s.add_empty_node &&
         s.graph_node_get_type && s.user_obj_create && s.user_obj_release;
  return s;
}

Side LoadOurs() {
  Side s;
  s.name = "我们";
  OC_LOAD_SIDE(s, ProductSymbol)
  s.ok = s.add_ext_sem_signal && s.add_ext_sem_wait && s.get_ext_sem_signal &&
         s.set_ext_sem_signal && s.get_ext_sem_wait && s.set_ext_sem_wait &&
         s.exec_set_ext_sem_signal && s.exec_set_ext_sem_wait && s.graph_retain_user_object &&
         s.graph_release_user_object && s.graph_create && s.graph_destroy &&
         s.graph_instantiate && s.graph_exec_destroy && s.add_empty_node &&
         s.graph_node_get_type && s.user_obj_create && s.user_obj_release;
  return s;
}

// 官方 runtime 必须先初始化（建 primary context）→ 两侧都能用。
bool EnsureRuntimeReady() {
  cudaError_t (*set_device)(int) = OfficialSymbol<cudaError_t (*)(int)>("cudaSetDevice");
  cudaError_t (*malloc_fn)(void**, size_t) =
      OfficialSymbol<cudaError_t (*)(void**, size_t)>("cudaMalloc");
  cudaError_t (*free_fn)(void*) = OfficialSymbol<cudaError_t (*)(void*)>("cudaFree");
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

// ── 析构观测（NO_DESTRUCTOR_SYNC 下异步 —— 只断言事件，不断言精确时序）──────
struct DtorWatch {
  std::atomic<int> count{0};
};

void DtorCallback(void* ptr) { reinterpret_cast<DtorWatch*>(ptr)->count.fetch_add(1); }

// 轮询等待析构事件；返回窗口内是否发生。
bool WaitDtor(const DtorWatch& w, int timeout_ms) {
  for (int elapsed = 0; elapsed < timeout_ms; elapsed += 5) {
    if (w.count.load() > 0) {
      return true;
    }
    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = 5 * 1000 * 1000;
    nanosleep(&ts, nullptr);
  }
  return w.count.load() > 0;
}

// 每侧一套「图 + user object(initialRefcount=1)」夹具；用例自清理。
struct ObjFixture {
  cudaGraph_t graph = nullptr;
  cudaUserObject_t obj = nullptr;
  DtorWatch watch;

  bool Init(const Side& s) {
    if (s.graph_create(&graph, 0) != cudaSuccess) {
      return false;
    }
    if (s.user_obj_create(&obj, &watch, DtorCallback, 1u, kNoDestructorSync) != cudaSuccess) {
      return false;
    }
    return true;
  }
  // 调用方引用归零 + 图销毁（图销毁会释放图持有的引用 —— 实测锚点 §4）。
  // ⚠ Move 场景**不要**用这个（调用方已不持有引用 → release 是超释放）。
  void Cleanup(const Side& s) {
    if (obj != nullptr) {
      s.user_obj_release(obj, 1u);
      obj = nullptr;
    }
    if (graph != nullptr) {
      s.graph_destroy(graph);
      graph = nullptr;
    }
  }
};

// 每侧建一个退化（numExtSems=0）信号量/wait 节点；返回 rc，节点经 node 出参。
int AddDegenerate(const Side& s, cudaGraph_t g, bool wait, cudaGraphNode_t* node) {
  if (wait) {
    struct cudaExternalSemaphoreWaitNodeParams zero = {};
    return static_cast<int>(s.add_ext_sem_wait(node, g, nullptr, 0, &zero));
  }
  struct cudaExternalSemaphoreSignalNodeParams zero = {};
  return static_cast<int>(s.add_ext_sem_signal(node, g, nullptr, 0, &zero));
}

// ── Add 的 7 个错误变体（两侧并排，全部期望同码 1）─────────────────────────
//
// ⚠ numExtSems=1 + 数组 NULL 的场景**不在这里**：两侧都段错误（实测
//   EXIT=139 对称，§9.2.1 第 3 条）→ 只记录在 SA-0066.md，不进测试。
bool CheckAddErrorVariants(const Side& official, const Side& ours, bool wait) {
  cudaGraph_t og = nullptr;
  cudaGraph_t ug = nullptr;
  if (official.graph_create(&og, 0) != cudaSuccess) {
    EXPECT_TRUE(false);
    return false;
  }
  if (ours.graph_create(&ug, 0) != cudaSuccess) {
    EXPECT_TRUE(false);
    official.graph_destroy(og);
    return false;
  }

  struct cudaExternalSemaphoreSignalNodeParams zs = {};
  struct cudaExternalSemaphoreWaitNodeParams zw = {};
  const void* zp = wait ? (const void*)&zw : (const void*)&zs;

  bool all_ok = true;
  int ro = 0;
  int ru = 0;
  cudaGraphNode_t node = nullptr;

  // 变体 1：全 NULL（out/graph/deps/params 四个同时非法 —— 「两个同时非法」
  // 的加强版）。
  node = nullptr;
  if (wait) {
    ro = static_cast<int>(official.add_ext_sem_wait(nullptr, nullptr, nullptr, 0, nullptr));
    ru = static_cast<int>(ours.add_ext_sem_wait(nullptr, nullptr, nullptr, 0, nullptr));
  } else {
    ro = static_cast<int>(official.add_ext_sem_signal(nullptr, nullptr, nullptr, 0, nullptr));
    ru = static_cast<int>(ours.add_ext_sem_signal(nullptr, nullptr, nullptr, 0, nullptr));
  }
  EXPECT_EQ(ro, ru);
  EXPECT_EQ(ro, kInvalidValue);
  all_ok = all_ok && ro == ru && ro == kInvalidValue;

  // 变体 2：graph NULL + params NULL（两个同时非法）。
  if (wait) {
    ro = static_cast<int>(official.add_ext_sem_wait(&node, nullptr, nullptr, 0, nullptr));
    ru = static_cast<int>(ours.add_ext_sem_wait(&node, nullptr, nullptr, 0, nullptr));
  } else {
    ro = static_cast<int>(official.add_ext_sem_signal(&node, nullptr, nullptr, 0, nullptr));
    ru = static_cast<int>(ours.add_ext_sem_signal(&node, nullptr, nullptr, 0, nullptr));
  }
  EXPECT_EQ(ro, ru);
  EXPECT_EQ(ro, kInvalidValue);
  all_ok = all_ok && ro == ru && ro == kInvalidValue;

  // 变体 3：graph NULL + params 合法（零值）。
  if (wait) {
    ro = static_cast<int>(official.add_ext_sem_wait(
        &node, nullptr, nullptr, 0,
        (const struct cudaExternalSemaphoreWaitNodeParams*)zp));
    ru = static_cast<int>(ours.add_ext_sem_wait(
        &node, nullptr, nullptr, 0,
        (const struct cudaExternalSemaphoreWaitNodeParams*)zp));
  } else {
    ro = static_cast<int>(official.add_ext_sem_signal(
        &node, nullptr, nullptr, 0,
        (const struct cudaExternalSemaphoreSignalNodeParams*)zp));
    ru = static_cast<int>(ours.add_ext_sem_signal(
        &node, nullptr, nullptr, 0,
        (const struct cudaExternalSemaphoreSignalNodeParams*)zp));
  }
  EXPECT_EQ(ro, ru);
  EXPECT_EQ(ro, kInvalidValue);
  all_ok = all_ok && ro == ru && ro == kInvalidValue;

  // 变体 4：graph 合法 + params NULL。
  if (wait) {
    ro = static_cast<int>(official.add_ext_sem_wait(&node, og, nullptr, 0, nullptr));
    ru = static_cast<int>(ours.add_ext_sem_wait(&node, ug, nullptr, 0, nullptr));
  } else {
    ro = static_cast<int>(official.add_ext_sem_signal(&node, og, nullptr, 0, nullptr));
    ru = static_cast<int>(ours.add_ext_sem_signal(&node, ug, nullptr, 0, nullptr));
  }
  EXPECT_EQ(ro, ru);
  EXPECT_EQ(ro, kInvalidValue);
  all_ok = all_ok && ro == ru && ro == kInvalidValue;

  // 变体 5：out NULL + params 合法（零值）（两个同时非法）。
  if (wait) {
    ro = static_cast<int>(official.add_ext_sem_wait(
        nullptr, og, nullptr, 0, (const struct cudaExternalSemaphoreWaitNodeParams*)zp));
    ru = static_cast<int>(ours.add_ext_sem_wait(
        nullptr, ug, nullptr, 0, (const struct cudaExternalSemaphoreWaitNodeParams*)zp));
  } else {
    ro = static_cast<int>(official.add_ext_sem_signal(
        nullptr, og, nullptr, 0,
        (const struct cudaExternalSemaphoreSignalNodeParams*)zp));
    ru = static_cast<int>(ours.add_ext_sem_signal(
        nullptr, ug, nullptr, 0,
        (const struct cudaExternalSemaphoreSignalNodeParams*)zp));
  }
  EXPECT_EQ(ro, ru);
  EXPECT_EQ(ro, kInvalidValue);
  all_ok = all_ok && ro == ru && ro == kInvalidValue;

  // 变体 6：deps NULL + numDeps=5（两个同时非法：deps 与计数不一致）。
  if (wait) {
    ro = static_cast<int>(official.add_ext_sem_wait(
        &node, og, nullptr, 5, (const struct cudaExternalSemaphoreWaitNodeParams*)zp));
    ru = static_cast<int>(ours.add_ext_sem_wait(
        &node, ug, nullptr, 5, (const struct cudaExternalSemaphoreWaitNodeParams*)zp));
  } else {
    ro = static_cast<int>(official.add_ext_sem_signal(
        &node, og, nullptr, 5,
        (const struct cudaExternalSemaphoreSignalNodeParams*)zp));
    ru = static_cast<int>(ours.add_ext_sem_signal(
        &node, ug, nullptr, 5,
        (const struct cudaExternalSemaphoreSignalNodeParams*)zp));
  }
  EXPECT_EQ(ro, ru);
  EXPECT_EQ(ro, kInvalidValue);
  all_ok = all_ok && ro == ru && ro == kInvalidValue;

  // 变体 7：out NULL + graph NULL + params 合法（三个同时非法）。
  if (wait) {
    ro = static_cast<int>(official.add_ext_sem_wait(
        nullptr, nullptr, nullptr, 0, (const struct cudaExternalSemaphoreWaitNodeParams*)zp));
    ru = static_cast<int>(ours.add_ext_sem_wait(
        nullptr, nullptr, nullptr, 0, (const struct cudaExternalSemaphoreWaitNodeParams*)zp));
  } else {
    ro = static_cast<int>(official.add_ext_sem_signal(
        nullptr, nullptr, nullptr, 0,
        (const struct cudaExternalSemaphoreSignalNodeParams*)zp));
    ru = static_cast<int>(ours.add_ext_sem_signal(
        nullptr, nullptr, nullptr, 0,
        (const struct cudaExternalSemaphoreSignalNodeParams*)zp));
  }
  EXPECT_EQ(ro, ru);
  EXPECT_EQ(ro, kInvalidValue);
  all_ok = all_ok && ro == ru && ro == kInvalidValue;

  official.graph_destroy(og);
  ours.graph_destroy(ug);
  return all_ok;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 10 个符号必须是【强定义】（T），不是弱桩（W）（任务书 §六.2）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3d, ProductExportsTenStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kTenSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// ── 产物**不得**在链接期引用驱动 API（本批 dlsym 的 10 个驱动符号）──────────
TEST(GraphA3d, ProductHasNoLinkTimeDriverDependency) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kTenDriverSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 观测钩子：10 个直通入口各 +1（本批没有转发符号 —— 计数即诚实口径）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3d, LocalImplementationIsUsed) {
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

  LocalCountFn count = ProductSymbol<LocalCountFn>("opencuda_cudart_graph_a3d_local_count");
  ASSERT_TRUE(count != nullptr);

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok && ours.ok);

  // 归属反查：确认「官方那侧」拿到的确实是改名副本里的符号。
  EXPECT_TRUE(OwnerPathOf(reinterpret_cast<const void*>(official.add_ext_sem_signal))
                  .find("libcudart") != std::string::npos);

  // 10 个入口各一次调用 +1（用 NULL 快速失败 —— 计数在入口，先于任何校验）。
  const unsigned long long before = count();
  struct cudaExternalSemaphoreSignalNodeParams zero_sig = {};
  struct cudaExternalSemaphoreWaitNodeParams zero_wait = {};
  ours.add_ext_sem_signal(nullptr, nullptr, nullptr, 0, &zero_sig);
  ours.add_ext_sem_wait(nullptr, nullptr, nullptr, 0, &zero_wait);
  ours.get_ext_sem_signal(nullptr, &zero_sig);
  ours.set_ext_sem_signal(nullptr, &zero_sig);
  ours.get_ext_sem_wait(nullptr, &zero_wait);
  ours.set_ext_sem_wait(nullptr, &zero_wait);
  ours.exec_set_ext_sem_signal(nullptr, nullptr, &zero_sig);
  ours.exec_set_ext_sem_wait(nullptr, nullptr, &zero_wait);
  ours.graph_retain_user_object(nullptr, nullptr, 1u, 0u);
  ours.graph_release_user_object(nullptr, nullptr, 1u);
  const unsigned long long after = count();
  EXPECT_EQ(after, before + 10);
}

// ════════════════════════════════════════════════════════════════════════════
// Add 错误路径（signal / wait 各一组）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3d, AddSignalErrorPathsMatchOfficial) {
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
  ASSERT_TRUE(official.ok && ours.ok);
  EXPECT_TRUE(CheckAddErrorVariants(official, ours, false));
}

TEST(GraphA3d, AddWaitErrorPathsMatchOfficial) {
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
  ASSERT_TRUE(official.ok && ours.ok);
  EXPECT_TRUE(CheckAddErrorVariants(official, ours, true));
}

// ════════════════════════════════════════════════════════════════════════════
// Add 成功路径（退化节点夹具）：rc=0 + 节点非空 + 节点类型 8/9 + 带合法 deps
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3d, AddDegenerateSignalNodeSuccess) {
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
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    ASSERT_TRUE(s.graph_create(&g, 0) == cudaSuccess);

    // ① 退化参数（numExtSems=0 + 数组 NULL）→ 0（实测两侧同码）。
    cudaGraphNode_t node = nullptr;
    const int rc = AddDegenerate(s, g, false, &node);
    EXPECT_EQ(rc, kSuccess);
    EXPECT_TRUE(node != nullptr);

    // ② 节点类型 = 8（cudaGraphNodeTypeExtSemaphoreSignal，实测）。
    if (node != nullptr) {
      enum cudaGraphNodeType t = (enum cudaGraphNodeType)(-1);
      EXPECT_TRUE(s.graph_node_get_type(node, &t) == cudaSuccess);
      EXPECT_EQ(static_cast<int>(t), kNodeTypeExtSemSignal);
    }

    // ③ 带合法 deps 的退化节点 → 0（实测）。
    cudaGraphNode_t dep = nullptr;
    ASSERT_TRUE(s.add_empty_node(&dep, g, nullptr, 0) == cudaSuccess);
    struct cudaExternalSemaphoreSignalNodeParams zero = {};
    cudaGraphNode_t node2 = nullptr;
    EXPECT_TRUE(s.add_ext_sem_signal(&node2, g, &dep, 1, &zero) == cudaSuccess);
    EXPECT_TRUE(node2 != nullptr);

    ASSERT_TRUE(s.graph_destroy(g) == cudaSuccess);
  }
}

TEST(GraphA3d, AddDegenerateWaitNodeSuccess) {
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
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;
    cudaGraph_t g = nullptr;
    ASSERT_TRUE(s.graph_create(&g, 0) == cudaSuccess);

    cudaGraphNode_t node = nullptr;
    const int rc = AddDegenerate(s, g, true, &node);
    EXPECT_EQ(rc, kSuccess);
    EXPECT_TRUE(node != nullptr);

    if (node != nullptr) {
      enum cudaGraphNodeType t = (enum cudaGraphNodeType)(-1);
      EXPECT_TRUE(s.graph_node_get_type(node, &t) == cudaSuccess);
      EXPECT_EQ(static_cast<int>(t), kNodeTypeExtSemWait);
    }

    cudaGraphNode_t dep = nullptr;
    ASSERT_TRUE(s.add_empty_node(&dep, g, nullptr, 0) == cudaSuccess);
    struct cudaExternalSemaphoreWaitNodeParams zero = {};
    cudaGraphNode_t node2 = nullptr;
    EXPECT_TRUE(s.add_ext_sem_wait(&node2, g, &dep, 1, &zero) == cudaSuccess);
    EXPECT_TRUE(node2 != nullptr);

    ASSERT_TRUE(s.graph_destroy(g) == cudaSuccess);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// GetParams / SetParams：错误路径 + 退化节点 round-trip + 两侧并排
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3d, GetSetParamsErrorAndRoundTrip) {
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
  ASSERT_TRUE(official.ok && ours.ok);

  for (int family = 0; family < 2; ++family) {  // 0=signal 1=wait
    const bool wait = family == 1;

    // ① 错误路径（两侧并排）：node NULL ×（出参 NULL / 出参合法）。
    {
      struct cudaExternalSemaphoreSignalNodeParams os = {};
      struct cudaExternalSemaphoreWaitNodeParams ow = {};
      int ro = 0;
      int ru = 0;
      if (wait) {
        ro = static_cast<int>(official.get_ext_sem_wait(nullptr, nullptr));
        ru = static_cast<int>(ours.get_ext_sem_wait(nullptr, nullptr));
      } else {
        ro = static_cast<int>(official.get_ext_sem_signal(nullptr, nullptr));
        ru = static_cast<int>(ours.get_ext_sem_signal(nullptr, nullptr));
      }
      EXPECT_EQ(ro, ru);
      EXPECT_EQ(ro, kInvalidValue);
      if (wait) {
        ro = static_cast<int>(official.get_ext_sem_wait(nullptr, &ow));
        ru = static_cast<int>(ours.get_ext_sem_wait(nullptr, &ow));
      } else {
        ro = static_cast<int>(official.get_ext_sem_signal(nullptr, &os));
        ru = static_cast<int>(ours.get_ext_sem_signal(nullptr, &os));
      }
      EXPECT_EQ(ro, ru);
      EXPECT_EQ(ro, kInvalidValue);
    }

    // ② 每侧：退化节点夹具 → 合法节点 + NULL 出参/NULL 参数 → 1；
    //    round-trip：Get → 0 且 numExtSems=0 → Set(零值) → 0 → Get → 仍 0。
    for (int side = 0; side < 2; ++side) {
      const Side& s = (side == 0) ? official : ours;
      cudaGraph_t g = nullptr;
      ASSERT_TRUE(s.graph_create(&g, 0) == cudaSuccess);

      cudaGraphNode_t node = nullptr;
      ASSERT_EQ(AddDegenerate(s, g, wait, &node), kSuccess);
      ASSERT_TRUE(node != nullptr);

      // 合法节点 + NULL 出参 / NULL 参数 → 1（实测）。
      {
        int rc;
        if (wait) {
          rc = static_cast<int>(s.get_ext_sem_wait(node, nullptr));
          EXPECT_EQ(rc, kInvalidValue);
          rc = static_cast<int>(s.set_ext_sem_wait(node, nullptr));
          EXPECT_EQ(rc, kInvalidValue);
        } else {
          rc = static_cast<int>(s.get_ext_sem_signal(node, nullptr));
          EXPECT_EQ(rc, kInvalidValue);
          rc = static_cast<int>(s.set_ext_sem_signal(node, nullptr));
          EXPECT_EQ(rc, kInvalidValue);
        }
      }

      // round-trip（读回的数组指针是驱动内部分配的存储 —— 实测非 NULL，但
      // 指针值不钉，见 SA-0066.md §3）。
      if (wait) {
        struct cudaExternalSemaphoreWaitNodeParams back = {};
        EXPECT_EQ(static_cast<int>(s.get_ext_sem_wait(node, &back)), kSuccess);
        EXPECT_EQ(back.numExtSems, 0u);
        struct cudaExternalSemaphoreWaitNodeParams zero = {};
        EXPECT_EQ(static_cast<int>(s.set_ext_sem_wait(node, &zero)), kSuccess);
        EXPECT_EQ(static_cast<int>(s.get_ext_sem_wait(node, &back)), kSuccess);
        EXPECT_EQ(back.numExtSems, 0u);
      } else {
        struct cudaExternalSemaphoreSignalNodeParams back = {};
        EXPECT_EQ(static_cast<int>(s.get_ext_sem_signal(node, &back)), kSuccess);
        EXPECT_EQ(back.numExtSems, 0u);
        struct cudaExternalSemaphoreSignalNodeParams zero = {};
        EXPECT_EQ(static_cast<int>(s.set_ext_sem_signal(node, &zero)), kSuccess);
        EXPECT_EQ(static_cast<int>(s.get_ext_sem_signal(node, &back)), kSuccess);
        EXPECT_EQ(back.numExtSems, 0u);
      }

      ASSERT_TRUE(s.graph_destroy(g) == cudaSuccess);
    }

    // ③ 两侧并排：同一退化输入下 GetParams 的 rc 与 numExtSems 一致。
    {
      cudaGraph_t og = nullptr;
      cudaGraph_t ug = nullptr;
      ASSERT_TRUE(official.graph_create(&og, 0) == cudaSuccess);
      ASSERT_TRUE(ours.graph_create(&ug, 0) == cudaSuccess);
      cudaGraphNode_t on = nullptr;
      cudaGraphNode_t un = nullptr;
      ASSERT_EQ(AddDegenerate(official, og, wait, &on), kSuccess);
      ASSERT_EQ(AddDegenerate(ours, ug, wait, &un), kSuccess);
      if (wait) {
        struct cudaExternalSemaphoreWaitNodeParams o1 = {};
        struct cudaExternalSemaphoreWaitNodeParams o2 = {};
        const int ro = static_cast<int>(official.get_ext_sem_wait(on, &o1));
        const int ru = static_cast<int>(ours.get_ext_sem_wait(un, &o2));
        EXPECT_EQ(ro, ru);
        EXPECT_EQ(ro, kSuccess);
        EXPECT_EQ(o1.numExtSems, o2.numExtSems);
        EXPECT_EQ(o1.numExtSems, 0u);
      } else {
        struct cudaExternalSemaphoreSignalNodeParams o1 = {};
        struct cudaExternalSemaphoreSignalNodeParams o2 = {};
        const int ro = static_cast<int>(official.get_ext_sem_signal(on, &o1));
        const int ru = static_cast<int>(ours.get_ext_sem_signal(un, &o2));
        EXPECT_EQ(ro, ru);
        EXPECT_EQ(ro, kSuccess);
        EXPECT_EQ(o1.numExtSems, o2.numExtSems);
        EXPECT_EQ(o1.numExtSems, 0u);
      }
      official.graph_destroy(og);
      ours.graph_destroy(ug);
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// ExecSetParams：错误路径（两侧并排）+ 退化节点 → 实例化 → ExecSet round-trip
//
// ⚠ 只到「实例化 + 改参数」为止 —— **不 launch**（全链不进差分，ISSUE-0007；
//   执行语义不在本批范围）。
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3d, ExecSetParamsErrorAndRoundTrip) {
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
  ASSERT_TRUE(official.ok && ours.ok);

  for (int family = 0; family < 2; ++family) {  // 0=signal 1=wait
    const bool wait = family == 1;

    // ① 错误路径（两侧并排，4 个变体，实测全部同码 1）：
    //    a) exec/node/params 全 NULL；
    //    b) exec NULL + node NULL + params 零值；
    //    c) 合法 exec（空图实例化）+ node NULL + params NULL；
    //    d) 合法 exec + node NULL + params 零值。
    {
      cudaGraph_t og = nullptr;
      cudaGraph_t ug = nullptr;
      cudaGraphExec_t oexec = nullptr;
      cudaGraphExec_t uexec = nullptr;
      ASSERT_TRUE(official.graph_create(&og, 0) == cudaSuccess);
      ASSERT_TRUE(ours.graph_create(&ug, 0) == cudaSuccess);
      ASSERT_TRUE(official.graph_instantiate(&oexec, og, 0) == cudaSuccess);
      ASSERT_TRUE(ours.graph_instantiate(&uexec, ug, 0) == cudaSuccess);

      struct cudaExternalSemaphoreSignalNodeParams zs = {};
      struct cudaExternalSemaphoreWaitNodeParams zw = {};

      int ro = 0;
      int ru = 0;
      // a) 全 NULL。
      if (wait) {
        ro = static_cast<int>(official.exec_set_ext_sem_wait(nullptr, nullptr, nullptr));
        ru = static_cast<int>(ours.exec_set_ext_sem_wait(nullptr, nullptr, nullptr));
      } else {
        ro = static_cast<int>(official.exec_set_ext_sem_signal(nullptr, nullptr, nullptr));
        ru = static_cast<int>(ours.exec_set_ext_sem_signal(nullptr, nullptr, nullptr));
      }
      EXPECT_EQ(ro, ru);
      EXPECT_EQ(ro, kInvalidValue);
      // b) exec NULL + params 零值。
      if (wait) {
        ro = static_cast<int>(official.exec_set_ext_sem_wait(nullptr, nullptr, &zw));
        ru = static_cast<int>(ours.exec_set_ext_sem_wait(nullptr, nullptr, &zw));
      } else {
        ro = static_cast<int>(official.exec_set_ext_sem_signal(nullptr, nullptr, &zs));
        ru = static_cast<int>(ours.exec_set_ext_sem_signal(nullptr, nullptr, &zs));
      }
      EXPECT_EQ(ro, ru);
      EXPECT_EQ(ro, kInvalidValue);
      // c) 合法 exec + node NULL + params NULL。
      if (wait) {
        ro = static_cast<int>(official.exec_set_ext_sem_wait(oexec, nullptr, nullptr));
        ru = static_cast<int>(ours.exec_set_ext_sem_wait(uexec, nullptr, nullptr));
      } else {
        ro = static_cast<int>(official.exec_set_ext_sem_signal(oexec, nullptr, nullptr));
        ru = static_cast<int>(ours.exec_set_ext_sem_signal(uexec, nullptr, nullptr));
      }
      EXPECT_EQ(ro, ru);
      EXPECT_EQ(ro, kInvalidValue);
      // d) 合法 exec + node NULL + params 零值。
      if (wait) {
        ro = static_cast<int>(official.exec_set_ext_sem_wait(oexec, nullptr, &zw));
        ru = static_cast<int>(ours.exec_set_ext_sem_wait(uexec, nullptr, &zw));
      } else {
        ro = static_cast<int>(official.exec_set_ext_sem_signal(oexec, nullptr, &zs));
        ru = static_cast<int>(ours.exec_set_ext_sem_signal(uexec, nullptr, &zs));
      }
      EXPECT_EQ(ro, ru);
      EXPECT_EQ(ro, kInvalidValue);

      EXPECT_TRUE(official.graph_exec_destroy(oexec) == cudaSuccess);
      EXPECT_TRUE(ours.graph_exec_destroy(uexec) == cudaSuccess);
      EXPECT_TRUE(official.graph_destroy(og) == cudaSuccess);
      EXPECT_TRUE(ours.graph_destroy(ug) == cudaSuccess);
    }

    // ② round-trip（每侧）：退化节点入图 → 实例化 → 0 → ExecSet(零值) → 0；
    //    ExecSet(NULL 参数) → 1。
    for (int side = 0; side < 2; ++side) {
      const Side& s = (side == 0) ? official : ours;
      cudaGraph_t g = nullptr;
      ASSERT_TRUE(s.graph_create(&g, 0) == cudaSuccess);
      cudaGraphNode_t node = nullptr;
      ASSERT_EQ(AddDegenerate(s, g, wait, &node), kSuccess);
      ASSERT_TRUE(node != nullptr);

      cudaGraphExec_t exec = nullptr;
      const int rc_inst = static_cast<int>(s.graph_instantiate(&exec, g, 0));
      EXPECT_EQ(rc_inst, kSuccess);  // 含退化节点的图可实例化（实测）
      if (exec != nullptr) {
        if (wait) {
          struct cudaExternalSemaphoreWaitNodeParams zero = {};
          EXPECT_EQ(static_cast<int>(s.exec_set_ext_sem_wait(exec, node, &zero)), kSuccess);
          EXPECT_EQ(static_cast<int>(s.exec_set_ext_sem_wait(exec, node, nullptr)),
                    kInvalidValue);
        } else {
          struct cudaExternalSemaphoreSignalNodeParams zero = {};
          EXPECT_EQ(static_cast<int>(s.exec_set_ext_sem_signal(exec, node, &zero)), kSuccess);
          EXPECT_EQ(static_cast<int>(s.exec_set_ext_sem_signal(exec, node, nullptr)),
                    kInvalidValue);
        }
        EXPECT_TRUE(s.graph_exec_destroy(exec) == cudaSuccess);
      }
      ASSERT_TRUE(s.graph_destroy(g) == cudaSuccess);
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// user object：错误路径（两侧并排）+ 超释放饱和
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3d, UserObjectErrorPathsMatchOfficial) {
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
  ASSERT_TRUE(official.ok && ours.ok);

  // 每侧一套夹具（图 + obj(refcount=1)）。错误路径变体都不改引用计数 →
  // 共用一个夹具，最后统一清理。
  ObjFixture fo;
  ObjFixture fu;
  ASSERT_TRUE(fo.Init(official));
  ASSERT_TRUE(fu.Init(ours));

  // Retain 的 7 个错误变体（「两个/多个同时非法」= all0 / all1 /
  // NULL graph+valid object —— 实测两侧同码 1，顺序经返回码不可分辨）。
  struct Variant {
    const char* name;
    cudaGraph_t graph_o;
    cudaGraph_t graph_u;
    cudaUserObject_t obj_o;
    cudaUserObject_t obj_u;
    unsigned int count;
    unsigned int flags;
  };
  const std::vector<Variant> retain_variants = {
      {"all0", nullptr, nullptr, nullptr, nullptr, 0u, 0u},
      {"all1", nullptr, nullptr, nullptr, nullptr, 1u, 0u},
      {"valid_graph_null_object", fo.graph, fu.graph, nullptr, nullptr, 1u, 0u},
      {"null_graph_valid_object", nullptr, nullptr, fo.obj, fu.obj, 1u, 0u},
      {"count_zero", fo.graph, fu.graph, fo.obj, fu.obj, 0u, 0u},
      {"flags_99", fo.graph, fu.graph, fo.obj, fu.obj, 1u, 99u},
      {"count_uint_max", fo.graph, fu.graph, fo.obj, fu.obj, 0xFFFFFFFFu, 0u},
  };
  for (const Variant& v : retain_variants) {
    const int ro = static_cast<int>(
        official.graph_retain_user_object(v.graph_o, v.obj_o, v.count, v.flags));
    const int ru = static_cast<int>(ours.graph_retain_user_object(v.graph_u, v.obj_u, v.count,
                                                                  v.flags));
    EXPECT_EQ(ro, ru);
    EXPECT_EQ(ro, kInvalidValue);
  }

  // Release 的 5 个错误变体（同一批夹具；object 从未被图持有 —— 错误路径
  // 的校验不看这个）。
  const std::vector<Variant> release_variants = {
      {"all0", nullptr, nullptr, nullptr, nullptr, 0u, 0u},
      {"all1", nullptr, nullptr, nullptr, nullptr, 1u, 0u},
      {"valid_graph_null_object", fo.graph, fu.graph, nullptr, nullptr, 1u, 0u},
      {"null_graph_valid_object", nullptr, nullptr, fo.obj, fu.obj, 1u, 0u},
      {"count_zero", fo.graph, fu.graph, fo.obj, fu.obj, 0u, 0u},
  };
  for (const Variant& v : release_variants) {
    const int ro = static_cast<int>(
        official.graph_release_user_object(v.graph_o, v.obj_o, v.count));
    const int ru = static_cast<int>(
        ours.graph_release_user_object(v.graph_u, v.obj_u, v.count));
    EXPECT_EQ(ro, ru);
    EXPECT_EQ(ro, kInvalidValue);
  }

  // ⚠ **超释放不进本测试**（2026-12-05 实测，uo_seq1/2/3 探针，两侧对称）：
  // 「图释放它从未持有的引用」→ rc=0，但**引用计数真的减了**（uo_seq3：
  // create(2) → 图超释放 → 计数 2→1）且析构可能触发（uo_seq1/2：计数 1→0 →
  // dtor=1）；此后再 **graph_destroy → 段错误**（两侧都崩，EXIT=139）。
  // 文档明说「释放不持有的引用是 undefined behavior」→ 这是 UB 区路径，
  // 按 §9.2.1 第 3 条（会段错误的路径不进测试）排除；完整证据记录在
  // docs/reports/surface/SA-0066.md §5。实现侧无需任何配合（UB 是调用方的，
  // 不是 API 的）—— 直通天然与官方一致（uo_seq1 两侧逐 rc 同码）。

  fo.Cleanup(official);
  fu.Cleanup(ours);
}

// ════════════════════════════════════════════════════════════════════════════
// user object：引用计数 round-trip（任务书 §六.5 的主证据；两侧各跑一遍）
//
// 观测手段 = 析构回调事件（NO_DESTRUCTOR_SYNC 下异步 → 只断言「窗口内发生/
// 未发生」，不断言精确时序 —— SA-0060 同款纪律）：
//   ① 基本：create(1) → 图 retain(1) → 用户 release(1) → 300ms 内析构**不**
//      触发（图持着引用）→ 图 release(1) → 2s 内析构触发；
//   ② Move：调用方的引用移动给图 → 只由图释放 → 析构触发；
//   ③ count=2：图拿 2 个 → 逐个释放 → 计数=1 时析构不触发 → 归零触发；
//   ④ graph destroy 释放图持有的引用 → 析构触发。
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphA3d, UserObjectRefcountRoundTrip) {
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
  ASSERT_TRUE(official.ok && ours.ok);

  for (int side = 0; side < 2; ++side) {
    const Side& s = (side == 0) ? official : ours;

    // ── ① 基本 round-trip ─────────────────────────────────────────────────
    {
      ObjFixture f;
      ASSERT_TRUE(f.Init(s));
      EXPECT_EQ(static_cast<int>(s.graph_retain_user_object(f.graph, f.obj, 1u, 0u)),
                kSuccess);
      EXPECT_EQ(static_cast<int>(s.user_obj_release(f.obj, 1u)), kSuccess);
      // 300ms 窗口内析构**不得**触发（图还持着 1 个引用）。
      EXPECT_FALSE(WaitDtor(f.watch, 300));
      EXPECT_EQ(static_cast<int>(s.graph_release_user_object(f.graph, f.obj, 1u)), kSuccess);
      EXPECT_TRUE(WaitDtor(f.watch, 2000));
      ASSERT_TRUE(s.graph_destroy(f.graph) == cudaSuccess);
      f.graph = nullptr;
      f.obj = nullptr;
    }

    // ── ② Move 语义 ───────────────────────────────────────────────────────
    {
      ObjFixture f;
      ASSERT_TRUE(f.Init(s));
      EXPECT_EQ(static_cast<int>(
                    s.graph_retain_user_object(f.graph, f.obj, 1u, kGraphUserObjectMove)),
                kSuccess);
      // Move 之后调用方不再持有 → 只由图释放。
      EXPECT_EQ(static_cast<int>(s.graph_release_user_object(f.graph, f.obj, 1u)), kSuccess);
      EXPECT_TRUE(WaitDtor(f.watch, 2000));
      ASSERT_TRUE(s.graph_destroy(f.graph) == cudaSuccess);
      f.graph = nullptr;
      f.obj = nullptr;
    }

    // ── ③ count=2 ─────────────────────────────────────────────────────────
    {
      ObjFixture f;
      ASSERT_TRUE(f.Init(s));
      EXPECT_EQ(static_cast<int>(s.graph_retain_user_object(f.graph, f.obj, 2u, 0u)),
                kSuccess);
      EXPECT_EQ(static_cast<int>(s.graph_release_user_object(f.graph, f.obj, 1u)), kSuccess);
      EXPECT_EQ(static_cast<int>(s.user_obj_release(f.obj, 1u)), kSuccess);
      // 引用计数 = 1（图还持有 1 个）→ 析构不得触发。
      EXPECT_FALSE(WaitDtor(f.watch, 300));
      EXPECT_EQ(static_cast<int>(s.graph_release_user_object(f.graph, f.obj, 1u)), kSuccess);
      EXPECT_TRUE(WaitDtor(f.watch, 2000));
      ASSERT_TRUE(s.graph_destroy(f.graph) == cudaSuccess);
      f.graph = nullptr;
      f.obj = nullptr;
    }

    // ── ④ graph destroy 释放图持有的引用 ──────────────────────────────────
    {
      ObjFixture f;
      ASSERT_TRUE(f.Init(s));
      EXPECT_EQ(static_cast<int>(s.graph_retain_user_object(f.graph, f.obj, 1u, 0u)),
                kSuccess);
      EXPECT_EQ(static_cast<int>(s.user_obj_release(f.obj, 1u)), kSuccess);
      // 现在计数 = 1（图持有）→ destroy 图 → 析构触发。
      ASSERT_TRUE(s.graph_destroy(f.graph) == cudaSuccess);
      f.graph = nullptr;
      EXPECT_TRUE(WaitDtor(f.watch, 2000));
      f.obj = nullptr;
    }
  }
}
