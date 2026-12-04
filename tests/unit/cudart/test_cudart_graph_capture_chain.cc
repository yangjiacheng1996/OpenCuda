// OpenCuda · 单元测试 · libcudart「CUDA Graph 捕获 → 实例化 → 启动」必需链（8 个符号）
//
// 任务：T-m7-runtime-graph-capture-chain · SA-0035
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 这一族**没有数值**（不搬字节、不算浮点）→ 验收判据是**行为完全一致**：
//   * 返回码**逐字相等**（含错误路径）；
//   * 出参的**写入语义**一致（哪些出参被写、哪些保持原值）；
//   * 捕获链的**节点数 + 节点类型序列**一致。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 对每一个场景：
//   * 从**产物**（我们那份）dlsym 取一份；
//   * 从**改名副本**（官方那份）dlsym 取一份；
//   * 在**同一个进程**里对**同一类输入**各做一次 → 比对返回值与出参。
//
// ⚠ **为什么必须用「改名副本」**：见 tests/unit/cudart/cudart_test_support.h
//   的说明（soname 去重会造成「假绿」）。
//
// ⚠ **捕获状态是【进程级】的**：一次没关掉的捕获会污染后面的所有场景
//   （实测踩过：Global 捕获开着时，后面的 memcpy 全部变成 906、
//   instantiate 变成 900）。→ 本文件的每个用例都**确保捕获被关掉**。
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 改名副本 / 产物没准备好 → SKIP（不是失败）；理由同 cudart_test_support.h。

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

// ── 这 8 个符号的函数指针类型（**显式**写，不用 decltype）────────────────
using BeginCaptureFn = cudaError_t (*)(cudaStream_t, enum cudaStreamCaptureMode);
using EndCaptureFn = cudaError_t (*)(cudaStream_t, cudaGraph_t*);
using GetCaptureInfoFn = cudaError_t (*)(cudaStream_t, enum cudaStreamCaptureStatus*,
                                        unsigned long long*, cudaGraph_t*, const cudaGraphNode_t**,
                                        const cudaGraphEdgeData**, size_t*);
using ExchangeCaptureModeFn = cudaError_t (*)(enum cudaStreamCaptureMode*);
using GraphGetNodesFn = cudaError_t (*)(cudaGraph_t, cudaGraphNode_t*, size_t*);
using GraphInstantiateFn = cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
using GraphDestroyFn = cudaError_t (*)(cudaGraph_t);
using GraphLaunchFn = cudaError_t (*)(cudaGraphExec_t, cudaStream_t);

// 两侧都用到的辅助。
using StreamCreateFn = cudaError_t (*)(cudaStream_t*);
using StreamDestroyFn = cudaError_t (*)(cudaStream_t);
using StreamSyncFn = cudaError_t (*)(cudaStream_t);
using MallocFn = cudaError_t (*)(void**, size_t);
using FreeFn = cudaError_t (*)(void*);
using MemsetFn = cudaError_t (*)(void*, int, size_t);
using Memcpy2DAsyncFn = cudaError_t (*)(void*, size_t, const void*, size_t, size_t, size_t,
                                         cudaMemcpyKind, cudaStream_t);
using SetDeviceFn = cudaError_t (*)(int);
using LocalCountFn = unsigned long long (*)(void);
using DriverNodeGetTypeFn = CUresult (*)(CUgraphNode, CUgraphNodeType*);

// 这 8 个符号（产物级检查 + 计数口径）。
const char* const kEightSymbols[] = {
    "cudaStreamBeginCapture",
    "cudaStreamEndCapture",
    "cudaStreamGetCaptureInfo",
    "cudaThreadExchangeStreamCaptureMode",
    "cudaGraphGetNodes",
    "cudaGraphInstantiateWithFlags",
    "cudaGraphDestroy",
    "cudaGraphLaunch",
};

// 官方实测（2026-12-04，CUDA 13.0 · RTX 4070 Laptop sm_89）的行为常量。
constexpr int kSuccess = 0;
constexpr int kInvalidValue = 1;               // cudaErrorInvalidValue
constexpr int kIllegalState = 401;             // cudaErrorIllegalState
constexpr int kStreamCaptureUnsupported = 900; // cudaErrorStreamCaptureUnsupported

// ── 「一侧」的完整符号集 ───────────────────────────────────────────────────
//
// 「官方那侧」= 改名副本；「我们那侧」= 本项目的产物。
struct Side {
  const char* name = "";
  BeginCaptureFn begin_capture = nullptr;
  EndCaptureFn end_capture = nullptr;
  GetCaptureInfoFn get_capture_info = nullptr;
  ExchangeCaptureModeFn exchange_mode = nullptr;
  GraphGetNodesFn get_nodes = nullptr;
  GraphInstantiateFn instantiate = nullptr;
  GraphDestroyFn destroy = nullptr;
  GraphLaunchFn launch = nullptr;
  StreamCreateFn stream_create = nullptr;
  StreamDestroyFn stream_destroy = nullptr;
  StreamSyncFn stream_sync = nullptr;
  MallocFn malloc_fn = nullptr;
  FreeFn free_fn = nullptr;
  MemsetFn memset_fn = nullptr;
  Memcpy2DAsyncFn memcpy2d_async = nullptr;
  bool ok = false;
};

Side LoadOfficial() {
  Side s;
  s.name = "官方";
  s.begin_capture = OfficialSymbol<BeginCaptureFn>("cudaStreamBeginCapture");
  s.end_capture = OfficialSymbol<EndCaptureFn>("cudaStreamEndCapture");
  s.get_capture_info = OfficialSymbol<GetCaptureInfoFn>("cudaStreamGetCaptureInfo");
  s.exchange_mode = OfficialSymbol<ExchangeCaptureModeFn>("cudaThreadExchangeStreamCaptureMode");
  s.get_nodes = OfficialSymbol<GraphGetNodesFn>("cudaGraphGetNodes");
  s.instantiate = OfficialSymbol<GraphInstantiateFn>("cudaGraphInstantiateWithFlags");
  s.destroy = OfficialSymbol<GraphDestroyFn>("cudaGraphDestroy");
  s.launch = OfficialSymbol<GraphLaunchFn>("cudaGraphLaunch");
  s.stream_create = OfficialSymbol<StreamCreateFn>("cudaStreamCreate");
  s.stream_destroy = OfficialSymbol<StreamDestroyFn>("cudaStreamDestroy");
  s.stream_sync = OfficialSymbol<StreamSyncFn>("cudaStreamSynchronize");
  s.malloc_fn = OfficialSymbol<MallocFn>("cudaMalloc");
  s.free_fn = OfficialSymbol<FreeFn>("cudaFree");
  s.memset_fn = OfficialSymbol<MemsetFn>("cudaMemset");
  s.memcpy2d_async = OfficialSymbol<Memcpy2DAsyncFn>("cudaMemcpy2DAsync");
  s.ok = s.begin_capture && s.end_capture && s.get_capture_info && s.exchange_mode &&
         s.get_nodes && s.instantiate && s.destroy && s.launch && s.stream_create &&
         s.stream_destroy && s.stream_sync && s.malloc_fn && s.free_fn && s.memset_fn &&
         s.memcpy2d_async;
  return s;
}

Side LoadOurs() {
  Side s;
  s.name = "我们";
  s.begin_capture = ProductSymbol<BeginCaptureFn>("cudaStreamBeginCapture");
  s.end_capture = ProductSymbol<EndCaptureFn>("cudaStreamEndCapture");
  s.get_capture_info = ProductSymbol<GetCaptureInfoFn>("cudaStreamGetCaptureInfo");
  s.exchange_mode = ProductSymbol<ExchangeCaptureModeFn>("cudaThreadExchangeStreamCaptureMode");
  s.get_nodes = ProductSymbol<GraphGetNodesFn>("cudaGraphGetNodes");
  s.instantiate = ProductSymbol<GraphInstantiateFn>("cudaGraphInstantiateWithFlags");
  s.destroy = ProductSymbol<GraphDestroyFn>("cudaGraphDestroy");
  s.launch = ProductSymbol<GraphLaunchFn>("cudaGraphLaunch");
  s.stream_create = ProductSymbol<StreamCreateFn>("cudaStreamCreate");
  s.stream_destroy = ProductSymbol<StreamDestroyFn>("cudaStreamDestroy");
  s.stream_sync = ProductSymbol<StreamSyncFn>("cudaStreamSynchronize");
  s.malloc_fn = ProductSymbol<MallocFn>("cudaMalloc");
  s.free_fn = ProductSymbol<FreeFn>("cudaFree");
  s.memset_fn = ProductSymbol<MemsetFn>("cudaMemset");
  s.memcpy2d_async = ProductSymbol<Memcpy2DAsyncFn>("cudaMemcpy2DAsync");
  s.ok = s.begin_capture && s.end_capture && s.get_capture_info && s.exchange_mode &&
         s.get_nodes && s.instantiate && s.destroy && s.launch && s.stream_create &&
         s.stream_destroy && s.stream_sync && s.malloc_fn && s.free_fn && s.memset_fn &&
         s.memcpy2d_async;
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

// 驱动的「取节点类型」（节点本来就是驱动对象 → 与「哪一份 runtime 建的图」无关）。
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

// 捕获链跑一遍，返回「节点数 + 节点类型序列」。
struct ChainResult {
  int begin_rc = -1;
  int memcpy_rc = -1;
  int end_rc = -1;
  int instantiate_rc = -1;
  int launch_rc = -1;
  int sync_rc = -1;
  size_t node_count = 0;
  std::vector<int> node_types;
};

ChainResult RunCaptureChain(const Side& s) {
  ChainResult result;
  DriverNodeGetTypeFn node_type = DriverNodeType();

  void* device_a = nullptr;
  void* device_b = nullptr;
  if (s.malloc_fn(&device_a, 4096) != cudaSuccess ||
      s.malloc_fn(&device_b, 4096) != cudaSuccess) {
    return result;
  }
  s.memset_fn(device_a, 0, 4096);
  s.memset_fn(device_b, 0, 4096);

  cudaStream_t capture_stream = nullptr;
  if (s.stream_create(&capture_stream) != cudaSuccess) {
    s.free_fn(device_a);
    s.free_fn(device_b);
    return result;
  }
  // ⚠ 用 **ThreadLocal**：Global 捕获是**进程级**的 → 会污染别的用例。
  result.begin_rc = static_cast<int>(
      s.begin_capture(capture_stream, cudaStreamCaptureModeThreadLocal));
  result.memcpy_rc = static_cast<int>(s.memcpy2d_async(device_b, 128, device_a, 128, 64, 4,
                                                        cudaMemcpyDeviceToDevice,
                                                        capture_stream));
  cudaGraph_t graph = nullptr;
  result.end_rc = static_cast<int>(s.end_capture(capture_stream, &graph));
  if (graph != nullptr) {
    size_t count = 0;
    s.get_nodes(graph, nullptr, &count);
    result.node_count = count;
    if (count > 0 && count < 64 && node_type != nullptr) {
      std::vector<cudaGraphNode_t> nodes(count);
      s.get_nodes(graph, nodes.data(), &count);
      for (size_t i = 0; i < count; ++i) {
        CUgraphNodeType type = static_cast<CUgraphNodeType>(-1);
        node_type(reinterpret_cast<CUgraphNode>(nodes[i]), &type);
        result.node_types.push_back(static_cast<int>(type));
      }
    }
    cudaGraphExec_t exec = nullptr;
    result.instantiate_rc = static_cast<int>(s.instantiate(&exec, graph, 0ull));
    if (exec != nullptr) {
      cudaStream_t run_stream = nullptr;
      if (s.stream_create(&run_stream) == cudaSuccess) {
        result.launch_rc = static_cast<int>(s.launch(exec, run_stream));
        result.sync_rc = static_cast<int>(s.stream_sync(run_stream));
        s.stream_destroy(run_stream);
      }
    }
    s.destroy(graph);
  }
  s.stream_destroy(capture_stream);
  s.free_fn(device_a);
  s.free_fn(device_b);
  return result;
}

// 两张捕获链的结果是否一致（节点数 + 类型序列逐项）。
bool SameChain(const ChainResult& a, const ChainResult& b) {
  return a.begin_rc == b.begin_rc && a.memcpy_rc == b.memcpy_rc && a.end_rc == b.end_rc &&
         a.instantiate_rc == b.instantiate_rc && a.launch_rc == b.launch_rc &&
         a.sync_rc == b.sync_rc && a.node_count == b.node_count &&
         a.node_types == b.node_types;
}

// ── 捕获模式交换的探针（跑完把线程模式还原）───────────────────────────────
//
// 语义（官方实测）：`*mode` ← **当前**的线程捕获模式；当前模式 ← 调用方传入的值。
//   第一次（传入 77）→ *mode = 当前模式；当前模式 = 77
//   第二次（传入 88）→ *mode = 77；当前模式 = 88
struct ExchangeResult {
  int rc1 = -1;
  int value1 = -1;
  int rc2 = -1;
  int value2 = -1;
};

ExchangeResult ProbeExchange(ExchangeCaptureModeFn fn, enum cudaStreamCaptureMode saved) {
  ExchangeResult result;
  enum cudaStreamCaptureMode first = static_cast<enum cudaStreamCaptureMode>(77);
  result.rc1 = static_cast<int>(fn(&first));
  result.value1 = static_cast<int>(first);
  enum cudaStreamCaptureMode second = static_cast<enum cudaStreamCaptureMode>(88);
  result.rc2 = static_cast<int>(fn(&second));
  result.value2 = static_cast<int>(second);
  // 还原线程捕获模式（否则会污染下一次调用）。
  enum cudaStreamCaptureMode restore = saved;
  fn(&restore);
  return result;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 8 个符号必须是【强定义】（T），不是弱桩（W）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphCaptureChain, ProductExportsEightStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char* symbol : kEightSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// ── 产物**不得**在链接期引用驱动 API ───────────────────────────────────────
//
// 判据：产物的 .dynsym 里**不能**出现任何 cuStream* / cuGraph* / cuThread*
// 的 UND（未定义）条目 → 驱动符号必须走 dlsym。
TEST(GraphCaptureChain, ProductHasNoLinkTimeDriverDependency) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  const char* const driver_symbols[] = {
      "cuStreamBeginCapture",     "cuStreamBeginCapture_v2",
      "cuStreamEndCapture",       "cuStreamGetCaptureInfo",
      "cuStreamGetCaptureInfo_v2", "cuStreamGetCaptureInfo_v3",
      "cuThreadExchangeStreamCaptureMode",
      "cuGraphGetNodes",          "cuGraphInstantiate",
      "cuGraphInstantiateWithFlags", "cuGraphDestroy",
      "cuGraphLaunch",
  };
  for (const char* symbol : driver_symbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 观测钩子：证明走的是本地路径（驱动 API 直通）而不是转发
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphCaptureChain, LocalImplementationIsUsed) {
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
      ProductSymbol<LocalCountFn>("opencuda_cudart_graph_capture_local_count");
  ASSERT_TRUE(count != nullptr);

  BeginCaptureFn ours = ProductSymbol<BeginCaptureFn>("cudaStreamBeginCapture");
  ASSERT_TRUE(ours != nullptr);

  const unsigned long long before = count();
  // 对 legacy 流调用 → 官方实测返回 900（不崩、不开捕获）。
  ours(nullptr, cudaStreamCaptureModeGlobal);
  const unsigned long long after = count();
  EXPECT_EQ(after, before + 1);
}

// ════════════════════════════════════════════════════════════════════════════
// 8 个符号：返回值与官方**逐项一致**
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphCaptureChain, ReturnCodesMatchOfficialExactly) {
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
  ASSERT_TRUE(official.ok);
  ASSERT_TRUE(ours.ok);

  // 归属反查：确认「官方那侧」拿到的确实是改名副本里的符号。
  EXPECT_TRUE(OwnerPathOf(reinterpret_cast<const void*>(official.begin_capture))
                  .find("libcudart") != std::string::npos);

  // ── 1) cudaStreamBeginCapture ────────────────────────────────────────────
  //  legacy 流（stream == 0）→ 900（cudaErrorStreamCaptureUnsupported）
  EXPECT_EQ(static_cast<int>(official.begin_capture(nullptr, cudaStreamCaptureModeGlobal)),
            kStreamCaptureUnsupported);
  EXPECT_EQ(static_cast<int>(ours.begin_capture(nullptr, cudaStreamCaptureModeGlobal)),
            kStreamCaptureUnsupported);

  //  cudaStreamPerThread → 0（可捕获）
  {
    cudaStream_t per_thread = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(2));
    EXPECT_EQ(static_cast<int>(
                  official.begin_capture(per_thread, cudaStreamCaptureModeThreadLocal)),
              kSuccess);
    cudaGraph_t graph = nullptr;
    official.end_capture(per_thread, &graph);
    if (graph != nullptr) {
      official.destroy(graph);
    }
    EXPECT_EQ(static_cast<int>(ours.begin_capture(per_thread, cudaStreamCaptureModeThreadLocal)),
              kSuccess);
    graph = nullptr;
    ours.end_capture(per_thread, &graph);
    if (graph != nullptr) {
      ours.destroy(graph);
    }
  }

  //  普通流 + 非法 mode → 1（cudaErrorInvalidValue）
  {
    cudaStream_t stream = nullptr;
    ASSERT_TRUE(official.stream_create(&stream) == cudaSuccess);
    EXPECT_EQ(static_cast<int>(
                  official.begin_capture(stream, static_cast<enum cudaStreamCaptureMode>(99))),
              kInvalidValue);
    EXPECT_EQ(static_cast<int>(
                  ours.begin_capture(stream, static_cast<enum cudaStreamCaptureMode>(99))),
              kInvalidValue);
    official.stream_destroy(stream);
  }

  // ── 2) cudaStreamEndCapture ──────────────────────────────────────────────
  //  在**不在捕获**的流上 → 401（cudaErrorIllegalState），且 pGraph 被写成 NULL
  {
    cudaStream_t stream = nullptr;
    ASSERT_TRUE(official.stream_create(&stream) == cudaSuccess);
    cudaGraph_t official_graph = reinterpret_cast<cudaGraph_t>(static_cast<uintptr_t>(0xdeadbeef));
    const int official_rc = static_cast<int>(official.end_capture(stream, &official_graph));
    EXPECT_EQ(official_rc, kIllegalState);
    EXPECT_TRUE(official_graph == nullptr);

    cudaGraph_t our_graph = reinterpret_cast<cudaGraph_t>(static_cast<uintptr_t>(0xdeadbeef));
    const int our_rc = static_cast<int>(ours.end_capture(stream, &our_graph));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_TRUE(our_graph == nullptr);
    official.stream_destroy(stream);
  }

  // ── 3) cudaStreamGetCaptureInfo ──────────────────────────────────────────
  //  出参全 NULL → 1（captureStatus_out 不能为 NULL）
  {
    cudaStream_t stream = nullptr;
    ASSERT_TRUE(official.stream_create(&stream) == cudaSuccess);
    const int official_rc = static_cast<int>(official.get_capture_info(
        stream, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
    const int our_rc =
        static_cast<int>(ours.get_capture_info(stream, nullptr, nullptr, nullptr, nullptr,
                                                nullptr, nullptr));
    EXPECT_EQ(official_rc, kInvalidValue);
    EXPECT_EQ(our_rc, official_rc);
    official.stream_destroy(stream);
  }

  // ── 4) cudaGraphGetNodes ─────────────────────────────────────────────────
  //  graph == NULL → 1，且 numNodes **不被写**
  {
    size_t official_count = 12345;
    const int official_rc =
        static_cast<int>(official.get_nodes(nullptr, nullptr, &official_count));
    EXPECT_EQ(official_rc, kInvalidValue);
    EXPECT_EQ(official_count, static_cast<size_t>(12345));

    size_t our_count = 12345;
    const int our_rc = static_cast<int>(ours.get_nodes(nullptr, nullptr, &our_count));
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(our_count, static_cast<size_t>(12345));
  }

  // ── 5) cudaGraphLaunch ───────────────────────────────────────────────────
  //  exec == NULL → 1
  {
    cudaStream_t stream = nullptr;
    ASSERT_TRUE(official.stream_create(&stream) == cudaSuccess);
    const int official_rc = static_cast<int>(official.launch(nullptr, stream));
    const int our_rc = static_cast<int>(ours.launch(nullptr, stream));
    EXPECT_EQ(official_rc, kInvalidValue);
    EXPECT_EQ(our_rc, official_rc);
    official.stream_destroy(stream);
  }

  // ── 6) cudaGraphDestroy ──────────────────────────────────────────────────
  //  graph == NULL → 1
  {
    const int official_rc = static_cast<int>(official.destroy(nullptr));
    const int our_rc = static_cast<int>(ours.destroy(nullptr));
    EXPECT_EQ(official_rc, kInvalidValue);
    EXPECT_EQ(our_rc, official_rc);
  }

  // ── 7) cudaGraphInstantiateWithFlags ─────────────────────────────────────
  //  graph == NULL → 1；且 **pGraphExec 不被写**（官方实测：出参保持原值）
  {
    cudaGraphExec_t official_exec = reinterpret_cast<cudaGraphExec_t>(static_cast<uintptr_t>(0x1));
    const int official_rc =
        static_cast<int>(official.instantiate(&official_exec, nullptr, 0ull));
    cudaGraphExec_t our_exec = reinterpret_cast<cudaGraphExec_t>(static_cast<uintptr_t>(0x1));
    const int our_rc = static_cast<int>(ours.instantiate(&our_exec, nullptr, 0ull));
    EXPECT_EQ(official_rc, kInvalidValue);
    EXPECT_EQ(our_rc, official_rc);
    // 失败时官方**不写** pGraphExec → 调用方的原值必须保持不变。
    EXPECT_TRUE(official_exec == reinterpret_cast<cudaGraphExec_t>(static_cast<uintptr_t>(0x1)));
    EXPECT_TRUE(our_exec == reinterpret_cast<cudaGraphExec_t>(static_cast<uintptr_t>(0x1)));
  }
}

// ════════════════════════════════════════════════════════════════════════════
// cudaStreamGetCaptureInfo 的出参**写入语义**（哪些写、哪些不写）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphCaptureChain, CaptureInfoOutParamsMatchOfficial) {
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
  ASSERT_TRUE(official.ok);
  ASSERT_TRUE(ours.ok);

  // ── 非捕获流：只写 status，其余出参**一个都不写** ────────────────────────
  {
    cudaStream_t stream = nullptr;
    ASSERT_TRUE(official.stream_create(&stream) == cudaSuccess);

    enum cudaStreamCaptureStatus official_status = static_cast<enum cudaStreamCaptureStatus>(99);
    unsigned long long official_id = 0xAAAA;
    cudaGraph_t official_graph = reinterpret_cast<cudaGraph_t>(static_cast<uintptr_t>(0xBBBB));
    const cudaGraphNode_t* official_deps = reinterpret_cast<const cudaGraphNode_t*>(0xCCCC);
    const cudaGraphEdgeData* official_edges = reinterpret_cast<const cudaGraphEdgeData*>(0xDDDD);
    size_t official_ndeps = 0xEEEE;
    const int official_rc = static_cast<int>(official.get_capture_info(
        stream, &official_status, &official_id, &official_graph, &official_deps,
        &official_edges, &official_ndeps));

    enum cudaStreamCaptureStatus our_status = static_cast<enum cudaStreamCaptureStatus>(99);
    unsigned long long our_id = 0xAAAA;
    cudaGraph_t our_graph = reinterpret_cast<cudaGraph_t>(static_cast<uintptr_t>(0xBBBB));
    const cudaGraphNode_t* our_deps = reinterpret_cast<const cudaGraphNode_t*>(0xCCCC);
    const cudaGraphEdgeData* our_edges = reinterpret_cast<const cudaGraphEdgeData*>(0xDDDD);
    size_t our_ndeps = 0xEEEE;
    const int our_rc = static_cast<int>(ours.get_capture_info(
        stream, &our_status, &our_id, &our_graph, &our_deps, &our_edges, &our_ndeps));

    EXPECT_EQ(official_rc, kSuccess);
    EXPECT_EQ(our_rc, official_rc);
    EXPECT_EQ(static_cast<int>(official_status), static_cast<int>(cudaStreamCaptureStatusNone));
    EXPECT_EQ(static_cast<int>(our_status), static_cast<int>(official_status));
    // 其余出参保持调用方的原值（官方不写 → 我们也不能写）。
    EXPECT_EQ(our_id, official_id);
    EXPECT_EQ(our_id, static_cast<unsigned long long>(0xAAAA));
    EXPECT_TRUE(our_graph == official_graph);
    EXPECT_TRUE(our_deps == official_deps);
    EXPECT_TRUE(our_edges == official_edges);
    EXPECT_EQ(our_ndeps, official_ndeps);
    EXPECT_EQ(our_ndeps, static_cast<size_t>(0xEEEE));

    official.stream_destroy(stream);
  }

  // ── 捕获中：status=Active(1)、graph 非空、deps/edges 为 NULL、ndeps=0 ───
  {
    cudaStream_t stream = nullptr;
    ASSERT_TRUE(official.stream_create(&stream) == cudaSuccess);
    ASSERT_TRUE(official.begin_capture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);

    enum cudaStreamCaptureStatus status = static_cast<enum cudaStreamCaptureStatus>(99);
    unsigned long long id = 0;
    cudaGraph_t graph = nullptr;
    const cudaGraphNode_t* deps = reinterpret_cast<const cudaGraphNode_t*>(0xCCCC);
    const cudaGraphEdgeData* edges = reinterpret_cast<const cudaGraphEdgeData*>(0xDDDD);
    size_t ndeps = 0xEEEE;
    const int rc = static_cast<int>(
        ours.get_capture_info(stream, &status, &id, &graph, &deps, &edges, &ndeps));
    EXPECT_EQ(rc, kSuccess);
    EXPECT_EQ(static_cast<int>(status), static_cast<int>(cudaStreamCaptureStatusActive));
    EXPECT_TRUE(graph != nullptr);
    EXPECT_TRUE(deps == nullptr);
    EXPECT_TRUE(edges == nullptr);
    EXPECT_EQ(ndeps, static_cast<size_t>(0));

    cudaGraph_t ended = nullptr;
    ours.end_capture(stream, &ended);
    if (ended != nullptr) {
      ours.destroy(ended);
    }
    official.stream_destroy(stream);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// cudaThreadExchangeStreamCaptureMode 的**交换**语义
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphCaptureChain, ThreadExchangeModeSemanticsMatchOfficial) {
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
  ASSERT_TRUE(official.ok);
  ASSERT_TRUE(ours.ok);

  // 线程捕获模式是**进程级**的状态 → 两边必须**轮流**测，且每次都还原。
  //   （不还原的话：官方那次把模式改成 77，我们那次读到的「当前模式」就是 77 →
  //    两边天然对不上。这是测试的组织问题，不是行为差异。）
  //
  // 先读出当前模式（把读到的值原样换回去 → 当前模式不变）。
  enum cudaStreamCaptureMode saved = cudaStreamCaptureModeGlobal;
  ours.exchange_mode(&saved);

  const ExchangeResult official_result = ProbeExchange(official.exchange_mode, saved);
  const ExchangeResult our_result = ProbeExchange(ours.exchange_mode, saved);

  EXPECT_EQ(official_result.rc1, kSuccess);
  EXPECT_EQ(our_result.rc1, official_result.rc1);
  EXPECT_EQ(our_result.value1, official_result.value1);
  EXPECT_EQ(our_result.rc2, official_result.rc2);
  EXPECT_EQ(our_result.value2, official_result.value2);

  // 具体的形状（把官方实测值钉死）：
  //   第一次交换 → *mode ← **当前**模式（= saved）；当前模式 ← 77
  //   第二次交换 → *mode ← 77（第一次传进去的那个值）；当前模式 ← 88
  EXPECT_EQ(our_result.value1, static_cast<int>(saved));
  EXPECT_EQ(our_result.value2, 77);
}

// ════════════════════════════════════════════════════════════════════════════
// NULL 入参：官方**段错误**，我们返回错误码（**本批唯一的差异**）
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphCaptureChain, NullModePointerReturnsErrorInsteadOfCrashing) {
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  const Side ours = LoadOurs();
  if (!ours.ok) {
    SKIP_TEST("产物里的符号不完整");
  }

  // 官方在这里会**段错误**（实测）→ 我们不能崩。
  const int rc = static_cast<int>(ours.exchange_mode(nullptr));
  EXPECT_EQ(rc, kInvalidValue);
}

// ════════════════════════════════════════════════════════════════════════════
// 捕获链：节点数 + 节点类型序列，官方 vs 我们
// ════════════════════════════════════════════════════════════════════════════

TEST(GraphCaptureChain, CaptureChainNodeSequenceMatchesOfficial) {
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
  if (DriverNodeType() == nullptr) {
    SKIP_TEST("找不到 libcuda.so.1（取不到 cuGraphNodeGetType）");
  }

  const Side official = LoadOfficial();
  const Side ours = LoadOurs();
  ASSERT_TRUE(official.ok);
  ASSERT_TRUE(ours.ok);

  const ChainResult official_chain = RunCaptureChain(official);
  const ChainResult our_chain = RunCaptureChain(ours);

  // 整体比对（节点数 + 类型序列 + 每一段返回值）。
  EXPECT_TRUE(SameChain(our_chain, official_chain));

  EXPECT_EQ(official_chain.begin_rc, kSuccess);
  EXPECT_EQ(our_chain.begin_rc, official_chain.begin_rc);
  EXPECT_EQ(our_chain.memcpy_rc, official_chain.memcpy_rc);
  EXPECT_EQ(our_chain.end_rc, official_chain.end_rc);

  // 节点数必须逐项相同。
  EXPECT_EQ(our_chain.node_count, official_chain.node_count);
  // 节点类型序列必须逐项相同。
  EXPECT_EQ(our_chain.node_types.size(), official_chain.node_types.size());
  const size_t common = our_chain.node_types.size() < official_chain.node_types.size()
                            ? our_chain.node_types.size()
                            : official_chain.node_types.size();
  for (size_t i = 0; i < common; ++i) {
    EXPECT_EQ(our_chain.node_types[i], official_chain.node_types[i]);
  }

  // 实例化与启动也要一致。
  EXPECT_EQ(our_chain.instantiate_rc, official_chain.instantiate_rc);
  EXPECT_EQ(our_chain.launch_rc, official_chain.launch_rc);
  EXPECT_EQ(our_chain.sync_rc, official_chain.sync_rc);
}

// ── 捕获链的**具体形状**（把官方实测值钉死，避免两边一起错）──────────────
//
// 官方实测（CUDA 13.0）：捕获一个 cudaMemcpy2DAsync → **1 个节点**，类型是
// Memcpy（cudaGraphNodeTypeMemcpy = 1）。
TEST(GraphCaptureChain, CaptureChainHasOneMemcpyNode) {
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
  if (DriverNodeType() == nullptr) {
    SKIP_TEST("找不到 libcuda.so.1（取不到 cuGraphNodeGetType）");
  }

  const Side ours = LoadOurs();
  ASSERT_TRUE(ours.ok);

  const ChainResult chain = RunCaptureChain(ours);
  EXPECT_EQ(chain.node_count, static_cast<size_t>(1));
  ASSERT_TRUE(chain.node_types.size() == 1);
  EXPECT_EQ(chain.node_types[0], static_cast<int>(cudaGraphNodeTypeMemcpy));
}
