// OpenCuda · libcudart · graph · 「捕获 → 实例化 → 启动」必需链（8 个符号）
//
// 任务：T-m7-runtime-graph-capture-chain · SA-0035
//
// ── 本文件负责的 8 个符号 ───────────────────────────────────────────────────
//
//   cudaStreamBeginCapture                cudaStreamEndCapture
//   cudaStreamGetCaptureInfo             cudaThreadExchangeStreamCaptureMode
//   cudaGraphGetNodes                    cudaGraphInstantiateWithFlags
//   cudaGraphDestroy                     cudaGraphLaunch
//
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（只抄声明，不抄实现）。
// 本文件**不复写**那 8 条原型：一来头文件已经随 toolkit 提供，
// 二来避免 tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」
// 误判成「已实现的强定义」（它不区分注释与代码，见 runtime_vdpau.cc）。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、为什么这 8 个能「自研」而不用转发
// ════════════════════════════════════════════════════════════════════════════
//
// 官方这一族是**驱动 API 的薄封装**：runtime 的「流 / 捕获模式 / 捕获状态」
// 翻译成驱动的同款参数，交给驱动去做；出参再原样搬回来。
// → 我们走**同一条路**（同一个驱动函数、同样的参数）→ 行为与官方**逐项一致**。
//
// ⚠️ **本批实测（2026-12-04 · CUDA 13.0 · RTX 4070 Laptop sm_89）**：
//   对 15 个场景（含正常路径与全部错误路径）逐项对比
//   「官方 runtime 的返回码」与「驱动的返回码」→ **15/15 完全一致**。
//   → 「纯驱动直通」在本批**没有**任何行为偏差。
//   （逐项数据见 docs/runtime-surface.md 的「捕获链」一节。）
//
// ════════════════════════════════════════════════════════════════════════════
// 二、官方行为实测（2026-12-04 · CUDA 13.0 · RTX 4070 Laptop sm_89）
// ════════════════════════════════════════════════════════════════════════════
//
// ── 2.1 捕获模式的三个取值 ─────────────────────────────────────────────────
//
//   cudaStreamCaptureModeGlobal     = 0   ↔ CU_STREAM_CAPTURE_MODE_GLOBAL     = 0
//   cudaStreamCaptureModeThreadLocal= 1   ↔ CU_STREAM_CAPTURE_MODE_THREAD_LOCAL= 1
//   cudaStreamCaptureModeRelaxed    = 2   ↔ CU_STREAM_CAPTURE_MODE_RELAXED    = 2
//
// ── 2.2 捕获状态 ───────────────────────────────────────────────────────────
//
//   cudaStreamCaptureStatusNone        = 0  ↔ CU_STREAM_CAPTURE_STATUS_NONE        = 0
//   cudaStreamCaptureStatusActive      = 1  ↔ CU_STREAM_CAPTURE_STATUS_ACTIVE      = 1
//   cudaStreamCaptureStatusInvalidated = 2  ↔ CU_STREAM_CAPTURE_STATUS_INVALIDATED = 2
//
// ── 2.3 错误路径的官方返回码（**实测**，不是文档措辞）──────────────────────
//
//   cudaStreamBeginCapture(0 /*legacy 流*/, …)              → **900**
//       （cudaErrorStreamCaptureUnsupported；legacy 流不允许被捕获）
//   cudaStreamBeginCapture(cudaStreamPerThread, …)          → **0**
//   cudaStreamBeginCapture(普通流, mode=99 / 3 / -1)         → **1**
//       （cudaErrorInvalidValue；驱动自己校验 mode）
//   cudaStreamEndCapture(不在捕获中的流, &graph)            → **401**
//       （cudaErrorIllegalState；**并且把 pGraph 写成 NULL**）
//   cudaStreamEndCapture(捕获中的流, NULL)                   → **0**
//       （官方允许 pGraph 为 NULL；图被泄漏 —— 官方也一样）
//   cudaThreadExchangeStreamCaptureMode(&mode)              → **0**（交换语义）
//   cudaThreadExchangeStreamCaptureMode(NULL)                → **段错误！**
//       （官方与驱动都**没有**空指针检查 → 直接崩。见 §四 的处理。）
//   cudaGraphGetNodes(NULL, NULL, &num)                     → **1**（num 不写）
//   cudaGraphGetNodes(g, NULL, NULL)                        → **1**
//   cudaGraphLaunch(NULL_exec, stream)                      → **1**
//   cudaGraphDestroy(NULL)                                  → **1**
//   cudaGraphDestroy(已销毁的图)                             → **1**（不崩）
//   cudaGraphInstantiateWithFlags(&exec, NULL, 0)           → **1**
//   cudaGraphInstantiateWithFlags(&exec, g, 0)              → **0**
//   cudaGraphInstantiateWithFlags(&exec, g, 1)              → **0**（flag 1 合法）
//   cudaGraphInstantiateWithFlags(&exec, g, 2)              → **1**
//   cudaGraphInstantiateWithFlags(&exec, g, 0xFFFF…FFFF)    → **1**
//   cudaStreamGetCaptureInfo(非捕获流, 全出参)              → **0**
//       status 写成 0；**其余出参一个都不写**（保持调用方的原值）
//   cudaStreamGetCaptureInfo(非捕获流, 只有 status)         → **0**
//   cudaStreamGetCaptureInfo(非捕获流, 全 NULL 出参)         → **1**
//       （captureStatus_out 不能为 NULL）
//   cudaStreamGetCaptureInfo(捕获中, 全出参)                → **0**
//       status=1(Active)、id=1、graph=<正在捕获的那张图>、
//       dependencies=NULL、edgeData=NULL、numDependencies=0
//   在**已经捕获中**的流上再 BeginCapture                   → **401**
//
// ⚠️ **默认流语义**：runtime 的 stream == 0（cudaStreamDefault）在**非 _ptsz
//   入口**里指的是 **legacy 默认流** → 必须映射成 CU_STREAM_LEGACY(0x1)。
//   （与 src/libcudart/runtime/runtime_memcpy_2d3d.cc 的 TranslateStream 一致。）
//   实测：驱动对 CU_STREAM_LEGACY(1) 与 NULL(0) 都返回 900 → 两种映射都对，
//   但我们统一用 LEGACY（与 SA-0032 保持一致，避免同一进程里两种语义）。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、驱动 API 全部 dlsym（硬约束）
// ════════════════════════════════════════════════════════════════════════════
//
// 构建期**绝不**引用 cuStream* / cuGraph* / cuThread* —— 那会给产物新增
// `NEEDED libcuda.so.1` → 违反 ADR-002「产物不得 NEEDED 任何可被替换的库」。
// → 运行时 dlopen("libcuda.so.1") + dlsym，进程内只解析一次
//   （与 runtime_memcpy_2d3d.cc、runtime_occupancy.cc、gemm_launcher.cc 同一套）。
//
// ⚠️ **版本后缀**（CUDA 13.0 的 libcuda.so.1 实测导出表）：
//   cuStreamBeginCapture    —— 有 v1（1 个参数）与 v2（2 个参数）→ 取 v2
//   cuStreamGetCaptureInfo  —— 有 v1 / v2 / v3 → runtime 侧 7 个出参 → 取 v3
//   cuGraphInstantiate      —— cuda.h 里 `#define cuGraphInstantiate
//                              cuGraphInstantiateWithFlags` → 取后者
//
// ════════════════════════════════════════════════════════════════════════════
// 四、**唯一**一处与官方不同的地方（如实记录）
// ════════════════════════════════════════════════════════════════════════════
//
// `cudaThreadExchangeStreamCaptureMode(NULL)`：
//   * 官方 runtime → **段错误**（驱动 cuThreadExchangeStreamCaptureMode
//     直接解引用空指针，没有检查）；
//   * 我们 → **返回 cudaErrorInvalidValue(1)，不崩**。
//
// 理由：一个库因为参数为空就段错误是**内存安全缺陷**，不是值得复刻的「行为」。
// 差分测试若覆盖这条路径，期望值应写「官方崩 / 我们返回 1」。
// 其余 14 个错误路径与官方**逐字一致**。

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
#include "libcudart/graph/graph_capture_chain.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠ cuda.h 里 cuStream* 一批入口会被 __CUDA_API_PTSZ / __CUDA_API_PTDS
//    改名（per-thread default stream 编译开关）。我们**自己写类型 + 用字符串
//    dlsym**，就完全不受那些宏影响。
using DriverStreamBeginCaptureFn = CUresult (*)(CUstream, CUstreamCaptureMode);
using DriverStreamEndCaptureFn = CUresult (*)(CUstream, CUgraph*);
using DriverStreamGetCaptureInfoFn = CUresult (*)(CUstream, CUstreamCaptureStatus*, cuuint64_t*,
                                                   CUgraph*, const CUgraphNode**,
                                                   const CUgraphEdgeData**, size_t*);
using DriverThreadExchangeCaptureModeFn = CUresult (*)(CUstreamCaptureMode*);
using DriverGraphGetNodesFn = CUresult (*)(CUgraph, CUgraphNode*, size_t*);
using DriverGraphInstantiateFn = CUresult (*)(CUgraphExec*, CUgraph, unsigned long long);
using DriverGraphDestroyFn = CUresult (*)(CUgraph);
using DriverGraphLaunchFn = CUresult (*)(CUgraphExec, CUstream);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接）。
struct DriverGraphApi {
  DriverStreamBeginCaptureFn stream_begin_capture = nullptr;
  DriverStreamEndCaptureFn stream_end_capture = nullptr;
  DriverStreamGetCaptureInfoFn stream_get_capture_info = nullptr;
  DriverThreadExchangeCaptureModeFn thread_exchange_capture_mode = nullptr;
  DriverGraphGetNodesFn graph_get_nodes = nullptr;
  DriverGraphInstantiateFn graph_instantiate = nullptr;
  DriverGraphDestroyFn graph_destroy = nullptr;
  DriverGraphLaunchFn graph_launch = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。
//
// ⚠ RTLD_LOCAL：这一族不需要进全局作用域。
// ⚠ **不写绝对路径**：官方 Driver 由操作系统装在标准位置，动态链接器按
//   ld.so.cache 就能找到（实测本机 ldconfig 里有 libcuda.so.1 →
//   /usr/lib/wsl/lib/libcuda.so.1）。AGENTS.md §8.2 禁止在 src/ 里出现
//   硬编码的绝对路径与机器特定假设 → 这里与 runtime_memcpy_2d3d.cc 保持一致，
//   用**库名**让加载器去解析。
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
const DriverGraphApi& GetDriverApi() {
  static DriverGraphApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    // ⚠ 一律用**带版本后缀**的那个：基名可能是参数更少的旧形态，
    //   用错会静默读到错位的参数。
    api.stream_begin_capture =
        reinterpret_cast<DriverStreamBeginCaptureFn>(dlsym(handle, "cuStreamBeginCapture_v2"));
    api.stream_end_capture =
        reinterpret_cast<DriverStreamEndCaptureFn>(dlsym(handle, "cuStreamEndCapture"));
    api.stream_get_capture_info = reinterpret_cast<DriverStreamGetCaptureInfoFn>(
        dlsym(handle, "cuStreamGetCaptureInfo_v3"));
    api.thread_exchange_capture_mode = reinterpret_cast<DriverThreadExchangeCaptureModeFn>(
        dlsym(handle, "cuThreadExchangeStreamCaptureMode"));
    api.graph_get_nodes =
        reinterpret_cast<DriverGraphGetNodesFn>(dlsym(handle, "cuGraphGetNodes"));
    api.graph_instantiate =
        reinterpret_cast<DriverGraphInstantiateFn>(dlsym(handle, "cuGraphInstantiateWithFlags"));
    api.graph_destroy = reinterpret_cast<DriverGraphDestroyFn>(dlsym(handle, "cuGraphDestroy"));
    api.graph_launch = reinterpret_cast<DriverGraphLaunchFn>(dlsym(handle, "cuGraphLaunch"));
    api.ok = api.stream_begin_capture != nullptr && api.stream_end_capture != nullptr &&
             api.stream_get_capture_info != nullptr && api.thread_exchange_capture_mode != nullptr &&
             api.graph_get_nodes != nullptr && api.graph_instantiate != nullptr &&
             api.graph_destroy != nullptr && api.graph_launch != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 驱动的 CUresult 与 runtime 的 cudaError_t **不是一套码**，但**数值上**
// 这一族可能返回的那些是逐个相同的（实测：驱动 0 → 官方 0；驱动 1 → 官方 1；
// 驱动 401 → 官方 401；驱动 900 → 官方 900；驱动 906 → 官方 906）。
// → 下面用 static_assert 把这件事变成**编译期事实**（换 CUDA 版本时若数值
//   漂了，编译期就会报错，而不是运行时静默返回错码）。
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
static_assert(static_cast<int>(CUDA_ERROR_NO_DEVICE) == static_cast<int>(cudaErrorNoDevice),
              "CUDA_ERROR_NO_DEVICE 必须与 cudaErrorNoDevice 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_DEVICE) ==
                  static_cast<int>(cudaErrorInvalidDevice),
              "CUDA_ERROR_INVALID_DEVICE 必须与 cudaErrorInvalidDevice 同值");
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
static_assert(static_cast<int>(CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD) ==
                  static_cast<int>(cudaErrorStreamCaptureWrongThread),
              "CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD 必须与 cudaErrorStreamCaptureWrongThread 同值");
static_assert(static_cast<int>(CUDA_ERROR_TIMEOUT) == static_cast<int>(cudaErrorTimeout),
              "CUDA_ERROR_TIMEOUT 必须与 cudaErrorTimeout 同值");
static_assert(static_cast<int>(CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE) ==
                  static_cast<int>(cudaErrorGraphExecUpdateFailure),
              "CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE 必须与 cudaErrorGraphExecUpdateFailure 同值");

cudaError_t ToCudaError(CUresult result) {
  // [SA-0055/0054b] last-error 写点（S2：一切同步失败都写；S3：成功 no-op）。
  // 映射逻辑本身一字未动（IIFE 原样保留各 case 的 return）；映射结果
  // 统一过 SetThreadLastError 再返回。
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
      case CUDA_ERROR_NO_DEVICE:
        return cudaErrorNoDevice;
      case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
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
static_assert(std::is_same<cudaStream_t, CUstream>::value,
              "cudaStream_t 必须就是 CUstream（同一个不透明指针类型）");
static_assert(std::is_same<cudaGraph_t, CUgraph>::value,
              "cudaGraph_t 必须就是 CUgraph（同一个不透明指针类型）");
static_assert(std::is_same<cudaGraphExec_t, CUgraphExec>::value,
              "cudaGraphExec_t 必须就是 CUgraphExec（同一个不透明指针类型）");
static_assert(std::is_same<cudaGraphNode_t, CUgraphNode>::value,
              "cudaGraphNode_t 必须就是 CUgraphNode（同一个不透明指针类型）");

// 边数据：runtime 与 driver 是**两个不同的结构体标签** → 只能按指针强转，
// 所以必须逐字段钉死布局。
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

// 捕获 id：runtime 的 unsigned long long 与驱动的 cuuint64_t 必须同宽。
static_assert(sizeof(cuuint64_t) == sizeof(unsigned long long),
              "cuuint64_t 必须与 unsigned long long 同宽");

// 枚举：runtime 与 driver 的取值必须逐个相同 → 可以直传。
static_assert(static_cast<int>(cudaStreamCaptureModeGlobal) ==
                  static_cast<int>(CU_STREAM_CAPTURE_MODE_GLOBAL),
              "捕获模式 Global 的枚举值必须一致");
static_assert(static_cast<int>(cudaStreamCaptureModeThreadLocal) ==
                  static_cast<int>(CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
              "捕获模式 ThreadLocal 的枚举值必须一致");
static_assert(static_cast<int>(cudaStreamCaptureModeRelaxed) ==
                  static_cast<int>(CU_STREAM_CAPTURE_MODE_RELAXED),
              "捕获模式 Relaxed 的枚举值必须一致");
static_assert(static_cast<int>(cudaStreamCaptureStatusNone) ==
                  static_cast<int>(CU_STREAM_CAPTURE_STATUS_NONE),
              "捕获状态 None 的枚举值必须一致");
static_assert(static_cast<int>(cudaStreamCaptureStatusActive) ==
                  static_cast<int>(CU_STREAM_CAPTURE_STATUS_ACTIVE),
              "捕获状态 Active 的枚举值必须一致");
static_assert(static_cast<int>(cudaStreamCaptureStatusInvalidated) ==
                  static_cast<int>(CU_STREAM_CAPTURE_STATUS_INVALIDATED),
              "捕获状态 Invalidated 的枚举值必须一致");

// ── ABI 守卫：我们的 8 个入口的**参数类型**必须与官方声明逐字一致 ────────
//
// 「变体/包装函数的参数类型 == 官方基名的参数类型」→ 抄错字段就是**编译错误**，
// 不会变成静默的 ABI 漂移（任务书 §七.4）。
static_assert(std::is_same<decltype(&::cudaStreamBeginCapture),
                           cudaError_t (*)(cudaStream_t, enum cudaStreamCaptureMode)>::value,
              "cudaStreamBeginCapture 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaStreamEndCapture),
                           cudaError_t (*)(cudaStream_t, cudaGraph_t*)>::value,
              "cudaStreamEndCapture 的参数类型必须与官方声明逐字一致");
static_assert(
    std::is_same<decltype(&::cudaStreamGetCaptureInfo),
                  cudaError_t (*)(cudaStream_t, enum cudaStreamCaptureStatus*, unsigned long long*,
                                  cudaGraph_t*, const cudaGraphNode_t**, const cudaGraphEdgeData**,
                                  size_t*)>::value,
    "cudaStreamGetCaptureInfo 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaThreadExchangeStreamCaptureMode),
                           cudaError_t (*)(enum cudaStreamCaptureMode*)>::value,
              "cudaThreadExchangeStreamCaptureMode 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphGetNodes),
                           cudaError_t (*)(cudaGraph_t, cudaGraphNode_t*, size_t*)>::value,
              "cudaGraphGetNodes 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphInstantiateWithFlags),
                           cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long)>::value,
              "cudaGraphInstantiateWithFlags 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphDestroy), cudaError_t (*)(cudaGraph_t)>::value,
              "cudaGraphDestroy 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaGraphLaunch),
                           cudaError_t (*)(cudaGraphExec_t, cudaStream_t)>::value,
              "cudaGraphLaunch 的参数类型必须与官方声明逐字一致");

// ════════════════════════════════════════════════════════════════════════════
// 通用小工具
// ════════════════════════════════════════════════════════════════════════════

// runtime 的流句柄 → 驱动的流句柄。
//
// ⚠ **默认流的映射是实测出来的**（见文件头 §二）：runtime 的 stream == 0
//   （cudaStreamDefault）在**非 _ptsz 入口**里指的是 **legacy 默认流**
//   → 必须映射成 CU_STREAM_LEGACY(0x1)。
//   cudaStreamLegacy(0x1)   → CU_STREAM_LEGACY(0x1)
//   cudaStreamPerThread(0x2) → CU_STREAM_PER_THREAD(0x2)
//   普通流句柄              → 原样（runtime 的 cudaStream_t 与驱动的 CUstream
//                             是同一个类型，见上面的 is_same 断言）。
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

uint64_t GraphCaptureChainLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 8 个公开入口
// ════════════════════════════════════════════════════════════════════════════

// ── cudaStreamBeginCapture ──────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:2468）：让 stream 进入捕获模式。
//
// ⚠ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaStreamBeginCapture(cudaStream_t stream, enum cudaStreamCaptureMode mode) {
  OPENCUDA_RECORD_LOCAL(cudaStreamBeginCapture);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ⚠ mode **原样直传**（0/1/2 逐值相同；越界值由驱动自己校验 → 返回 1，
  //   与官方实测一致）。
  return ToCudaError(
      api.stream_begin_capture(TranslateStream(stream), static_cast<CUstreamCaptureMode>(mode)));
}

// ── cudaStreamEndCapture ────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:2589）：结束捕获，把捕获到的图交给调用方。
//
// ⚠ 官方**允许** pGraph 为 NULL（实测返回 0，图被泄漏 —— 官方也一样）。
//   驱动的 phGraph 不能为 NULL → 我们用**局部变量**接住它再丢掉。
extern "C" cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t *pGraph) {
  OPENCUDA_RECORD_LOCAL(cudaStreamEndCapture);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  CUgraph discarded = nullptr;
  CUgraph* out = (pGraph != nullptr) ? reinterpret_cast<CUgraph*>(pGraph) : &discarded;
  return ToCudaError(api.stream_end_capture(TranslateStream(stream), out));
}

// ── cudaStreamGetCaptureInfo ───────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:2686）：查询捕获状态。**7 个出参**，顺序是
// status → id → graph → dependencies → edgeData → numDependencies。
// 除 status 外其余都**可以为 NULL**（头文件里带 __dv(0) 默认值）。
//
// ⚠ **出参原样透传给驱动**（不做「先接住再拷回」）：
//   官方在**非捕获流**上只写 status，其余出参**一个都不写**（保持调用方的原值）；
//   如果我们用局部变量中转，就会把没写的出参也覆盖成 0 → 与官方不一致。
extern "C" cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream, enum cudaStreamCaptureStatus *captureStatus_out, unsigned long long *id_out, cudaGraph_t *graph_out, const cudaGraphNode_t **dependencies_out, const cudaGraphEdgeData **edgeData_out, size_t *numDependencies_out) {
  OPENCUDA_RECORD_LOCAL(cudaStreamGetCaptureInfo);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // ⚠ captureStatus_out 不能为 NULL（官方实测：出参全 NULL → 返回 1）。
  //   驱动自己也会拒绝，但**显式挡一道**更稳（不依赖驱动的内部检查顺序）。
  if (captureStatus_out == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverGraphApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 状态枚举：runtime 与 driver 是**两个不同的枚举类型** → 用局部变量中转。
  CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
  const cudaError_t rc = ToCudaError(api.stream_get_capture_info(
      TranslateStream(stream), &status,
      reinterpret_cast<cuuint64_t*>(id_out),
      reinterpret_cast<CUgraph*>(graph_out),
      reinterpret_cast<const CUgraphNode**>(dependencies_out),
      reinterpret_cast<const CUgraphEdgeData**>(edgeData_out), numDependencies_out));
  if (rc != cudaSuccess) {
    return rc;
  }
  *captureStatus_out = static_cast<enum cudaStreamCaptureStatus>(status);
  return cudaSuccess;
}

// ── cudaThreadExchangeStreamCaptureMode ────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:2560）：**交换**本线程的捕获模式。
// 语义（实测）：`*mode` ← 当前的线程捕获模式；当前模式 ← 调用方传入的值。
// 线程捕获模式的**初始值是 0（Global）**。
//
// ⚠ **NULL 的处理与官方不同**（本批唯一的差异，见文件头 §四）：
//   官方 → 段错误；我们 → 返回 cudaErrorInvalidValue(1)，不崩。
extern "C" cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *mode) {
  OPENCUDA_RECORD_LOCAL(cudaThreadExchangeStreamCaptureMode);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (mode == nullptr) {
    // 官方在这里**段错误**（驱动的 cuThreadExchangeStreamCaptureMode 直接
    // 解引用空指针）。我们不崩：返回 InvalidValue。
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  const DriverGraphApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // runtime 与 driver 的捕获模式是两个不同的枚举类型 → 用局部变量中转。
  CUstreamCaptureMode exchanged = static_cast<CUstreamCaptureMode>(*mode);
  const cudaError_t rc = ToCudaError(api.thread_exchange_capture_mode(&exchanged));
  if (rc != cudaSuccess) {
    return rc;
  }
  *mode = static_cast<enum cudaStreamCaptureMode>(exchanged);
  return cudaSuccess;
}

// ── cudaGraphGetNodes ───────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11295）：取图里的节点。
// ⚠ numNodes **不能为 NULL**（官方实测 → 1）；nodes 可以为 NULL（此时只取数量）。
extern "C" cudaError_t cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t *nodes, size_t *numNodes) {
  OPENCUDA_RECORD_LOCAL(cudaGraphGetNodes);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_get_nodes(reinterpret_cast<CUgraph>(graph),
                                         reinterpret_cast<CUgraphNode*>(nodes), numNodes));
}

// ── cudaGraphInstantiateWithFlags ──────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:11682）：把图实例化成可执行图。
// ⚠ 驱动侧取 `cuGraphInstantiateWithFlags`（cuda.h 里 cuGraphInstantiate 是
//   #define 到它的；实测两者行为一致，但这个名字才是**头文件里声明**的那个）。
extern "C" cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, unsigned long long flags) {
  OPENCUDA_RECORD_LOCAL(cudaGraphInstantiateWithFlags);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_instantiate(reinterpret_cast<CUgraphExec*>(pGraphExec),
                                           reinterpret_cast<CUgraph>(graph), flags));
}

// ── cudaGraphDestroy ────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12704）：销毁图。
// ⚠ 销毁**已销毁**的图 → 官方返回 1（**不崩**）；销毁 NULL → 1。
extern "C" cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
  OPENCUDA_RECORD_LOCAL(cudaGraphDestroy);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_destroy(reinterpret_cast<CUgraph>(graph)));
}

// ── cudaGraphLaunch ────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:12660）：在流上启动一个已实例化的图。
extern "C" cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream) {
  OPENCUDA_RECORD_LOCAL(cudaGraphLaunch);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  // 驱动直通入口：先保证驱动已初始化（官方 runtime 会惰性初始化驱动）。
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverGraphApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.graph_launch(reinterpret_cast<CUgraphExec>(graphExec),
                                      TranslateStream(stream)));
}

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是本地路径（驱动 API 直通）」而不是「转发给官方」——
// 这两条路径的**返回值完全一样**（本地路径必须与官方一致才有意义），
// 光看结果无法区分（与 runtime_memcpy_2d3d.cc 的
// opencuda_cudart_memcpy_local_count 同一思路）。
extern "C" unsigned long long opencuda_cudart_graph_capture_local_count(void) {
  return ::opencuda::cudart::GraphCaptureChainLocalCallCount();
}
