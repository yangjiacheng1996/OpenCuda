// OpenCuda · libcudart · error · 「日志族：cudaLogs*」（5 个符号）
//
// 任务：T-m7-logs-family · SA-0070 · 阶段 2 批次 **收尾批（日志族）**
//
// 本文件 = 5 个 cudaLogs* 的**纯驱动直通**实现（零转换、零守卫、零兜底）。
// 设计依据 / 路由表 / 三轮探针的实测结论全部在 logs_family.h 文件头与
// docs/reports/surface/SA-0070.md。这里只留每个符号的局部注释。
//
// ⚠ 注释风格硬约束（见 logs_family.h 末尾）：只用 // 行注释，
//   注释里绝不写「独占一行的完整签名」（gen_forwarders.py 会误判）。

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "common/driver_init.h"
#include "common/last_error.h"
#include "libcudart/error/logs_family.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的 CUDAAPI/CUDA_CB 宏）──
//
// ⚠ 原型与 cuda.h:25317-25400 逐字核对过（CUDA 13.0）：5 个基名、无 _v2 /
//   无版本后缀（libcuda.so.1 导出表 nm -D 实测全 T，SA-0070.md §二）。
using DriverLogsCallbackFn = void (*)(void *, CUlogLevel, char *, size_t);
using DriverLogsRegisterCallbackFn =
    CUresult (*)(DriverLogsCallbackFn, void *, CUlogsCallbackHandle *);
using DriverLogsUnregisterCallbackFn = CUresult (*)(CUlogsCallbackHandle);
using DriverLogsCurrentFn = CUresult (*)(CUlogIterator *, unsigned int);
using DriverLogsDumpToFileFn = CUresult (*)(CUlogIterator *, const char *, unsigned int);
using DriverLogsDumpToMemoryFn = CUresult (*)(CUlogIterator *, char *, size_t *, unsigned int);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接 —— ADR-002）。
struct DriverLogsFamilyApi {
  DriverLogsRegisterCallbackFn logs_register = nullptr;
  DriverLogsUnregisterCallbackFn logs_unregister = nullptr;
  DriverLogsCurrentFn logs_current = nullptr;
  DriverLogsDumpToFileFn logs_dump_to_file = nullptr;
  DriverLogsDumpToMemoryFn logs_dump_to_memory = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。库名不是绝对路径（AGENTS.md §8.2；
// 与 library_family.cc 的 DriverHandle 同一做法与理由）。
void *DriverHandle() {
  static void *handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// 取驱动 API（进程内只解析一次）。
//
// ⚠ 5 个 dlsym 名逐个对过 libcuda.so.1 导出表（nm -D，SA-0070.md §二）：
//   全部是**基名**、无 _v2 / 无版本后缀。
const DriverLogsFamilyApi &GetDriverApi() {
  static DriverLogsFamilyApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void *handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.logs_register = reinterpret_cast<DriverLogsRegisterCallbackFn>(
        dlsym(handle, "cuLogsRegisterCallback"));
    api.logs_unregister = reinterpret_cast<DriverLogsUnregisterCallbackFn>(
        dlsym(handle, "cuLogsUnregisterCallback"));
    api.logs_current =
        reinterpret_cast<DriverLogsCurrentFn>(dlsym(handle, "cuLogsCurrent"));
    api.logs_dump_to_file = reinterpret_cast<DriverLogsDumpToFileFn>(
        dlsym(handle, "cuLogsDumpToFile"));
    api.logs_dump_to_memory = reinterpret_cast<DriverLogsDumpToMemoryFn>(
        dlsym(handle, "cuLogsDumpToMemory"));
    api.ok = api.logs_register != nullptr && api.logs_unregister != nullptr &&
             api.logs_current != nullptr && api.logs_dump_to_file != nullptr &&
             api.logs_dump_to_memory != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 与 library_family.cc 的 ToCudaError 同一套（static_assert 把「两侧枚举数值
// 对齐」变成编译期事实）。last-error 写点：S2 一切同步失败都写 / S3 成功 no-op
// （common/last_error.h §二）。
// 本批实测只会遇到 0 / 1 两类（SA-0070.md §四/§五）；3（NOT_INITIALIZED）
// 正常被 EnsureDriverInitialized 挡住，留在这里是兜底。
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) == static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) ==
                  static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CONTEXT) ==
                  static_cast<int>(cudaErrorDeviceUninitialized),
              "CUDA_ERROR_INVALID_CONTEXT 必须与 cudaErrorDeviceUninitialized 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) ==
                  static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_FOUND) == static_cast<int>(cudaErrorSymbolNotFound),
              "CUDA_ERROR_NOT_FOUND 必须与 cudaErrorSymbolNotFound 同值（500）");
static_assert(static_cast<int>(CUDA_ERROR_OUT_OF_MEMORY) ==
                  static_cast<int>(cudaErrorMemoryAllocation),
              "CUDA_ERROR_OUT_OF_MEMORY 必须与 cudaErrorMemoryAllocation 同值");

cudaError_t ToCudaError(CUresult result) {
  // last-error 写点（S2：一切同步失败都写；S3：成功 no-op）。
  const cudaError_t oc_mapped_ = [result] {
    switch (result) {
      case CUDA_SUCCESS:
        return cudaSuccess;
      case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;
      case CUDA_ERROR_NOT_INITIALIZED:
        return cudaErrorInitializationError;
      case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorDeviceUninitialized;
      case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
      case CUDA_ERROR_NOT_FOUND:
        return cudaErrorSymbolNotFound;
      case CUDA_ERROR_OUT_OF_MEMORY:
        return cudaErrorMemoryAllocation;
      default:
        // 其余的码：驱动的 CUresult 与 runtime 的 cudaError_t 数值逐个相同
        // （两套枚举是刻意对齐的）→ 恒等映射。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// ════════════════════════════════════════════════════════════════════════════
// ABI 钉死（换 CUDA 版本时若漂了，编译期就报错，而不是运行时静默错配）
// ════════════════════════════════════════════════════════════════════════════

// ① 句柄 / 迭代器两侧**同类型**（纯直通的根基 —— 任务书 §五 第 3 条）：
//    cuda.h:25302-25304 与 driver_types.h:4088-4094 逐字核对：
//      CUlogsCallbackHandle   == struct CUlogsCallbackEntry_st *
//      cudaLogsCallbackHandle == struct CUlogsCallbackEntry_st *（同一结构体标签）
//      CUlogIterator == unsigned int == cudaLogIterator
static_assert(std::is_same<cudaLogsCallbackHandle, CUlogsCallbackHandle>::value,
              "cudaLogsCallbackHandle 必须就是 CUlogsCallbackHandle（同为 "
              "struct CUlogsCallbackEntry_st*）");
static_assert(std::is_same<cudaLogIterator, CUlogIterator>::value,
              "cudaLogIterator 必须就是 CUlogIterator（同为 unsigned int）");

// ② 日志级别枚举：两侧共有值逐一相同（cuda.h:25297-25300 与
//    driver_types.h:4088-4091），底层表示同宽 → 回调指针 reinterpret_cast
//    的 ABI 前提（与 device_props_misc.cc 的 CUasyncCallback 同一手法）。
static_assert(static_cast<int>(cudaLogLevelError) == static_cast<int>(CU_LOG_LEVEL_ERROR),
              "log level 0 必须同值");
static_assert(static_cast<int>(cudaLogLevelWarning) == static_cast<int>(CU_LOG_LEVEL_WARNING),
              "log level 1 必须同值");
static_assert(sizeof(cudaLogLevel) == sizeof(CUlogLevel), "log level 枚举宽度必须相同");

// ③ ABI 守卫：5 个入口的**参数类型**必须与官方声明逐字一致
//    （抄错字段就是编译错误，不会变成静默的 ABI 漂移）。
static_assert(std::is_same<decltype(&::cudaLogsRegisterCallback),
                           cudaError_t (*)(cudaLogsCallback_t, void *,
                                           cudaLogsCallbackHandle *)>::value,
              "cudaLogsRegisterCallback 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaLogsUnregisterCallback),
                           cudaError_t (*)(cudaLogsCallbackHandle)>::value,
              "cudaLogsUnregisterCallback 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaLogsCurrent),
                           cudaError_t (*)(cudaLogIterator *, unsigned int)>::value,
              "cudaLogsCurrent 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaLogsDumpToFile),
                           cudaError_t (*)(cudaLogIterator *, const char *,
                                           unsigned int)>::value,
              "cudaLogsDumpToFile 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaLogsDumpToMemory),
                           cudaError_t (*)(cudaLogIterator *, char *, size_t *,
                                           unsigned int)>::value,
              "cudaLogsDumpToMemory 的参数类型必须与官方声明逐字一致");

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t> &LocalCallCounter() {
  static std::atomic<uint64_t> *counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t LogsFamilyLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 5 个入口：**纯驱动直通**（零守卫、零转换 —— 依据 = SA-0070.md §四/§五 的
// 主进程实测：官方 runtime 与驱动在全部可测路径上逐码一致，含 NULL → 1、
// 有效句柄 → 0、stale 句柄两侧同崩）
// ════════════════════════════════════════════════════════════════════════════

// ── cudaLogsRegisterCallback ─────────────────────────────────────────────────
//
// 注册错误日志回调。实测（SA-0070.md §三/§四，主进程）：合法回调 → 0 + 非空
// 句柄；callbackFunc NULL → 1（两侧同码）；callback_out 是**可选**出参（NULL
// 也回 0，两侧同码 —— 此时调用方拿不到句柄、无法注销，与官方语义一致）；
// userData 可为 NULL（两侧同码）。
extern "C" cudaError_t cudaLogsRegisterCallback(cudaLogsCallback_t callbackFunc, void *userData, cudaLogsCallbackHandle *callback_out) {
  OPENCUDA_RECORD_LOCAL(cudaLogsRegisterCallback);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverLogsFamilyApi &api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 回调函数指针：cudaLogsCallback_t 与 CUlogsCallback 只差枚举形参类型
  // （cudaLogLevel vs CUlogLevel，值与宽度相同 —— 上面的 static_assert ②）
  // → reinterpret_cast 直传（与 device_props_misc.cc 的 CUasyncCallback 同一手法）。
  return ToCudaError(api.logs_register(reinterpret_cast<DriverLogsCallbackFn>(callbackFunc),
                                       userData,
                                       reinterpret_cast<CUlogsCallbackHandle *>(callback_out)));
}

// ── cudaLogsUnregisterCallback ───────────────────────────────────────────────
//
// 注销回调。⚠ 本批花了三轮探针才钉死的符号（SA-0070.md §五）：
//   * **主进程**实测（probe4/probe5/probe6，apt 与 dlopen 两种装载都验过）：
//     官方 runtime 与驱动的行为**逐项一致** —— 有效句柄 → 0；NULL → **1**；
//     stale（已注销）句柄 → **两侧同崩**（sig=11）。即官方实现 ≈ 纯直通；
//   * 前两轮探针在 **fork 子进程**里测到的「官方安全回 3」是**伪影**：fork
//     后驱动内部状态不完整（缺线程/锁状态），代码路径改变 → 「假安全」。
//     **教训：驱动内部状态（日志/回调注册表）相关的测量必须用独立主进程**
//     （SA-0070.md §八 坑 #1）；
//   * stale 句柄的崩溃路径按 §9.2.1 第 3 条不进单测/差分（官方同崩）；
//     直通天然复刻「崩不崩」—— 与 SA-0067 悬空句柄的结论同形。
extern "C" cudaError_t cudaLogsUnregisterCallback(cudaLogsCallbackHandle callback) {
  OPENCUDA_RECORD_LOCAL(cudaLogsUnregisterCallback);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverLogsFamilyApi &api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.logs_unregister(reinterpret_cast<CUlogsCallbackHandle>(callback)));
}

// ── cudaLogsCurrent ──────────────────────────────────────────────────────────
//
// 把迭代器指到日志缓冲尾部（下一条将要写入的位置）。实测（SA-0070.md §三，
// 主进程）：迭代器值 = 缓冲里的条目计数（从 0 起，每产生一条日志 +1）；
// iterator_out NULL → 1；flags 文档说「must be 0」但**两侧都不校验**
// （flags=1 回 0）→ 不加校验（加了反而与官方不同码）。无日志时回 0（不是错误）。
extern "C" cudaError_t cudaLogsCurrent(cudaLogIterator *iterator_out, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaLogsCurrent);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverLogsFamilyApi &api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.logs_current(iterator_out, flags));
}

// ── cudaLogsDumpToFile ───────────────────────────────────────────────────────
//
// 把迭代器之后的日志倒进文件。iterator 是**可选**语义的入参：NULL = 倒全部
// （不改任何状态）；非 NULL = 从该位置倒并**自动前进**（调用方持有值）。
// 实测（SA-0070.md §三/§四，主进程）：无日志 → 0 + 创建空文件；path NULL → 1；
// flags=1 两侧都接受（回 0）。文件写失败（路径不可写等）的码未单独实测 ——
// 直通路径下与官方同源（同一驱动代码），不会不同码。
extern "C" cudaError_t cudaLogsDumpToFile(cudaLogIterator *iterator, const char *pathToFile, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaLogsDumpToFile);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverLogsFamilyApi &api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.logs_dump_to_file(iterator, pathToFile, flags));
}

// ── cudaLogsDumpToMemory ─────────────────────────────────────────────────────
//
// 把迭代器之后的日志倒进缓冲（最多 *size 字节，恒以 NUL 结尾，*size 回实际
// 字节数不含 NUL）。实测（SA-0070.md §三/§四，主进程）：无日志 → 0 + *size=0；
// buffer NULL → 1；size NULL → 1；缓冲装不下任何消息 → 1 + *size=0；
// flags=1 两侧都接受。驱动缓冲上限 25600 字节（公开文档）—— 直通路径下同源。
extern "C" cudaError_t cudaLogsDumpToMemory(cudaLogIterator *iterator, char *buffer, size_t *size, unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaLogsDumpToMemory);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverLogsFamilyApi &api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.logs_dump_to_memory(iterator, buffer, size, flags));
}

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是本地路径（驱动直通）」而不是「转发给官方」。
// 这个名字不以 `cuda` / `__cuda` 开头 → gen_forwarders.py 不会把它当成
// 「已实现的 CUDA 符号」（与 library_family.cc 的钩子同一做法）。
extern "C" unsigned long long opencuda_cudart_logs_family_local_count(void) {
  return static_cast<unsigned long long>(::opencuda::cudart::LogsFamilyLocalCallCount());
}
