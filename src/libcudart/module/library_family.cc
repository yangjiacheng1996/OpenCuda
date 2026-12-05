// OpenCuda · libcudart · module · 「库族：cudaLibrary*」（8 个符号）
//
// 任务：T-m7-library-family · SA-0067 · 阶段 2 批次 **库族**
//
// 本文件 = 8 个 cudaLibrary* 的**纯驱动直通**实现（零转换）。
// 设计依据 / 路由表 / 实测结论全部在 library_family.h 文件头与
// docs/reports/surface/SA-0067.md（实测表）。这里只留每个符号的局部注释。
//
// ⚠ 注释风格硬约束（见 library_family.h 末尾）：只用 // 行注释，
//   注释里绝不写「独占一行的完整签名」（gen_forwarders.py 会误判）。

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
#include "libcudart/module/library_family.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
//
// ⚠ 原型与 cuda.h:7938-8220 逐字核对过（CUDA 13.0）：8 参数新形态、
//   无版本后缀（导出表实测基名即当前形态；重命名表不含 cuLibrary* 一族）。
using DriverLibraryLoadDataFn = CUresult (*)(CUlibrary *, const void *, CUjit_option *, void **,
                                             unsigned int, CUlibraryOption *, void **, unsigned int);
using DriverLibraryLoadFromFileFn =
    CUresult (*)(CUlibrary *, const char *, CUjit_option *, void **, unsigned int,
                 CUlibraryOption *, void **, unsigned int);
using DriverLibraryUnloadFn = CUresult (*)(CUlibrary);
using DriverLibraryGetKernelFn = CUresult (*)(CUkernel *, CUlibrary, const char *);
using DriverLibraryGetKernelCountFn = CUresult (*)(unsigned int *, CUlibrary);
using DriverLibraryEnumerateKernelsFn = CUresult (*)(CUkernel *, unsigned int, CUlibrary);
using DriverLibraryGetGlobalFn = CUresult (*)(CUdeviceptr *, size_t *, CUlibrary, const char *);
using DriverLibraryGetManagedFn = CUresult (*)(CUdeviceptr *, size_t *, CUlibrary, const char *);

// 驱动 API 的入口集合（全部 dlsym，构建期不链接 —— ADR-002）。
struct DriverLibraryFamilyApi {
  DriverLibraryLoadDataFn library_load_data = nullptr;
  DriverLibraryLoadFromFileFn library_load_from_file = nullptr;
  DriverLibraryUnloadFn library_unload = nullptr;
  DriverLibraryGetKernelFn library_get_kernel = nullptr;
  DriverLibraryGetKernelCountFn library_get_kernel_count = nullptr;
  DriverLibraryEnumerateKernelsFn library_enumerate_kernels = nullptr;
  DriverLibraryGetGlobalFn library_get_global = nullptr;
  DriverLibraryGetManagedFn library_get_managed = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次）。库名不是绝对路径（AGENTS.md §8.2；
// 与 graph_a3b.cc 的 DriverHandle 同一做法与理由）。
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
// ⚠ 8 个 dlsym 名逐个对过 libcuda.so.1 导出表（nm -D，SA-0067.md §三.1）：
//   全部是**基名**、无 _v2 / 无版本后缀。猜后缀的代价见 stage2-batches.md §3。
const DriverLibraryFamilyApi &GetDriverApi() {
  static DriverLibraryFamilyApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void *handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    api.library_load_data = reinterpret_cast<DriverLibraryLoadDataFn>(
        dlsym(handle, "cuLibraryLoadData"));
    api.library_load_from_file = reinterpret_cast<DriverLibraryLoadFromFileFn>(
        dlsym(handle, "cuLibraryLoadFromFile"));
    api.library_unload = reinterpret_cast<DriverLibraryUnloadFn>(dlsym(handle, "cuLibraryUnload"));
    api.library_get_kernel =
        reinterpret_cast<DriverLibraryGetKernelFn>(dlsym(handle, "cuLibraryGetKernel"));
    api.library_get_kernel_count = reinterpret_cast<DriverLibraryGetKernelCountFn>(
        dlsym(handle, "cuLibraryGetKernelCount"));
    api.library_enumerate_kernels = reinterpret_cast<DriverLibraryEnumerateKernelsFn>(
        dlsym(handle, "cuLibraryEnumerateKernels"));
    api.library_get_global =
        reinterpret_cast<DriverLibraryGetGlobalFn>(dlsym(handle, "cuLibraryGetGlobal"));
    api.library_get_managed =
        reinterpret_cast<DriverLibraryGetManagedFn>(dlsym(handle, "cuLibraryGetManaged"));
    api.ok = api.library_load_data != nullptr && api.library_load_from_file != nullptr &&
             api.library_unload != nullptr && api.library_get_kernel != nullptr &&
             api.library_get_kernel_count != nullptr && api.library_enumerate_kernels != nullptr &&
             api.library_get_global != nullptr && api.library_get_managed != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 与 graph_a3b.cc 的 ToCudaError 同一套（static_assert 把「两侧枚举数值对齐」
// 变成编译期事实）。last-error 写点：S2 一切同步失败都写 / S3 成功 no-op
// （common/last_error.h §二）。
// ⚠ 本批**没有**「驱动没有的码」（与图族 A3b 的 98 不同）：连 500 都两侧对齐
//   （CUDA_ERROR_NOT_FOUND == cudaErrorSymbolNotFound）→ 漏斗只做恒等映射。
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
static_assert(static_cast<int>(CUDA_ERROR_OUT_OF_MEMORY) == static_cast<int>(cudaErrorMemoryAllocation),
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
        // （两套枚举是刻意对齐的；本批实测含 200/301/500 三类「非平凡」码）。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// ════════════════════════════════════════════════════════════════════════════
// ABI 钉死（换 CUDA 版本时若漂了，编译期就报错，而不是运行时静默错配）
// ════════════════════════════════════════════════════════════════════════════

// ① 句柄同类型（纯直通的根基）：runtime 与 driver 的 library/kernel 句柄
//    是**同一个不透明指针类型** → reinterpret_cast 零成本、零 ABI 风险。
static_assert(std::is_same<cudaLibrary_t, CUlibrary>::value,
              "cudaLibrary_t 必须就是 CUlibrary（同为 struct CUlib_st*）");
static_assert(std::is_same<cudaKernel_t, CUkernel>::value,
              "cudaKernel_t 必须就是 CUkernel（同为 struct CUkern_st*）");

// ② JIT 选项枚举：两侧共有值逐一相同（runtime 侧是驱动侧的子集 ——
//    驱动多出的 8/9/15-29 是 runtime 头文件没暴露的内部码，直传无影响）。
static_assert(static_cast<int>(cudaJitMaxRegisters) == static_cast<int>(CU_JIT_MAX_REGISTERS),
              "jit 0 必须同值");
static_assert(static_cast<int>(cudaJitThreadsPerBlock) == static_cast<int>(CU_JIT_THREADS_PER_BLOCK),
              "jit 1 必须同值");
static_assert(static_cast<int>(cudaJitWallTime) == static_cast<int>(CU_JIT_WALL_TIME),
              "jit 2 必须同值");
static_assert(static_cast<int>(cudaJitInfoLogBuffer) == static_cast<int>(CU_JIT_INFO_LOG_BUFFER),
              "jit 3 必须同值");
static_assert(static_cast<int>(cudaJitInfoLogBufferSizeBytes) ==
                  static_cast<int>(CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES),
              "jit 4 必须同值");
static_assert(static_cast<int>(cudaJitErrorLogBuffer) == static_cast<int>(CU_JIT_ERROR_LOG_BUFFER),
              "jit 5 必须同值");
static_assert(static_cast<int>(cudaJitErrorLogBufferSizeBytes) ==
                  static_cast<int>(CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES),
              "jit 6 必须同值");
static_assert(static_cast<int>(cudaJitOptimizationLevel) == static_cast<int>(CU_JIT_OPTIMIZATION_LEVEL),
              "jit 7 必须同值");
static_assert(static_cast<int>(cudaJitFallbackStrategy) ==
                  static_cast<int>(CU_JIT_FALLBACK_STRATEGY),
              "jit 10 必须同值");
static_assert(static_cast<int>(cudaJitGenerateDebugInfo) ==
                  static_cast<int>(CU_JIT_GENERATE_DEBUG_INFO),
              "jit 11 必须同值");
static_assert(static_cast<int>(cudaJitLogVerbose) == static_cast<int>(CU_JIT_LOG_VERBOSE),
              "jit 12 必须同值");
static_assert(static_cast<int>(cudaJitGenerateLineInfo) ==
                  static_cast<int>(CU_JIT_GENERATE_LINE_INFO),
              "jit 13 必须同值");
static_assert(static_cast<int>(cudaJitCacheMode) == static_cast<int>(CU_JIT_CACHE_MODE),
              "jit 14 必须同值");
static_assert(static_cast<int>(cudaJitPositionIndependentCode) ==
                  static_cast<int>(CU_JIT_POSITION_INDEPENDENT_CODE),
              "jit 30 必须同值");
static_assert(static_cast<int>(cudaJitMinCtaPerSm) == static_cast<int>(CU_JIT_MIN_CTA_PER_SM),
              "jit 31 必须同值");
static_assert(static_cast<int>(cudaJitMaxThreadsPerBlock) ==
                  static_cast<int>(CU_JIT_MAX_THREADS_PER_BLOCK),
              "jit 32 必须同值");
static_assert(static_cast<int>(cudaJitOverrideDirectiveValues) ==
                  static_cast<int>(CU_JIT_OVERRIDE_DIRECTIVE_VALUES),
              "jit 33 必须同值");

// ③ 库加载选项枚举：两侧同值（0/1）。
static_assert(static_cast<int>(cudaLibraryHostUniversalFunctionAndDataTable) ==
                  static_cast<int>(CU_LIBRARY_HOST_UNIVERSAL_FUNCTION_AND_DATA_TABLE),
              "library option 0 必须同值");
static_assert(static_cast<int>(cudaLibraryBinaryIsPreserved) ==
                  static_cast<int>(CU_LIBRARY_BINARY_IS_PRESERVED),
              "library option 1 必须同值");

// ④ ABI 守卫：8 个入口的**参数类型**必须与官方声明逐字一致
//    （抄错字段就是编译错误，不会变成静默的 ABI 漂移）。
static_assert(std::is_same<decltype(&::cudaLibraryLoadData),
                           cudaError_t (*)(cudaLibrary_t *, const void *, cudaJitOption *, void **,
                                           unsigned int, cudaLibraryOption *, void **,
                                           unsigned int)>::value,
              "cudaLibraryLoadData 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaLibraryLoadFromFile),
                           cudaError_t (*)(cudaLibrary_t *, const char *, cudaJitOption *, void **,
                                           unsigned int, cudaLibraryOption *, void **,
                                           unsigned int)>::value,
              "cudaLibraryLoadFromFile 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaLibraryUnload),
                           cudaError_t (*)(cudaLibrary_t)>::value,
              "cudaLibraryUnload 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaLibraryGetKernel),
                           cudaError_t (*)(cudaKernel_t *, cudaLibrary_t, const char *)>::value,
              "cudaLibraryGetKernel 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaLibraryGetKernelCount),
                           cudaError_t (*)(unsigned int *, cudaLibrary_t)>::value,
              "cudaLibraryGetKernelCount 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaLibraryEnumerateKernels),
                           cudaError_t (*)(cudaKernel_t *, unsigned int, cudaLibrary_t)>::value,
              "cudaLibraryEnumerateKernels 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaLibraryGetGlobal),
                           cudaError_t (*)(void **, size_t *, cudaLibrary_t, const char *)>::value,
              "cudaLibraryGetGlobal 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaLibraryGetManaged),
                           cudaError_t (*)(void **, size_t *, cudaLibrary_t, const char *)>::value,
              "cudaLibraryGetManaged 的参数类型必须与官方声明逐字一致");

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t> &LocalCallCounter() {
  static std::atomic<uint64_t> *counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t LibraryFamilyLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 8 个入口：纯驱动直通（无守卫、无转换 —— 依据 = SA-0067.md §四 的 36 条
// 错误路径逐项一致实测 + §三 的原型/类型/后缀三方核对）
// ════════════════════════════════════════════════════════════════════════════

// ── cudaLibraryLoadData ───────────────────────────────────────────────────────
//
// 从内存镜像（PTX / cubin / fatbin）加载库。实测：坏镜像在 load 时**不报错**
// （rc=0，lazy）→ 首次使用时回 200（两侧一致）；合法 PTX → rc=0 + 非空句柄。
// 出参 library：失败时官方不写（哨兵原值保持，实测）→ 直通驱动，驱动同样不写。
extern "C" cudaError_t cudaLibraryLoadData(cudaLibrary_t *library, const void *code, cudaJitOption *jitOptions, void **jitOptionsValues, unsigned int numJitOptions, cudaLibraryOption *libraryOptions, void **libraryOptionValues, unsigned int numLibraryOptions) {
  OPENCUDA_RECORD_LOCAL(cudaLibraryLoadData);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverLibraryFamilyApi &api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.library_load_data(reinterpret_cast<CUlibrary *>(library), code,
                                           reinterpret_cast<CUjit_option *>(jitOptions),
                                           jitOptionsValues, numJitOptions,
                                           reinterpret_cast<CUlibraryOption *>(libraryOptions),
                                           libraryOptionValues, numLibraryOptions));
}

// ── cudaLibraryLoadFromFile ───────────────────────────────────────────────────
//
// 从磁盘文件加载。实测：文件不存在 → 301（cudaErrorFileNotFound）；空文件 →
// 200（cudaErrorInvalidKernelImage）；BINARY_IS_PRESERVED 选项对文件加载无效
// → 1（文档明说，实测一致）。读回行为与 LoadData 完全一致（SA-0067.md §五.2）。
extern "C" cudaError_t cudaLibraryLoadFromFile(cudaLibrary_t *library, const char *fileName, cudaJitOption *jitOptions, void **jitOptionsValues, unsigned int numJitOptions, cudaLibraryOption *libraryOptions, void **libraryOptionValues, unsigned int numLibraryOptions) {
  OPENCUDA_RECORD_LOCAL(cudaLibraryLoadFromFile);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverLibraryFamilyApi &api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.library_load_from_file(reinterpret_cast<CUlibrary *>(library), fileName,
                                                reinterpret_cast<CUjit_option *>(jitOptions),
                                                jitOptionsValues, numJitOptions,
                                                reinterpret_cast<CUlibraryOption *>(libraryOptions),
                                                libraryOptionValues, numLibraryOptions));
}

// ── cudaLibraryUnload ─────────────────────────────────────────────────────────
//
// 卸载库。实测：NULL → 400（cudaErrorInvalidResourceHandle，**不是** 1）；
// 合法句柄 → 0。⚠ 卸载后再用其它符号的句柄属「悬空句柄」：get_kernel /
// get_managed 回 500，其余四个符号**官方与驱动都段错误**（SA-0067.md §五.3，
// §9.2.1 第 3 条：不进单测/差分）。
extern "C" cudaError_t cudaLibraryUnload(cudaLibrary_t library) {
  OPENCUDA_RECORD_LOCAL(cudaLibraryUnload);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverLibraryFamilyApi &api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.library_unload(reinterpret_cast<CUlibrary>(library)));
}

// ── cudaLibraryGetKernel ──────────────────────────────────────────────────────
//
// 按名取 kernel 句柄。实测：出参 NULL → 1；library NULL → 400；name NULL → 1；
// 名字不存在 → 500（cudaErrorSymbolNotFound）。成功路径：PTX 夹具的
// .visible .entry → rc=0 + 非空句柄（两侧一致，SA-0067.md §五.1）。
extern "C" cudaError_t cudaLibraryGetKernel(cudaKernel_t *pKernel, cudaLibrary_t library, const char *name) {
  OPENCUDA_RECORD_LOCAL(cudaLibraryGetKernel);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverLibraryFamilyApi &api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.library_get_kernel(reinterpret_cast<CUkernel *>(pKernel),
                                            reinterpret_cast<CUlibrary>(library), name));
}

// ── cudaLibraryEnumerateKernels ───────────────────────────────────────────────
//
// 把库里的 kernel 句柄写进调用方缓冲（最多 numKernels 个）。实测：缓冲 NULL
// 且 n=0 → 1；n=0（缓冲非 NULL）→ 0；library NULL → 400；n > 实际数量 → 0
// （只写实际数量个）。枚举结果与 GetKernel 的句柄相同（实测 k0 == get_kernel）。
extern "C" cudaError_t cudaLibraryEnumerateKernels(cudaKernel_t *kernels, unsigned int numKernels, cudaLibrary_t lib) {
  OPENCUDA_RECORD_LOCAL(cudaLibraryEnumerateKernels);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverLibraryFamilyApi &api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.library_enumerate_kernels(reinterpret_cast<CUkernel *>(kernels),
                                                   numKernels, reinterpret_cast<CUlibrary>(lib)));
}

// ── cudaLibraryGetKernelCount ─────────────────────────────────────────────────
//
// 查询库里 kernel 的数量。实测：count NULL → 1；library NULL → 400；PTX 夹具
// （1 个 .entry）→ count=1（与构造一致，SA-0067.md §五.1）。
// ⚠ 悬空句柄会段错误（官方同崩，见 cudaLibraryUnload 注释）。
extern "C" cudaError_t cudaLibraryGetKernelCount(unsigned int *count, cudaLibrary_t lib) {
  OPENCUDA_RECORD_LOCAL(cudaLibraryGetKernelCount);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverLibraryFamilyApi &api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.library_get_kernel_count(count, reinterpret_cast<CUlibrary>(lib)));
}

// ── cudaLibraryGetGlobal ──────────────────────────────────────────────────────
//
// 按名取库内全局变量的设备地址与大小。实测：dptr/bytes **两个都** NULL → 1
// （只一个 NULL = 忽略该出参，rc=0）；library NULL → 400；name NULL → 1；
// 名字不存在 → 500；**拿 kernel 名当 global 名 → 1**（类型不匹配不是 500）。
// 成功路径：PTX 夹具的 .global .u32 → dptr 非空 + bytes=4（两侧一致）。
extern "C" cudaError_t cudaLibraryGetGlobal(void **dptr, size_t *bytes, cudaLibrary_t library, const char *name) {
  OPENCUDA_RECORD_LOCAL(cudaLibraryGetGlobal);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverLibraryFamilyApi &api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.library_get_global(reinterpret_cast<CUdeviceptr *>(dptr), bytes,
                                            reinterpret_cast<CUlibrary>(library), name));
}

// ── cudaLibraryGetManaged ─────────────────────────────────────────────────────
//
// 按名取库内 **managed** 变量的托管地址与大小（与 cudaGetSymbolAddress 的
// 「永久转发」决策不同：本符号走 library 句柄内部路径，不依赖 fat-binary
// 登记表 → 可自研，任务书 §四.5 的判断成立）。
// ⚠ 实测（SA-0067.md §五.4）：PTX 没有 managed 状态空间 → 纯 PTX 夹具喂
//   .global 名回 500（两侧一致）→ 成功路径在纯 g++ 单测里不可达；错误路径
//   （lib NULL → 400 / 双 NULL → 1 / name NULL → 1 / 不存在名 → 500）全覆盖。
extern "C" cudaError_t cudaLibraryGetManaged(void **dptr, size_t *bytes, cudaLibrary_t library, const char *name) {
  OPENCUDA_RECORD_LOCAL(cudaLibraryGetManaged);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  const DriverLibraryFamilyApi &api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  return ToCudaError(api.library_get_managed(reinterpret_cast<CUdeviceptr *>(dptr), bytes,
                                             reinterpret_cast<CUlibrary>(library), name));
}

// ── 观测钩子（只读计数，不改行为） ──────────────────────────────────────────
//
// 单元测试用它证明「走的是本地路径」而不是「转发给官方」。
// 这个名字不以 `cuda` / `__cuda` 开头 → gen_forwarders.py 不会把它当成
// 「已实现的 CUDA 符号」（与 graph_a3b.cc 的钩子同一做法）。
extern "C" unsigned long long opencuda_cudart_library_family_local_count(void) {
  return static_cast<unsigned long long>(::opencuda::cudart::LibraryFamilyLocalCallCount());
}
