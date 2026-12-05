// OpenCuda · libcudart · memory · host 指针查询（2 个符号）
//
// 任务：T-m7-external-memory-host-query · SA-0052（阶段 2 批次 E4）
//
// ════════════════════════════════════════════════════════════════════════════
// 一、官方行为实测（2026-12-05 · WSL · CUDA 13.0 · RTX 4070 Laptop sm_89）
// ════════════════════════════════════════════════════════════════════════════
//
// 五类输入：cudaHostAlloc 的指针 / cudaHostRegister 的指针 / 普通 malloc /
// 设备指针（cudaMalloc）/ NULL。每场景独立进程。
//
// ── cudaHostGetDevicePointer（官方 vs 驱动直调 cuMemHostGetDevicePointer_v2）──
//
//   输入                 官方                驱动直调            一致？
//   cudaHostAlloc 指针   0，写出参(设备地址)  0，写出参(同地址)   ✓
//   cudaHostRegister 指针 0，写出参           0，写出参           ✓
//   普通 malloc          1，写出参 **NULL**   1，写出参 **0**     ✓（都写）
//   设备指针             1，写出参 **NULL**   1，写出参 **0**     ✓（都写）
//   NULL                 1，出参**不写**      1，出参**写 0**     ✗ 唯一差异！
//   出参 NULL + 合法指针 1                    1                        ✓
//   出参 NULL + malloc    1                    1                        ✓（两个同时非法）
//   flags=99 + 合法指针   1                    1                        ✓
//
//   ⚠ 注意「失败时官方**写 NULL** 出参」（malloc/设备指针两类）——
//     这与本项目其它符号「失败不写出参」的惯例**不同**，是实测事实。
//     驱动直调同样写 0 → 透传天然一致。
//
// ── cudaHostGetFlags（官方 vs 驱动直调 cuMemHostGetFlags）──────────────────
//
//   输入                 官方                驱动直调            一致？
//   cudaHostAlloc 指针   0，写 flags=0x2      0，写 flags=0x2     ✓
//   cudaHostRegister 指针 0，写 flags=0x2      0，写 flags=0x2     ✓
//   普通 malloc          1，出参**不写**      1，出参**不写**     ✓
//   设备指针             1，出参不写          1，出参不写         ✓
//   NULL                 1，出参不写          1，出参不写         ✓
//   pFlags NULL + 合法   1（不崩）            1                    ✓
//   pFlags NULL + malloc  1                    1                    ✓（两个同时非法）
//
//   ⚠ 本机所有页锁定内存（无论 cudaHostAlloc(flags=0) 还是 Mapped）GetFlags
//     都返回 **0x2**（cudaHostAllocMapped）—— WSL 驱动的行为，官方与驱动
//     一致 → 透传即可，不需要解释它为什么。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、实现说明
// ════════════════════════════════════════════════════════════════════════════
//
// cudaHostGetDevicePointer：
//   ① pDevice == NULL → 1（实测官方 1；先判，与官方同序）
//   ② pHost == NULL   → 1 且**不写** pDevice（实测官方不写；驱动会写 0
//      → 这是唯一差异点，前置检查拦住）
//   ③ 驱动直调（局部 CUdeviceptr 接住）；失败时驱动把局部量写 0（实测）→
//      把 0 搬给 *pDevice（= 官方失败时写 NULL 的行为）；成功搬设备地址。
//
// cudaHostGetFlags：纯透传（pFlags 直接给驱动；实测所有路径官方==驱动，
//   含失败时都不写出参、pFlags NULL 时都返回 1 不崩）。
//
// 驱动 API 全部 dlsym（dlopen("libcuda.so.1") 库名，进程内一次）——
// 构建期绝不链接 libcuda.so.1（ADR-002）。
// ⚠ cuda.h:98 把 cuMemHostGetDevicePointer #define 到 _v2 → dlsym 取 _v2，
//   取不到再退回基名（与 SA-0037 对 cuIpcOpenMemHandle 的处置同一套）。

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <type_traits>

#include "common/driver_init.h"
#include "common/last_error.h"
#include "libcudart/memory/host_query.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 驱动 API 的函数指针类型（自己写，不依赖 cuda.h 的宏）──────────────────
using HostGetDevicePointerFn = CUresult (*)(CUdeviceptr*, void*, unsigned int);
using HostGetFlagsFn = CUresult (*)(unsigned int*, void*);

struct DriverHostQueryApi {
  HostGetDevicePointerFn host_get_device_pointer = nullptr;
  HostGetFlagsFn host_get_flags = nullptr;
  bool ok = false;
};

// dlopen libcuda.so.1（进程内只做一次；**库名**不是绝对路径 —— AGENTS.md §8.2）。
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
const DriverHostQueryApi& GetDriverApi() {
  static DriverHostQueryApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = DriverHandle();
    if (handle == nullptr) {
      return;
    }
    // ⚠ cuda.h:98：cuMemHostGetDevicePointer 被 #define 到 _v2 → 取 _v2；
    //   若某个驱动只导出基名，则退回基名（两者实测行为逐项相同）。
    api.host_get_device_pointer = reinterpret_cast<HostGetDevicePointerFn>(
        dlsym(handle, "cuMemHostGetDevicePointer_v2"));
    if (api.host_get_device_pointer == nullptr) {
      api.host_get_device_pointer = reinterpret_cast<HostGetDevicePointerFn>(
          dlsym(handle, "cuMemHostGetDevicePointer"));
    }
    api.host_get_flags =
        reinterpret_cast<HostGetFlagsFn>(dlsym(handle, "cuMemHostGetFlags"));
    api.ok = api.host_get_device_pointer != nullptr && api.host_get_flags != nullptr;
  });
  return api;
}

// ── CUresult → cudaError_t ──────────────────────────────────────────────────
//
// 这一族实测只会返回 0 / 1 / 3 三种码 → 两侧数值逐个相同（static_assert 钉死）。
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) ==
                  static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) ==
                  static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");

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
      case CUDA_ERROR_NOT_INITIALIZED:
        return cudaErrorInitializationError;
      default:
        // 其余码：两套枚举刻意对齐 → 数值透传（与 external_memory.cc 同一套）。
        return static_cast<cudaError_t>(static_cast<int>(result));
    }
  }();
  ::opencuda::error::SetThreadLastError(oc_mapped_);
  return oc_mapped_;
}

// ── ABI 守卫：2 个公开入口的参数类型必须与官方声明逐字一致 ────────────────
static_assert(std::is_same<decltype(&::cudaHostGetDevicePointer),
                           cudaError_t (*)(void**, void*, unsigned int)>::value,
              "cudaHostGetDevicePointer 的参数类型必须与官方声明逐字一致");
static_assert(std::is_same<decltype(&::cudaHostGetFlags),
                           cudaError_t (*)(unsigned int*, void*)>::value,
              "cudaHostGetFlags 的参数类型必须与官方声明逐字一致");

// ── 观测钩子的计数 ──────────────────────────────────────────────────────────
std::atomic<uint64_t>& LocalCallCounter() {
  static std::atomic<uint64_t>* counter = new std::atomic<uint64_t>(0);
  return *counter;
}

}  // namespace

namespace opencuda {
namespace cudart {

uint64_t HostQueryLocalCallCount() {
  return LocalCallCounter().load(std::memory_order_relaxed);
}

}  // namespace cudart
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 2 个公开入口
// ════════════════════════════════════════════════════════════════════════════

// ── cudaHostGetDevicePointer —— 自研：驱动直通 + pHost NULL 前置检查 ───────
//
// 官方声明（cuda_runtime_api.h:5052）。
// 实测表见文件头 §一：五类输入里唯一的官方/驱动差异是「pHost==NULL 时
// 驱动写 *pdptr=0 而官方不写」→ 前置检查拦住；其余全部透传。
extern "C" cudaError_t cudaHostGetDevicePointer(void** pDevice, void* pHost,
                                                unsigned int flags) {
  OPENCUDA_RECORD_LOCAL(cudaHostGetDevicePointer);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverHostQueryApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // 实测：出参 NULL → 官方 1（不崩）。先判，与官方同序。
  if (pDevice == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // 实测：pHost NULL → 官方 1 且**不写**出参；驱动会写出参 0（唯一差异）
  // → 前置检查拦住，保证「不写」与官方一致。
  if (pHost == nullptr) {
    OC_RETURN_ERR(cudaErrorInvalidValue);
  }
  // 局部接住驱动的出参：失败时驱动写 0（实测）→ 搬给调用方 = 官方的「写 NULL」。
  CUdeviceptr device_pointer = 0;
  const CUresult rc = api.host_get_device_pointer(&device_pointer, pHost, flags);
  *pDevice = reinterpret_cast<void*>(static_cast<uintptr_t>(device_pointer));
  return ToCudaError(rc);
}

// ── cudaHostGetFlags —— 自研：驱动直通（纯透传）────────────────────────────
//
// 官方声明（cuda_runtime_api.h:5074）。
// 实测表见文件头 §一：五类输入 + pFlags NULL 全部逐项一致（失败时两侧都
// **不写**出参；pFlags NULL 时两侧都返回 1 不崩）→ 连前置检查都不需要。
extern "C" cudaError_t cudaHostGetFlags(unsigned int* pFlags, void* pHost) {
  OPENCUDA_RECORD_LOCAL(cudaHostGetFlags);
  LocalCallCounter().fetch_add(1, std::memory_order_relaxed);

  const DriverHostQueryApi& api = GetDriverApi();
  if (!api.ok) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  if (!::opencuda::common::EnsureDriverInitialized()) {
    OC_RETURN_ERR(cudaErrorInitializationError);
  }
  // pFlags / pHost 原样透传：驱动对「pFlags NULL」「pHost 非页锁定」「pHost
  // NULL」都返回 1 且不写出参（实测与官方逐项一致）。
  return ToCudaError(api.host_get_flags(pFlags, pHost));
}
