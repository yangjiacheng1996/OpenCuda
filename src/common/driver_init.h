// OpenCuda · 公共设施 · 驱动初始化（**共享** —— 所有「驱动直通」公开入口都要先调它）
//
// 任务：T-fix-driver-init-ordering · SA-0039（修 ISSUE-0001，跨批次 P1 缺陷）
//
// ════════════════════════════════════════════════════════════════════════════
// 一、为什么需要它（2026-12-04 实测，不是推测）
// ════════════════════════════════════════════════════════════════════════════
//
// 官方 runtime 是**惰性初始化**的：进程里**第一次**调用任何 runtime API 时，
// runtime 自己完成驱动初始化（`cuInit` + 当前设备的 primary context）。
//
// 我们的实现**不走 runtime**，而是 `dlopen("libcuda.so.1")` + `dlsym` **直连驱动**
// （硬约束：产物不得 `NEEDED libcuda.so.1`，见 ADR-002）→ 若某个驱动直通符号是
// **进程的第一个 CUDA 调用**，驱动还没初始化 → 返回 `CUDA_ERROR_NOT_INITIALIZED`
// （= 3 = `cudaErrorInitializationError`），而官方返回的是正常的业务错误码。
//
// ⚠️ **差分测不出来**：差分框架的**全部用例在同一个进程里跑** → 前面的用例已经把
//   驱动初始化了 → 后面的驱动直通用例看不到「驱动未初始化」。
//   → 必须用「**独立进程 + 只调一个符号**」的探针验（见 tests/unit/cudart/
//     test_cudart_driver_init.cc 与 docs/runtime-surface.md §G）。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、**只 `cuInit(0)` 不够**（本批实测 —— 与任务书「照抄 SA-0037」的预期不同）
// ════════════════════════════════════════════════════════════════════════════
//
// SA-0037 在 `ipc_p2p.cc` 里自己写的版本只做了 `cuInit(0)` —— 那对它那一族
// （device 级查询，**不需要 context**）是够的，但**对需要 context 的族不够**。
//
// 实测（CUDA 13.0 · RTX 4070 Laptop sm_89 · **独立进程** · 只调一个符号）：
//
//   驱动调用                                只 cuInit(0)   再 + primary context   官方 runtime
//   ─────────────────────────────────────  ────────────   ───────────────────   ────────────
//   cuEventCreate(&e, 2)                          201                0                    0
//   cuStreamGetPriority(CU_STREAM_LEGACY, &p)     201                0                    0
//   cuStreamBeginCapture_v2(LEGACY, 0)            201              900                  900
//   cuMemcpy2D_v2(host/host, 两侧全 NULL)          201                1                    1
//   cuGraphGetNodes(NULL, NULL, &n)                 1                1                    1
//   cuGraphDestroy(NULL)                            1                1                    1
//   cuKernelSetAttribute(8, 1024, NULL, 0)        400              400                  400
//
// → 201 = `CUDA_ERROR_INVALID_CONTEXT`。**必须**再保证「有一个 current context」。
//   官方 runtime 惰性初始化做的就是这件事（当前设备 = 0 的 primary context）。
//   （只 `cuInit` 的话，7 个受影响符号里有 4 个仍然与官方不一致。）
//
// ════════════════════════════════════════════════════════════════════════════
// 三、语义（与官方 runtime 的惰性初始化对齐）
// ════════════════════════════════════════════════════════════════════════════
//
//   ① `dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL)` —— 用**库名**不是绝对路径
//      （AGENTS.md §8.2 禁止在 src/ 里硬编码绝对路径；与其它实现文件同一套做法）。
//   ② `dlsym("cuInit")` → `cuInit(0)`。**幂等**（实测连续两次都返回 0）。
//   ③ `cuCtxGetCurrent(&ctx)`：
//        * **已经有** current context → **什么都不做**（它可能是官方 runtime 建的，
//          也可能是调用方自己 `cuCtxCreate` 的 —— 我们不覆盖别人的选择）；
//        * **没有** → `cuDevicePrimaryCtxRetain(&ctx, 0)` + `cuCtxSetCurrent(ctx)`
//          （runtime 的默认当前设备是 0；引用**故意不释放**，与 SA-0037 同一理由：
//           启用过对等访问 / 建过流的 context 必须一直存活）。
//   ④ 整个过程在进程内**只做一次**（函数内 `static`，C++11 起初始化线程安全）。
//
// ⚠️ **实测不扰动官方 runtime**：本工具跑完之后，官方改名副本的
//    `cudaRuntimeGetVersion` / `cudaGetDeviceCount` / `cudaSetDevice(0)` /
//    `cudaMalloc(1024)` / `cudaFree` / `cudaSetDeviceFlags(0)` /
//    `cudaGetLastError` **全部返回 0**（2026-12-04 实测）。
//
// ⚠️ **`cuInit` 必须走 `dlsym`** —— 绝不能产生 `NEEDED libcuda.so.1`
//    （ADR-002；验收会查 `readelf -d | grep NEEDED` 与
//     `nm -D --undefined-only | grep -i cuInit` → 期望 0 个）。
//
// ════════════════════════════════════════════════════════════════════════════
// 四、失败时怎么办
// ════════════════════════════════════════════════════════════════════════════
//
// 返回 `false` → 调用方返回 `cudaErrorInitializationError(3)`。
// **不自己编错误码**（AGENTS.md §5.3：转发/实现失败时必须给官方错误码，绝不伪造成功）。
//
// ⚠️ **这一分支在本机无法实测**（本机驱动正常，造不出「驱动初始化失败」的场景）
//   → 按「初始化失败就返回 3」处理，与 SA-0037 的既有行为一致。
//
// ════════════════════════════════════════════════════════════════════════════
// 五、为什么定义放在头文件里（`inline`）而不是 .cc
// ════════════════════════════════════════════════════════════════════════════
//
// `CMakeLists.txt` 的 `opencuda_core` 目标用的是**显式源文件清单**
// （`src/common/common_log.cc` / `common_error.cc` / `common_path.cc` /
//  `common_version.cc` + `src/forward/*.cc`），**不是 GLOB**；而本任务的白名单
// **不含** `CMakeLists.txt`（AGENTS.md §1.9：公共文件变更由 PM 统一处理）。
//
// → 若把定义放进 `.cc`，5 个实现文件会**链接期找不到符号**（undefined reference）。
// → 因此定义以 `inline` 放在本头文件里：**零 CMake 改动**即可用上。
//   （`inline` 函数的函数内 `static` 在整个产物里**只有一份** → 「只初始化一次」成立。）
// → `src/common/driver_init.cc` 是配套的**编译期自检 TU**（见该文件里的说明）。
//   PM 若把 `src/common` 改成 GLOB、或把 `driver_init.cc` 加进 `opencuda_core`，
//   本头文件**不需要任何改动**（不会产生重复符号）。

#ifndef OPENCUDA_COMMON_DRIVER_INIT_H_
#define OPENCUDA_COMMON_DRIVER_INIT_H_

#include <cuda.h>

#include <dlfcn.h>

namespace opencuda {
namespace common {

// 数值契约（换 CUDA 版本时若漂了，编译期就报错，而不是运行时静默返回错码）。
static_assert(static_cast<int>(CUDA_SUCCESS) == 0, "CUDA_SUCCESS 必须是 0");

namespace driver_init_detail {

// ── 驱动入口的函数指针类型（自己写，不依赖 cuda.h 的宏）───────────────────
using CuInitFn = CUresult (*)(unsigned int);
using CuCtxGetCurrentFn = CUresult (*)(CUcontext*);
using CuDevicePrimaryCtxRetainFn = CUresult (*)(CUcontext*, CUdevice);
using CuCtxSetCurrentFn = CUresult (*)(CUcontext);

}  // namespace driver_init_detail

// ── 确保驱动已初始化（进程内只做一次；幂等）────────────────────────────────
//
// 返回 `true`  = 驱动已初始化，且有一个 current context；
// 返回 `false` = `dlopen` / `dlsym` / `cuInit` / primary context 任一步失败
//                → 调用方应返回 `cudaErrorInitializationError(3)`。
//
// ⚠️ **只在公开入口调一次**，不要在每个驱动函数调用点都调（任务书 §七.2）。
inline bool EnsureDriverInitialized() {
  static const bool ok = []() {
    using namespace driver_init_detail;

    // ① 载入官方 Driver（**库名**，让加载器按 ld.so.cache 解析）。
    void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      return false;
    }

    // ② cuInit —— **全部走 dlsym**：绝不产生 `NEEDED libcuda.so.1`（ADR-002）。
    const CuInitFn init = reinterpret_cast<CuInitFn>(dlsym(handle, "cuInit"));
    if (init == nullptr) {
      return false;
    }
    // cuInit(0) 是**幂等**的（实测：连续两次都返回 0）。
    if (init(0) != CUDA_SUCCESS) {
      return false;
    }

    const CuCtxGetCurrentFn ctx_get_current =
        reinterpret_cast<CuCtxGetCurrentFn>(dlsym(handle, "cuCtxGetCurrent"));
    const CuDevicePrimaryCtxRetainFn primary_ctx_retain =
        reinterpret_cast<CuDevicePrimaryCtxRetainFn>(dlsym(handle, "cuDevicePrimaryCtxRetain"));
    const CuCtxSetCurrentFn ctx_set_current =
        reinterpret_cast<CuCtxSetCurrentFn>(dlsym(handle, "cuCtxSetCurrent"));
    if (ctx_get_current == nullptr || primary_ctx_retain == nullptr ||
        ctx_set_current == nullptr) {
      return false;
    }

    // ③ 已经有 current context → **不动它**（可能是官方 runtime 或调用方建的）。
    CUcontext current = nullptr;
    if (ctx_get_current(&current) == CUDA_SUCCESS && current != nullptr) {
      return true;
    }

    // ④ 没有 → 按 runtime 的默认当前设备（0）建 primary context 并设为 current。
    //    ⚠ 引用**故意不释放**：context 必须一直存活（与 SA-0037 同一理由）。
    CUcontext primary = nullptr;
    if (primary_ctx_retain(&primary, 0) != CUDA_SUCCESS || primary == nullptr) {
      return false;
    }
    return ctx_set_current(primary) == CUDA_SUCCESS;
  }();
  return ok;
}

}  // namespace common
}  // namespace opencuda

#endif  // OPENCUDA_COMMON_DRIVER_INIT_H_
