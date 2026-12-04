// OpenCuda · 公共设施 · 驱动初始化的**编译期自检 TU**
//
// 任务：T-fix-driver-init-ordering · SA-0039
//
// ⚠️ **本文件目前不在构建里**（原因见 `driver_init.h` §五）：
//   `CMakeLists.txt` 的 `opencuda_core` 目标用的是**显式源文件清单**（不是 GLOB），
//   而本任务的白名单**不含** `CMakeLists.txt`（AGENTS.md §1.9：公共文件变更由 PM
//   统一处理）。
//   → `EnsureDriverInitialized()` 的定义以 `inline` 放在 `src/common/driver_init.h` 里，
//     5 个实现文件**不需要任何 CMake 改动**就能用上它（否则会链接期
//     undefined reference）。
//
// → 本 TU 只做**编译期**自检（**不产生任何运行期副作用、不定义任何符号**）：
//   * 证明 `driver_init.h` **自包含**（单 include 它不会缺头）；
//   * 把「驱动返回码 ↔ runtime 错误码」的数值契约钉成**编译期事实**
//     （换 CUDA 版本时若数值漂了，编译期就报错，而不是运行时静默返回错码）。
//
// → PM 若把本文件加进 `opencuda_core`（或把 `src/common` 改成 GLOB），
//   本 TU 会正常编译，且**不会**与头文件里的 `inline` 定义产生重复符号。
//   届时若想把定义搬进 `.cc`：删掉头文件里的 `inline` 定义 + 在此处补一个
//   out-of-line 定义即可（调用方**不需要**改）。
//
// ⚠️ **不要**在本 TU 里加任何「会调用 EnsureDriverInitialized()」的静态初始化 —
//   那会在产物**加载期**就创建 primary context（改变了「惰性」的语义）。

#include <cuda.h>
#include <cuda_runtime_api.h>

#include "common/driver_init.h"

// ── 数值契约（编译期事实）───────────────────────────────────────────────────
static_assert(static_cast<int>(CUDA_SUCCESS) == static_cast<int>(cudaSuccess),
              "CUDA_SUCCESS 必须与 cudaSuccess 同值");
static_assert(static_cast<int>(CUDA_ERROR_NOT_INITIALIZED) ==
                  static_cast<int>(cudaErrorInitializationError),
              "CUDA_ERROR_NOT_INITIALIZED 必须与 cudaErrorInitializationError 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_CONTEXT) ==
                  static_cast<int>(cudaErrorDeviceUninitialized),
              "CUDA_ERROR_INVALID_CONTEXT 必须与 cudaErrorDeviceUninitialized 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_HANDLE) ==
                  static_cast<int>(cudaErrorInvalidResourceHandle),
              "CUDA_ERROR_INVALID_HANDLE 必须与 cudaErrorInvalidResourceHandle 同值");
static_assert(static_cast<int>(CUDA_ERROR_INVALID_VALUE) ==
                  static_cast<int>(cudaErrorInvalidValue),
              "CUDA_ERROR_INVALID_VALUE 必须与 cudaErrorInvalidValue 同值");
