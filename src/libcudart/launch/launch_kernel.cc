// OpenCuda · libcudart · kernel 发射（转发实现）
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   __cudaLaunchKernel        —— `__cuda*` **内部入口**，P0（实测 67 次/模型运行）
//   __cudaLaunchKernel_ptsz   —— 同上的 per-thread 默认流变体
//   cudaLaunchKernel          —— 公开 API
//   cudaLaunchKernelExC       —— 公开 API（带 launch config）
//
// ── 为什么 `__cuda*` 要单独开一个文件 ───────────────────────────────────────
//
// `__cudaLaunchKernel` 是 **nvcc 生成的代码**与**框架**进入 CUDA Runtime 的
// 内部入口（AGENTS.md §4.2 的 coverage.csv 里它是 P0：实测一次模型运行 67 次）。
//
// 它的声明在官方 `crt/device_functions.h` 里，但被 `#if defined(__CUDACC__)`
// 挡住了 —— 本项目用**纯 g++** 编译 .cc（AGENTS.md §8.2），拿不到声明。
// 强行包含会编译失败（`__DEVICE_HOST_FUNCTIONS_STATIC_DECL__` 未定义）。
//
// 解法：声明由 SA-0007 **逐字抄**在 `include/opencuda/cuda_runtime_internal.h`
// 里 —— 那是**只复制声明**，符合 AGENTS.md §7.2 的净室要求。
// 本文件**直接用那个头文件**，不自己抄第二份，也不加任何宏。
//
// ── M1 的边界：只转发，不重实现 ────────────────────────────────────────────
//
// AGENTS.md §4.1 把 M1 的验收标准定为「转发层 + libcudart 最小集」；
// 本地重实现是后续里程碑的事。所以本文件里：
//
//   * **不做本地参数校验** —— 参数校验属于**官方**的语义。我们若自己加校验，
//     就会把官方的 `cudaErrorInvalidDeviceFunction` 改写成我们自己的错误码，
//     而框架是按 `cudaError_t` 的**具体值**分支的（AGENTS.md §6.2
//     「错误码必须透传」）—— 改写等于违约。
//   * **不改写返回值** —— 官方返回什么就返回什么，包括非 0 的错误码。
//   * **不做参数加工** —— dim3 / 指针 / 枚举 / 整型一律原样送到官方。
//
// 计数（转发层即覆盖率探针，§6.2）在转发路径上**自动完成**，不需要手写。

#include <cuda_runtime_api.h>

#include "opencuda/cuda_runtime_internal.h"
#include "opencuda/opencuda_forward_template.h"

// ── `__cudaLaunchKernel` ────────────────────────────────────────────────────
//
// 官方声明（crt/device_functions.h:2932-2939，逐字抄在 cuda_runtime_internal.h）：
//
//   extern "C" cudaError_t CUDARTAPI __cudaLaunchKernel(
//       cudaKernel_t kernel, dim3 gridDim, dim3 blockDim,
//       void **args, size_t sharedMem, cudaStream_t stream);
//
// ⚠️ 签名**必须写在一行里**：tools/forward/gen_forwarders.py 的自动扫描用
// 正则 `^\s*(?:extern\s+"C"\s+)?<返回类型>\s+(<符号名>)\s*\([^;{]*\)\s*\{`
// 识别「本项目已实现的强定义」，跨行的签名会让它漏扫 → 弱符号兜底桩与强实现
// 同时存在（链接器仍选强实现，但「谁负责这个符号」就不可查了 —— §4.3）。
extern "C" cudaError_t __cudaLaunchKernel(cudaKernel_t kernel, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t stream) {
  return OPENCUDA_FORWARD_CUDA(__cudaLaunchKernel, kernel, gridDim, blockDim, args, sharedMem, stream);
}

// ── `__cudaLaunchKernel_ptsz` ───────────────────────────────────────────────
//
// per-thread 默认流变体：**参数列表与基础名完全相同**，只有「默认流」的语义不同
// （官方头文件里 `__CUDART_API_PTSZ(api)` → `api ## _ptsz`，
//  且只在 `CUDA_API_PER_THREAD_DEFAULT_STREAM` 被定义时才展开 —— 我们没定义，
//  所以预处理后的头文件里**只有基础名**的声明）。
//
// 官方 .so 两种都导出（实测 nm -D），所以这一路必须**单独转发**。
extern "C" cudaError_t __cudaLaunchKernel_ptsz(cudaKernel_t kernel, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t stream) {
  return OPENCUDA_FORWARD_CUDA(__cudaLaunchKernel_ptsz, kernel, gridDim, blockDim, args, sharedMem, stream);
}

// ── `cudaLaunchKernel` ──────────────────────────────────────────────────────
//
// 公开 API（cuda_runtime_api.h:3766）：
//
//   extern __host__ cudaError_t CUDARTAPI cudaLaunchKernel(
//       const void *func, dim3 gridDim, dim3 blockDim,
//       void **args, size_t sharedMem, cudaStream_t stream);
extern "C" cudaError_t cudaLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t stream) {
  return OPENCUDA_FORWARD_CUDA(cudaLaunchKernel, func, gridDim, blockDim, args, sharedMem, stream);
}

// ── `cudaLaunchKernelExC` ───────────────────────────────────────────────────
//
// 公开 API（cuda_runtime_api.h:3829）：
//
//   extern __host__ cudaError_t CUDARTAPI cudaLaunchKernelExC(
//       const cudaLaunchConfig_t *config, const void *func, void **args);
//
// ⚠️ **三个参数**（不是两个）。CUDA 13.0 把 `func` 从 `config` 里拆了出来 ——
// 抄成两个参数会让 ABI 与官方不一致，而 ABI 不一致 = 整条链路一起崩
// （AGENTS.md §7.3 的 ABI 约束）。
//
// 另外注意：这个符号的兜底弱桩**不会被自动生成** —— 生成器遇到参数里带
// `struct` 的声明会跳过（`cudaLaunchConfig_t` 的声明写作 `struct cudaLaunchConfig`）。
// 所以**本文件的强定义就是它唯一的导出**（见 gen_forwarders.py 的 _SKIP_PATTERNS）。
extern "C" cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* config, const void* func, void** args) {
  return OPENCUDA_FORWARD_CUDA(cudaLaunchKernelExC, config, func, args);
}
