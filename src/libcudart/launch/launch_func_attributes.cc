// OpenCuda · libcudart · 函数属性与占用率查询（转发实现）
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cudaFuncSetAttribute                            —— 公开 API：设置函数属性
//   cudaFuncGetAttributes                           —— 公开 API：读取函数属性
//   cudaOccupancyMaxActiveBlocksPerMultiprocessor   —— 公开 API：占用率查询
//
// 三个都是 coverage.csv 里的 **P2 长尾**（resnet50 实测 0 次），
// 但它们属于 libcudart 的公开 API：其它模型 / 其它阶段（训练、定制 kernel、
// Tensor Core 相关的动态共享内存设置）会用上，必须有导出面。
//
// ── M1 的边界：只转发，不重实现 ────────────────────────────────────────────
//
// 与 launch_kernel.cc 相同的纪律：
//
//   * **不做本地参数校验** —— 校验是官方的语义。我们若自己判「attr 非法」
//     就返回自己的错误码，会覆盖官方 `cudaErrorInvalidValue` 的语义
//     （AGENTS.md §6.2「错误码必须透传」：框架按 cudaError_t 的具体值分支）。
//   * **不改写返回值**、**不做参数加工** —— 一律原样透传。
//
// ── 一个必须知道的官方行为（实测，不是抄来的）──────────────────────────────
//
// `cudaFuncSetAttribute` 的**参数顺序**决定了官方先校验哪个：
//
//   cudaFuncSetAttribute(nullptr, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024)
//       → 98 (cudaErrorInvalidDeviceFunction)
//   cudaFuncSetAttribute(nullptr, (cudaFuncAttribute)99, 1024)
//       → 1  (cudaErrorInvalidValue)
//
// 即 **attr 非法**时官方**先**返回 InvalidValue，**还没**去碰 func 指针。
// 这个可观测差异正是单元测试「参数原样透传」的判据：
// 若我们把 attr 换成别的值再送过去，两次调用的结果就会一样 → 判据失效。
//
// 反过来，`cudaFuncGetAttributes` 的**第一个参数**（输出结构体指针）也可观测：
//
//   cudaFuncGetAttributes(nullptr, nullptr)  → 1  (cudaErrorInvalidValue)
//   cudaFuncGetAttributes(&attrs, nullptr)  → 98 (cudaErrorInvalidDeviceFunction)
//
// ⚠️ 另外：**不要用非空的野指针当 func**（例如 (void*)0x1234）——
// 官方会直接解引用它 → **段错误**。单元测试一律用 nullptr 做非法输入。

#include <cuda_runtime_api.h>

#include "opencuda/opencuda_forward_template.h"

// ── `cudaFuncSetAttribute` ──────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:4030）：
//
//   extern __host__ __cudart_builtin__ cudaError_t CUDARTAPI
//       cudaFuncSetAttribute(const void *func, enum cudaFuncAttribute attr, int value);
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaFuncSetAttribute(const void* func, cudaFuncAttribute attr, int value) {
  return OPENCUDA_FORWARD_CUDA(cudaFuncSetAttribute, func, attr, value);
}

// ── `cudaFuncGetAttributes` ─────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:3971）：
//
//   extern __host__ __cudart_builtin__ cudaError_t CUDARTAPI
//       cudaFuncGetAttributes(struct cudaFuncAttributes *attr, const void *func);
//
// ⚠️ 官方写的是 `struct cudaFuncAttributes *`；C++ 里 `struct cudaFuncAttributes`
// 与 `cudaFuncAttributes` 是**同一个类型**（前者是带 elaborated-type-specifier
// 的写法），所以签名一致、ABI 一致。
//
// ⚠️ 这个符号的兜底弱桩**也不会被自动生成**（参数里带 `struct` → 生成器跳过），
// 所以本文件的强定义就是它唯一的导出。
extern "C" cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, const void* func) {
  return OPENCUDA_FORWARD_CUDA(cudaFuncGetAttributes, attr, func);
}

// ── `cudaOccupancyMaxActiveBlocksPerMultiprocessor` ─────────────────────────
//
// 官方声明（cuda_runtime_api.h:4276）：
//
//   extern __host__ __cudart_builtin__ cudaError_t CUDARTAPI
//       cudaOccupancyMaxActiveBlocksPerMultiprocessor(
//           int *numBlocks, const void *func, int blockSize, size_t dynamicSMemSize);
extern "C" cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, const void* func, int blockSize, size_t dynamicSMemSize) {
  return OPENCUDA_FORWARD_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor, numBlocks, func, blockSize, dynamicSMemSize);
}
