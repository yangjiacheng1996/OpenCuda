// OpenCuda · libcudart · error · 错误码的文本表示（转发实现）
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cudaGetErrorName    —— 错误码 → 枚举名（如 "cudaErrorInvalidDevice"）
//   cudaGetErrorString  —— 错误码 → 英文描述（如 "invalid device ordinal"）
//
// ── 这两个的返回类型与本组其它符号不同 ──────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1232 / 1248）：
//
//   extern __host__ __cudart_builtin__ const char* CUDARTAPI
//       cudaGetErrorName(cudaError_t error);
//   extern __host__ __cudart_builtin__ const char* CUDARTAPI
//       cudaGetErrorString(cudaError_t error);
//
// 返回的是 **`const char*`**，不是 `cudaError_t`。这一点会影响转发层：
//
//   * 转发失败时，forward_dispatch.h 的 ForwardFailure<Ret>::Value() 按返回类型分派：
//     枚举 → 500（cudaErrorSymbolNotFound）；**指针 → nullptr**。
//     即：解析不到符号时我们返回 **nullptr**，绝不返回一段假字符串 ——
//     框架拿 nullptr 去 printf 会崩，而拿一段编造的文本会骗过日志分析
//     （AGENTS.md §5.3「不要伪造成功」在指针返回类型上的对应形态）。
//   * 成功时官方返回的是**自己那张静态字符串表**里的地址。我们**原样透传**
//     这个指针，**不拷贝、不缓存、不拼接** —— 缓存一份文本副本就等于把官方的
//     错误码表抄进我们的仓库（违反 §7.2 净室：那是官方实现，不是公开声明）。
//
// ⚠️ 官方对**未知**错误码的行为（公开文档口径）：返回一个形如
//    "cudaErrorUnknown"/"unknown error" 的兜底文本，而不是 nullptr。
//    我们不预判这一点 —— 由差分测试框架（E4）比对。
//
// ── M1 的边界：只转发，不重实现 ────────────────────────────────────────────
//
//   * **不维护自己的错误码→文本映射表** —— 那会与官方版本脱节（官方会加新错误码）。
//   * **不改写返回值** —— 指针原样透传。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 块注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 → 产物里直接
// 缺这个符号 → 框架在动态链接阶段起不来。
// 所以本文件**只用 // 行注释**，且注释里绝不写「独占一行的完整签名」。

#include <cuda_runtime_api.h>

#include "opencuda/opencuda_forward_template.h"

// ── cudaGetErrorName ────────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1232）：
//
//   extern __host__ __cudart_builtin__ const char* CUDARTAPI
//       cudaGetErrorName(cudaError_t error);
//
// 返回官方静态表里的枚举名指针（不转移所有权，调用方不得 free）。
extern "C" const char* cudaGetErrorName(cudaError_t error) {
  return OPENCUDA_FORWARD_CUDA(cudaGetErrorName, error);
}

// ── cudaGetErrorString ──────────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:1248）：
//
//   extern __host__ __cudart_builtin__ const char* CUDARTAPI
//       cudaGetErrorString(cudaError_t error);
//
// 返回官方静态表里的英文描述指针（不转移所有权，调用方不得 free）。
extern "C" const char* cudaGetErrorString(cudaError_t error) {
  return OPENCUDA_FORWARD_CUDA(cudaGetErrorString, error);
}
