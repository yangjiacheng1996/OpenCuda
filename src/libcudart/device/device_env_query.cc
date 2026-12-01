// OpenCuda · libcudart · device · 运行时版本与驱动入口点查询（转发实现）
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cudaRuntimeGetVersion          —— 取运行时版本号（出参 int*）
//   cudaGetDriverEntryPointByVersion —— 取驱动入口点（出参 void** + 状态枚举*）
//
// ── 为什么这两个放在一起 ────────────────────────────────────────────────────
//
// 它们问的都是「**运行环境**是哪一版 / 能不能拿到某个驱动入口」，
// 与 device_query.cc 问的「**设备**是什么」是两类问题，但都只有出参、
// 没有本地状态，形态一致，所以同一个文件。
//
// ── cudaGetDriverEntryPointByVersion 的参数要特别小心 ───────────────────────
//
// 官方声明（cuda_runtime_api.h:13178，C++ 分支）：
//
//   extern __host__ cudaError_t CUDARTAPI cudaGetDriverEntryPointByVersion(
//       const char *symbol, void **funcPtr, unsigned int cudaVersion,
//       unsigned long long flags, enum cudaDriverEntryPointQueryResult *driverStatus = NULL);
//
// 四个要点：
//
//   1. **第 2 个参数 `void** funcPtr` 是「函数指针的出参」** —— 官方把驱动符号的
//      地址写进去。我们**只透传这个指针**，不解引用、不改写、不缓存
//      （缓存会与官方的符号生命周期脱节）。
//   2. **第 5 个参数 `driverStatus` 也是出参** —— 官方写入「找到 / 没找到 /
//      版本不支持」。同样只透传。
//   3. 官方在 C++ 下给 `driverStatus` 带了**默认参数 = NULL**。我们在本 TU 里
//      **定义**这个函数时**不重复写默认值** —— 重复默认值是编译错误
//      （"default argument given more than once"）。默认值沿用头文件里的声明。
//   4. `enum cudaDriverEntryPointQueryResult` 在 C++ 里就是 `cudaDriverEntryPointQueryResult`
//      （枚举名本身就是类型名），签名用不带 `enum` 的写法即可，
//      decltype 取到的类型与官方逐字节一致。
//
// 实测行为（官方）：
//   * symbol = "cuInit", cudaVersion = 12000 → rc = 0，status = 0（成功），funcPtr 非空；
//   * symbol = 不存在的名字              → rc = 0，status = 1（符号未找到），funcPtr 保持原值；
//   * cudaVersion = 99999（不支持的版本） → rc = 1（cudaErrorInvalidValue），status = 1。
//
// ⚠️ 「rc = 0 但 status = 符号未找到」这个组合很反直觉 —— 官方**用 status 区分**
//    「驱动里没这个符号」与「调用本身失败」。我们**只透传**，绝不替官方合成 status。
//
// ── M1 的边界：只转发，不重实现 ────────────────────────────────────────────
//
//   * **不合成 status** —— 我们不替官方判断「这个驱动符号在不在」。
//   * **不改写返回值** —— rc 与 status 都原样透传。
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

// ── cudaRuntimeGetVersion ───────────────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:9341）：
//
//   extern __host__ __cudart_builtin__ cudaError_t CUDARTAPI
//       cudaRuntimeGetVersion(int *runtimeVersion);
//
// 出参 runtimeVersion 由官方写入（形如 13000 的版本号）。
extern "C" cudaError_t cudaRuntimeGetVersion(int* runtimeVersion) {
  return OPENCUDA_FORWARD_CUDA(cudaRuntimeGetVersion, runtimeVersion);
}

// ── cudaGetDriverEntryPointByVersion ────────────────────────────────────────
//
// 官方声明（cuda_runtime_api.h:13178，C++ 分支）：
//
//   extern __host__ cudaError_t CUDARTAPI cudaGetDriverEntryPointByVersion(
//       const char *symbol, void **funcPtr, unsigned int cudaVersion,
//       unsigned long long flags, enum cudaDriverEntryPointQueryResult *driverStatus = NULL);
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
// ⚠️ **不要**在 driverStatus 后面再写 ` = NULL` —— 头文件里已经有默认值了，
//    在定义处重复写是编译错误。
extern "C" cudaError_t cudaGetDriverEntryPointByVersion(const char* symbol, void** funcPtr, unsigned int cudaVersion, unsigned long long flags, cudaDriverEntryPointQueryResult* driverStatus) {
  return OPENCUDA_FORWARD_CUDA(cudaGetDriverEntryPointByVersion, symbol, funcPtr, cudaVersion, flags, driverStatus);
}
