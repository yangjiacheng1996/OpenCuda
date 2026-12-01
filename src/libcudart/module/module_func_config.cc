// OpenCuda · libcudart · module · 函数的缓存偏好与共享内存 bank（转发实现）
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cudaFuncSetCacheConfig      —— 设置**单个函数**的 L1/共享内存缓存偏好
//   cudaFuncSetSharedMemConfig  —— 设置**单个函数**的共享内存 bank 大小
//
// 官方声明（cuda_runtime_api.h）：
//
//   extern __host__ cudaError_t CUDARTAPI
//       cudaFuncSetCacheConfig(const void *func, enum cudaFuncCache cacheConfig);   // :3936
//
//   extern __CUDA_DEPRECATED __host__ cudaError_t CUDARTAPI
//       cudaFuncSetSharedMemConfig(const void *func, enum cudaSharedMemConfig config);  // :4219
//
// 两个都是 coverage.csv 里的 **P2 长尾**（resnet50 实测 0 次），
// 但属于 libcudart 的公开 API：其它模型 / 定制 kernel / 动态共享内存设置会用到，
// 必须有导出面。
//
// ── M1 的边界：只转发，不重实现 ────────────────────────────────────────────
//
//   * **不做本地参数校验** —— 校验是官方的语义。实测官方对 `func == nullptr`
//     一律返回 98（cudaErrorInvalidDeviceFunction）；我们若自己判「func 非法」
//     就返回自己的错误码，会覆盖官方语义（AGENTS.md §6.2「错误码必须透传」：
//     框架按 cudaError_t 的**具体值**分支，改写会让它走错恢复路径）。
//   * **不改写返回值**、**不做参数加工** —— 一律原样透传。
//
// ── 关于 deprecated 的 cudaFuncSetSharedMemConfig ────────────────────────────
//
// 官方把这个符号标记成 **deprecated**（`__CUDA_DEPRECATED`，在 GCC 下展开为
// `__attribute__((deprecated))`）。我们**照抄官方声明**（§7.2「引用 NVIDIA
// 官方头文件时，只复制声明，不复制实现」），**不「改进」它** —— 不加包装、
// 不改语义、不偷偷复活它、不把它换成 `cudaFuncSetAttribute`。
//
// 但本项目要把它**导出**（框架的未定义符号表里可能有它，见
// tools/forward/gen_forwarders.py 的「未覆盖的符号」一节），所以必须真的定义它。
// 代价是：官方头文件里的 deprecated 属性会**传染**到本 TU 里的同一声明，
// 于是本文件里每一次**引用**它都会触发 -Wdeprecated-declarations 告警。
//
// 所以下面用一对 `#pragma GCC diagnostic` 把告警**局部**关掉 —— 作用域只覆盖
// 这一个符号的定义，不影响别的编译单元。构建脚本 CMakeLists.txt 只对
// **自动生成的**兜底桩设了 -Wno-deprecated-declarations，管不到本手写文件；
// 而本 Agent 不得改 CMakeLists.txt（任务书白名单）。
//
// ⚠️ 注释里**不要**写独占一行的完整签名（`extern "C" ... (...) {`）：
//    tools/forward/gen_forwarders.py 的自动扫描用正则扫 src/libcudart/**，
//    它不区分注释与代码 —— 块注释里的签名会被误判成「已实现的强定义」，
//    于是弱符号兜底桩不再生成，产物里直接**缺这个符号**，框架链接期起不来。
//    本文件全部用 `//` 行注释（行注释不会被那个正则命中）。

#include <cuda_runtime_api.h>

#include "opencuda/opencuda_forward_template.h"

// 设置函数的缓存偏好（cudaFuncCachePreferNone / PreferShared / PreferL1 / PreferEqual）。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaFuncSetCacheConfig(const void* func, cudaFuncCache config) {
  return OPENCUDA_FORWARD_CUDA(cudaFuncSetCacheConfig, func, config);
}

// 关掉 deprecated 告警 —— 作用域仅限下面这一个符号（见文件头说明）。
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

// 设置函数的共享内存 bank 大小（cudaSharedMemBankSizeDefault / FourByte / EightByte）。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaFuncSetSharedMemConfig(const void* func, cudaSharedMemConfig config) {
  return OPENCUDA_FORWARD_CUDA(cudaFuncSetSharedMemConfig, func, config);
}

#pragma GCC diagnostic pop
