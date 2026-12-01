// OpenCuda · libcudart · module · 由 host 符号 / library 取 device 函数句柄（转发实现）
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cudaGetFuncBySymbol            —— 由 host 符号取 device 入口函数句柄（出参）
//   cudaLibraryGetUnifiedFunction  —— 由 library + 符号名取统一函数指针（出参）
//
// 官方声明（cuda_runtime_api.h）：
//
//   extern __host__ cudaError_t CUDARTAPI
//       cudaGetFuncBySymbol(cudaFunction_t *functionPtr, const void *symbolPtr);   // :13757
//
//   extern __host__ cudaError_t CUDARTAPI
//       cudaLibraryGetUnifiedFunction(void **fptr, cudaLibrary_t library,
//                                     const char *symbol);                          // :13453
//
// 两个都是 coverage.csv 里的 **P2 长尾**（resnet50 实测 0 次），
// 但属于 libcudart 的公开 API，必须有导出面。
//
// ── 关于「library」与「symbol」这两个词的歧义 ──────────────────────────────
//
// `cudaLibraryGetUnifiedFunction` 里的 "library" 指的是 **CUDA library**
// （`cudaLibrary_t`，由 cudaLibraryLoadData / cudaLibraryLoadFromFile 创建），
// **不是** Dynamic Shared Object（.so）。官方头文件里 `cudaLibrary_t` 的定义是
// `struct CUlib_st *`（driver_types.h:3261）。
//
// 同名易混的 `cuLibraryGetUnifiedFunction` 属于 **Driver API**，住在
// `libcuda.so.1` —— 那是 Compat 层，**永不替换**（AGENTS.md §5.2 / §7.1），
// **不在本项目范围内**。本文件只处理 Runtime API 侧的 `cudaLibraryGetUnifiedFunction`。
//
// ── 出参必须**原样透传指针** ────────────────────────────────────────────────
//
//   cudaGetFuncBySymbol           → 写 `*functionPtr`
//   cudaLibraryGetUnifiedFunction → 写 `*fptr`
//
// 与 module_func_query.cc 相同的纪律：只把指针送过去，不解引用、不预填、
// 不回读校验。官方在错误路径上**不写**出参（实测出参保持哨兵值）。
//
// 官方实测行为（用于设计测试的判据，不是用来断言的期望值）：
//
//   cudaGetFuncBySymbol(出参=NULL, ...)          → 98 (cudaErrorInvalidDeviceFunction)
//   cudaGetFuncBySymbol(出参合法, symbol=NULL)   → 98，且**不写**出参
//   cudaLibraryGetUnifiedFunction(出参=NULL, ...) → 1  (cudaErrorInvalidValue)
//   cudaLibraryGetUnifiedFunction(出参合法, library=NULL) → 400 (cudaErrorInvalidResourceHandle)
//
// ── M1 的边界：只转发，不重实现 ────────────────────────────────────────────
//
//   * **不做本地参数校验** —— 校验是官方的语义（§6.2「错误码必须透传」）。
//   * **不改写返回值**、**不做参数加工** —— 一律原样透传。
//
// ⚠️ 注释里**不要**写独占一行的完整签名（`extern "C" ... (...) {`）：
//    tools/forward/gen_forwarders.py 的自动扫描用正则扫 src/libcudart/**，
//    它不区分注释与代码 —— 块注释里的签名会被误判成「已实现的强定义」，
//    于是弱符号兜底桩不再生成，产物里直接**缺这个符号**，框架链接期起不来。
//    本文件全部用 `//` 行注释（行注释不会被那个正则命中）。

#include <cuda_runtime_api.h>

#include "opencuda/opencuda_forward_template.h"

// 由 host 符号取 device 入口函数句柄。出参指针原样透传，不解引用。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaGetFuncBySymbol(cudaFunction_t* functionPtr, const void* symbolPtr) {
  return OPENCUDA_FORWARD_CUDA(cudaGetFuncBySymbol, functionPtr, symbolPtr);
}

// 由 CUDA library + 符号名取统一函数指针。出参指针原样透传，不解引用。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t cudaLibraryGetUnifiedFunction(void** fptr, cudaLibrary_t library, const char* symbol) {
  return OPENCUDA_FORWARD_CUDA(cudaLibraryGetUnifiedFunction, fptr, library, symbol);
}
