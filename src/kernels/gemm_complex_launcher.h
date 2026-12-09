// OpenCuda · 自写内核 · 复数 GEMM（4m）的主机侧启动器接口（SA-0115 层 ③）
//
// 任务：T-cublas-typed-gemm-family · SA-0115
//
// 逐字同构于 gemm_launcher.h（fp32）/ gemm_fp64_launcher.h（fp64）的复数实例化：
// Problem 字段 / 返回值语义（0 / kGemmNoContext / CUresult）/ 按上下文缓存模块 /
// dlopen("libcuda.so.1") 构建期不链接。**差异 = alpha/beta 是复数**
// （cuComplex / cuDoubleComplex —— CUDA 13 cublas_api.h 实证 Cgemm_v2/Zgemm_v2
// 的 alpha/beta 是复数指针）。
//
// ⚠ 本启动器**不导出**任何 opencuda_* 文件作用域钩子（会被编进三个产物；
//   钩子统一由 src/libcudart/cublas/ 的实现文件导出）。观测计数走 namespaced
//   函数 GemmCplx32LaunchCount() / GemmZcplx64LaunchCount()。

#ifndef OPENCUDA_KERNELS_GEMM_COMPLEX_LAUNCHER_H_
#define OPENCUDA_KERNELS_GEMM_COMPLEX_LAUNCHER_H_

#include <cstdint>

#include <cuComplex.h>  // cuComplex / cuDoubleComplex

#include "kernels/gemm_launcher.h"  // kGemmNoContext / kGemmFlag*（共享同一定义）

namespace opencuda {
namespace kernels {

// 一个 C 族 4m 复数 GEMM 问题的完整描述（cuComplex 分量；alpha/beta 复数）。
struct GemmCplx32Problem {
  const void* a = nullptr;
  const void* b = nullptr;
  const void* c = nullptr;
  void* d = nullptr;
  int m = 0;
  int n = 0;
  int k = 0;
  int lda = 0;
  int ldb = 0;
  int ldc = 0;
  int ldd = 0;
  bool trans_a = false;
  bool trans_b = false;
  bool row_major_a = false;
  bool row_major_b = false;
  bool row_major_c = false;
  bool row_major_d = false;
  cuComplex alpha{0.0f, 0.0f};
  cuComplex beta{0.0f, 0.0f};
  void* stream = nullptr;
};

// 启动一次 C 族 4m 复数 GEMM。返回值语义同 LaunchGemmFp32。
int LaunchGemmCplx32(const GemmCplx32Problem& problem);
uint64_t GemmCplx32LaunchCount();

// 一个 Z 族 4m 复数 GEMM 问题的完整描述（cuDoubleComplex 分量；alpha/beta 复数）。
struct GemmZcplx64Problem {
  const void* a = nullptr;
  const void* b = nullptr;
  const void* c = nullptr;
  void* d = nullptr;
  int m = 0;
  int n = 0;
  int k = 0;
  int lda = 0;
  int ldb = 0;
  int ldc = 0;
  int ldd = 0;
  bool trans_a = false;
  bool trans_b = false;
  bool row_major_a = false;
  bool row_major_b = false;
  bool row_major_c = false;
  bool row_major_d = false;
  cuDoubleComplex alpha{0.0, 0.0};
  cuDoubleComplex beta{0.0, 0.0};
  void* stream = nullptr;
};

// 启动一次 Z 族 4m 复数 GEMM。返回值语义同 LaunchGemmFp32。
int LaunchGemmZcplx64(const GemmZcplx64Problem& problem);
uint64_t GemmZcplx64LaunchCount();

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_GEMM_COMPLEX_LAUNCHER_H_