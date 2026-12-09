// OpenCuda · 自写内核 · fp64 GEMM 的**主机侧启动器**接口（SA-0115 层 ②）
//
// 任务：T-cublas-typed-gemm-family · SA-0115
//
// ── 与 gemm_launcher.h（fp32）的关系 ─────────────────────────────────────────
//
// 逐字同构的 double 实例化：GemmFp64Problem 字段 / LaunchGemmFp64 返回值语义
// （0 = 成功入队 · kGemmNoContext = 无上下文 → 上层转发放行 · 其他 = CUresult
// 原样）/ 按上下文缓存模块 / dlopen("libcuda.so.1") 构建期不链接 —— 全部与
// gemm_launcher.h 一致。**唯一差异 = alpha/beta 是 double**。
//
// ⚠ 本启动器**不导出**任何 opencuda_* 文件作用域钩子（它会被编进 cublas /
//   cublasLt / cudnn 三个产物；钩子统一由 src/libcudart/cublas/ 的实现文件导出
//   —— 避免「导出符号集两两交集」体检判 FAIL，见 CMakeLists 的注释）。
//   观测计数走 namespaced 函数 GemmFp64LaunchCount()。

#ifndef OPENCUDA_KERNELS_GEMM_FP64_LAUNCHER_H_
#define OPENCUDA_KERNELS_GEMM_FP64_LAUNCHER_H_

#include <cstdint>

#include "kernels/gemm_launcher.h"  // kGemmNoContext / kGemmFlag*（共享同一定义）

namespace opencuda {
namespace kernels {

// 一个 fp64 GEMM 问题的完整描述（与 GemmProblem 同构，alpha/beta 为 double）。
struct GemmFp64Problem {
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
  double alpha = 1.0;
  double beta = 0.0;
  void* stream = nullptr;  // cudaStream_t（不透明指针）；nullptr = 默认流
};

// 启动一次 fp64 GEMM。
//
// 返回值（与 LaunchGemmFp32 逐字一致）：
//   0              → 成功（内核已入队；**没有**同步 —— 与官方同为异步）；
//   kGemmNoContext → 当前没有 CUDA 上下文（上层应转发放行）；
//   其他非 0       → CUresult（驱动错误码，原样透传给上层，绝不吞掉）。
int LaunchGemmFp64(const GemmFp64Problem& problem);

// 本进程内「fp64 本地路径实际启动过多少次内核」的计数（观测钩子）。
uint64_t GemmFp64LaunchCount();

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_GEMM_FP64_LAUNCHER_H_