// OpenCuda · 自写内核 · fp16/bf16 GEMM 的**主机侧启动器**接口
//
// 任务：T-kernel-fp16-bf16-gemm · SA-0094
//
// ── 与 fp32 启动器（gemm_launcher.h）的关系 ─────────────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异只有：
//
//   1. 元素类型是 fp16（__half）或 bf16（__nv_bfloat16），**累加是 fp32**
//      （对齐 cublas 的 computeType=CUBLAS_COMPUTE_32F 路径 —— PyTorch 的
//      fp16/bf16 linear 就是这么发的，SA-0093 §7 实测）；
//   2. 多一个 **bias 出参**（CUBLASLT_EPILOGUE_BIAS 语义：
//      D(i,j) = alpha*op(A)op(B)(i,j) + beta*C(i,j) + bias(i)，
//      bias 按 D 的**逻辑行** i 广播 —— 语义以官方差分为准，见 SA-0094 报告）；
//   3. tensor core（WMMA）加速 —— fp32 内核刻意不用 tensor core 是因为
//      TF32 尾数不够；fp16/bf16 的 WMMA 累加就是 fp32，**没有**那个问题。
//
// ⚠️ 本批**不接路由**（准入判据 23 条一字未动，接线 = SA-0095）——
//    内核「造而不用」是设计内的。调用方只有：单元测试 + 差分探针。
//
// ── 标志位 ─────────────────────────────────────────────────────────────────
//
// 基础标志（TransA/TransB/RowMajor*）复用 gemm_launcher.h 的 GemmFlag
// （数值逐字一致 —— 内核与启动器两个翻译单元必须同一份定义）；
// 这里只**新增** bias 标志。

#ifndef OPENCUDA_KERNELS_GEMM_HALF_LAUNCHER_H_
#define OPENCUDA_KERNELS_GEMM_HALF_LAUNCHER_H_

#include <cstdint>

#include "kernels/gemm_launcher.h"

namespace opencuda {
namespace kernels {

// bias epilogue 标志（叠加在 GemmFlag 之上；数值不得与 GemmFlag 冲突）。
enum GemmHalfFlag {
  kGemmHalfFlagBias = 1 << 6,  // bias 非空：D += bias（按逻辑行广播）
};

// 一个 fp16/bf16 GEMM 问题的完整描述（字段语义与 GemmProblem 逐字一致，
// 另加 bias）。A/B/C/D 的元素类型由启动函数决定：
//   LaunchGemmHalf → __half（fp16）；LaunchGemmBf16 → __nv_bfloat16（bf16）。
struct GemmHalfProblem {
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
  float alpha = 1.0f;
  float beta = 0.0f;
  const void* bias = nullptr;  // 长度 ≥ m 的**输出类型**向量；nullptr = 无 bias
  void* stream = nullptr;      // cudaStream_t（不透明指针）；nullptr = 默认流
};

// 启动一次 fp16 GEMM（fp32 累加）。
// 返回值语义与 LaunchGemmFp32 一致：0 = 成功；kGemmNoContext = 无当前上下文
// （上层应转发放行）；其他 = CUresult 原样透传。
int LaunchGemmHalf(const GemmHalfProblem& problem);

// 启动一次 bf16 GEMM（fp32 累加）。返回值语义同上。
int LaunchGemmBf16(const GemmHalfProblem& problem);

// 观测钩子：本地路径实际启动过多少次（fp16 / bf16 分开计）。
uint64_t GemmHalfLaunchCount();
uint64_t GemmBf16LaunchCount();

// SA-0096：GEMV 专用路径（m==1 或 n==1）的启动计数（fp16 + bf16 合计）。
// m>1 且 n>1 的形状仍走 WMMA 路径（不计入本计数）。
uint64_t GemmHalfGemvCount();

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_GEMM_HALF_LAUNCHER_H_
