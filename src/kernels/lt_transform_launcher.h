// OpenCuda · 自写内核 · cublasLtMatrixTransform 布局转换核的主机侧启动器接口
//
// 任务：T-cublaslt-matrixtransform · SA-0153
//
// 与 gemm_launcher.h 同一套约定：驱动 API（dlopen libcuda / 当前上下文 /
// 模块按上下文缓存 / cuLaunchKernel / 错误原样返回）。内核本体在
// lt_transform_kernel.cu（PTX 内嵌）。

#ifndef OPENCUDA_KERNELS_LT_TRANSFORM_LAUNCHER_H_
#define OPENCUDA_KERNELS_LT_TRANSFORM_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 「当前没有 CUDA 上下文」的哨兵值（与 kGemmNoContext / kB2NoContext 同款：
// CUresult 全部 ≥ 0，负数无歧义）。上层遇到它应**转发放行**。
constexpr int kLtTransformNoContext = -1;

// 内核标志位（lt_transform_kernel.cu 与启动器共用 —— 值必须逐字一致）。
enum LtTransformFlag {
  kLtTransformFlagTransA = 1,  // op(A) = A_storedᵀ（A 存成 cols×rows）
  kLtTransformFlagTransB = 2,  // op(B) = B_storedᵀ
  kLtTransformFlagRowA = 4,    // A 行主序（否则列主序）
  kLtTransformFlagRowB = 8,    // B 行主序
  kLtTransformFlagRowC = 16,   // C 行主序
};

// 一个 fp32 布局转换问题的完整描述（C = alpha·op(A) + beta·op(B)）。
//
// 约定（与 SA-0153 探针钉死的官方语义一致，sem.log 64 组合全 bitwise）：
//   * 逻辑形状 = rows × cols（= Cdesc 的 rows/cols，与内存序无关）；
//   * trans_a == false → A 存成 rows×cols；true → A 存成 cols×rows；
//   * lda / ldb / ldc 是**存储矩阵**的 leading dimension（元素数）：
//     ROW → 下标 = 行*ld + 列；COL → 下标 = 列*ld + 行；
//   * alpha/beta 是**主机侧** float（准入面只放行 POINTER_MODE_HOST ——
//     启动器不解引用设备指针）。
struct LtTransformProblem {
  const void* a = nullptr;
  const void* b = nullptr;
  void* c = nullptr;
  int rows = 0;
  int cols = 0;
  int64_t lda = 0;
  int64_t ldb = 0;
  int64_t ldc = 0;
  bool trans_a = false;
  bool trans_b = false;
  bool row_major_a = false;
  bool row_major_b = false;
  bool row_major_c = false;
  float alpha = 1.0f;
  float beta = 0.0f;
  void* stream = nullptr;  // cudaStream_t（不透明指针）；nullptr = 默认流
};

// 启动一次 fp32 布局转换。
//
// 返回值：
//   0                 → 成功（内核已入队；**没有**同步 —— 与官方同为异步）；
//   kLtTransformNoContext → 当前没有 CUDA 上下文（上层应转发放行）；
//   其他非 0          → CUresult（驱动错误码，原样透传给上层，绝不吞掉）。
int LaunchLtTransformFp32(const LtTransformProblem& problem);

// 本进程内「本地路径实际启动过多少次内核」的计数（观测钩子，路径判据 ——
// SA-0151 坑①：bitwise 一致先疑同一路径，钩子计数才是路径判据）。
uint64_t LtTransformFp32LaunchCount();

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_LT_TRANSFORM_LAUNCHER_H_
