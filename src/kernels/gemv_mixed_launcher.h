// OpenCuda · 自写内核 · 混合精度 GEMV 的**主机侧启动器**接口（SA-0119）
//
// 任务：T-cublas-mixed-gemv-family · SA-0119（类 (iii) 爬坡第十 batch）
//
// ── 与 gemm_half_launcher.h 的关系 ───────────────────────────────────────────
//
// 机制**完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块），差异只有：
//
//   1. **A/x 与 y 的元素类型解耦**：gemm_half 的 C/D 必须同类型 T（half/bf16），
//      表达不了 HSS/TSS（y=fp32）；本启动器 A/x ∈ {fp16, bf16}、y ∈ {fp16, bf16,
//      fp32}，四种组合各一个内核入口（GemvMixedKind）。
//   2. **无 bias**（gemv 没有 bias epilogue）。
//   3. 累加恒 fp32（探针钉死：官方混合精度 gemv = fp32 累加）。
//
// 调用方：cublas 混合精度 gemv 族（cublas_mgemv_family.cc）+ 单元测试。
//
// ── 标志/形状约定（与 cublas 经典 gemv 一致，探针钉死）─────────────────────────
//
//   y := alpha·op(A)·x + beta·y（列主序；A 是 m×n，lda ≥ m 两种 trans 都一样）：
//     trans N → len=m（y 长）/ k=n（归约长 = x 长）/ trans=false
//     trans T → len=n / k=m / trans=true
//   A 存储下标：trans N → A[i + p*lda]；trans T → A[i*lda + p]（内核内算）。
//   incx/incy 恒 1（准入保证；内核不表达步长）。

#ifndef OPENCUDA_KERNELS_GEMV_MIXED_LAUNCHER_H_
#define OPENCUDA_KERNELS_GEMV_MIXED_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 内核选择（AType × YType 组合；与 gemv_mixed_kernel.cu 的四个 extern "C" 入口对应）。
enum class GemvMixedKind {
  kF16F16 = 0,   // HSH：A/x = fp16，y = fp16
  kF16F32,       // HSS：A/x = fp16，y = fp32
  kBf16Bf16,     // TST：A/x = bf16，y = bf16
  kBf16F32,      // TSS：A/x = bf16，y = fp32
};

// 一次混合精度 GEMV 的完整描述（列主序；C 与 D 同指针 in-place —— y 既读既写）。
struct GemvMixedProblem {
  const void* a = nullptr;   // A（m×n 列主序，lda ≥ m；元素类型随 Kind）
  const void* x = nullptr;   // x（长 k；元素类型随 Kind 的 AType）
  void* y = nullptr;         // y（长 len；in-place：既读既写；元素类型随 Kind 的 YType）
  int len = 0;               // 输出长度（trans N → m；trans T → n）
  int k = 0;                 // 归约长度 = x 长度（trans N → n；trans T → m）
  int lda = 0;               // A 列主序 leading dimension（≥ m）
  bool trans = false;        // false = N；true = T
  float alpha = 1.0f;        // HOST 标量（准入已确认指针模式 == HOST）
  float beta = 0.0f;
  void* stream = nullptr;    // cudaStream_t（不透明指针）；nullptr = 默认流
};

// 启动一次混合精度 GEMV（fp32 累加）。
// 返回值语义与 LaunchGemmHalf 一致：0 = 成功；kGemmNoContext = 无当前上下文
// （上层应转发放行）；其他 = CUresult 原样透传。
int LaunchGemvMixed(GemvMixedKind kind, const GemvMixedProblem& problem);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_GEMV_MIXED_LAUNCHER_H_