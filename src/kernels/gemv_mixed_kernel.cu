// OpenCuda · 自写内核 · 混合精度 GEMV（fp32 累加；A/x ∈ {fp16, bf16}，y ∈ {fp16, bf16, fp32}）
//
// 任务：T-cublas-mixed-gemv-family · SA-0119（类 (iii) 爬坡第十 batch）
//
// ── 语义（SA-0119 探针钉死，~/sa0119/probe/，2026-12-10）───────────────────────
//
//   y := alpha·op(A)·x + beta·y（列主序；A 是 m×n，lda ≥ m **两种 trans 都一样**）：
//     trans N → y[i] = alpha·Σ_p A(i,p)·x[p] + beta·y[i]，i∈[0,m)（y 长 m，x 长 n）
//     trans T → y[j] = alpha·Σ_p A(p,j)·x[p] + beta·y[j]，j∈[0,n)（y 长 n，x 长 m）
//     A 存储下标：trans N → A[i + p*lda]；trans T → A[j*lda + p]（列主序）。
//
//   **累加 = fp32**（探针三参考对照：官方输出最接近 double/fp32 累加参考、远离
//   half-acc 模拟 —— HSH relerr(got,refD)=2.4e-4=half 输出量化地板 / HSS=6.7e-8）。
//   **alpha/beta 短状态机 = gemv 约定**（探针 sm_* 全矩阵钉死，**与 SA-0118 gemv
//   相同、与 hpmv 不同**）：
//     alpha==0 → 不读 A/x；beta==0 → 不读 y；
//     alpha==0∧beta==0 → y:=0（**无 NaN 传播** —— sm_HSH_a0b0_anan 实证 got=0）；
//     alpha==0∧beta≠0 → y=beta·y（读 y）；alpha≠0∧beta==0 → y=alpha·acc（不读 y）；
//     alpha≠0∧beta≠0 → 全读全写。
//   输出舍入：y=fp16 → __float2half（RN）；y=bf16 → __float2bfloat16_rn；y=fp32 → 恒等。
//
// ── 为什么新内核（复用复核结论，任务书 §二「你判」）──────────────────────────────
//
//   gemm_half_kernel.cu 的 gemv_row/col 入口（SA-0096）**C/D 必须同类型 T**
//   （half/bf16）—— 服务 HSH/TST（y=half/bf16）可行，但 **HSS/TSS 的 y 是 fp32，
//   gemm_half 表达不了**（启动器 LaunchGemmHalf/Bf16 的 C/D 元素类型由启动函数
//   钉死为 T）。HSS/TSS 强制新内核 → 四模式统一用一个新内核（单一准入/发射路径、
//   状态机自持可逐位对照探针、单一测试面）。性能非目标（§3.3）：block-per-output
//   + 固定树归约（确定性 → 跨运行自洽），trans=N 的 A 跨步访问不追合并（observed=0）。
//
// ── 并行与确定性 ──────────────────────────────────────────────────────────────
//
//   一个 block 一个输出（grid = len），256 线程切归约维 p；fp32 部分和 → 固定树
//   归约（warp shuffle → 8 路跨 warp）→ 顺序固定 → 同一输入永远同一结果。
//   C 与 D 同指针 in-place（每输出恰一个线程写 → 别名安全）。
//
// ── 形参顺序 = 启动器 gemv_mixed_launcher.cc 的 kernel_params 顺序（逐字一致）──
//   extern "C" 必须（否则 PTX 里是 mangled 名，cuModuleGetFunction 按 C 名找不到）。

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace opencuda {
namespace kernels {
namespace gemv_mixed_detail {

// 与启动器一致（gemv_mixed_launcher.cc 的 kGemvMixedBlockThreads）。
constexpr int kGemvMixedBlockThreads = 256;
constexpr int kGemvMixedWarps = kGemvMixedBlockThreads / 32;

// 256 线程块归约（fp32 求和）：warp shuffle 树 → 8 个 warp 部分和 → 首 warp 再树
// 归约。**顺序固定** → 确定性（与 gemm_half_kernel.cu 的 BlockReduceSum256 同源）。
__device__ __forceinline__ float GemvMixedBlockReduce(float value, float* scratch) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    scratch[warp] = value;
  }
  __syncthreads();
  if (warp == 0) {
    float partial = (lane < kGemvMixedWarps) ? scratch[lane] : 0.0f;
#pragma unroll
    for (int offset = kGemvMixedWarps / 2; offset > 0; offset >>= 1) {
      partial += __shfl_down_sync(0xffffffffu, partial, offset);
    }
    if (lane == 0) {
      scratch[0] = partial;
    }
  }
  __syncthreads();
  return scratch[0];
}

// T → float 精确解码（无损）。
template <typename T>
__device__ __forceinline__ float GemvMixedDecode(T value);
template <>
__device__ __forceinline__ float GemvMixedDecode<__half>(__half value) {
  return __half2float(value);
}
template <>
__device__ __forceinline__ float GemvMixedDecode<__nv_bfloat16>(__nv_bfloat16 value) {
  return __bfloat162float(value);
}
template <>
__device__ __forceinline__ float GemvMixedDecode<float>(float value) {
  return value;
}

// float → T（输出舍入：half/bf16 round-to-nearest-even；float 恒等）。
template <typename T>
__device__ __forceinline__ T GemvMixedEncode(float value);
template <>
__device__ __forceinline__ __half GemvMixedEncode<__half>(float value) {
  return __float2half(value);  // RN
}
template <>
__device__ __forceinline__ __nv_bfloat16 GemvMixedEncode<__nv_bfloat16>(float value) {
  return __float2bfloat16_rn(value);
}
template <>
__device__ __forceinline__ float GemvMixedEncode<float>(float value) {
  return value;
}

// ── 内核主体（模板：AType = A/x 元素类型；YType = y 元素类型）──────────────────
//
// block-per-output：blockIdx.x = 输出下标 i（[0, len)）；256 线程切归约维 p（[0, k)）。
// trans：0 = N（A[i + p*lda]）；1 = T（A[i*lda + p]）。incx/incy 恒 1（准入保证）。
// 状态机（gemv 约定）：alpha==0 不读 A/x；beta==0 不读 y；a0b0 → y:=0。
template <typename AType, typename YType>
__device__ __forceinline__ void GemvMixedBody(const AType* a, const AType* x, YType* y, int len,
                                              int k, int lda, int trans, float alpha, float beta) {
  const int i = static_cast<int>(blockIdx.x);
  if (i >= len) {
    return;
  }
  const int tid = threadIdx.x;

  // 归约维 p 的部分和（alpha==0 → 不读 A/x —— BLAS 约定；alpha 是内核参数 → 全网格
  // 一致 → 无发散）。A 下标：trans N → i + p*lda；trans T → i*lda + p（列主序）。
  float acc = 0.0f;
  if (alpha != 0.0f) {
    if (trans == 0) {
      for (int p = tid; p < k; p += kGemvMixedBlockThreads) {
        acc += GemvMixedDecode<AType>(a[i + p * lda]) * GemvMixedDecode<AType>(x[p]);
      }
    } else {
      for (int p = tid; p < k; p += kGemvMixedBlockThreads) {
        acc += GemvMixedDecode<AType>(a[i * lda + p]) * GemvMixedDecode<AType>(x[p]);
      }
    }
  }

  __shared__ float scratch[kGemvMixedWarps];
  const float total = GemvMixedBlockReduce(acc, scratch);

  // epilogue（仅 tid==0 写 y[i]）：状态机逐组合（gemv 约定，探针钉死）。
  if (tid == 0) {
    float value;
    if (alpha != 0.0f) {
      value = alpha * total;
      if (beta != 0.0f) {
        // beta == 0 时**不读** y（y 里可能有 NaN/Inf，官方也不读）。
        value += beta * GemvMixedDecode<YType>(y[i]);
      }
    } else if (beta != 0.0f) {
      value = beta * GemvMixedDecode<YType>(y[i]);
    } else {
      value = 0.0f;  // alpha==0∧beta==0 → y:=0（A/x/y 全不读，无 NaN 传播）。
    }
    y[i] = GemvMixedEncode<YType>(value);
  }
}

}  // namespace gemv_mixed_detail
}  // namespace kernels
}  // namespace opencuda

// ── 四个 extern "C" 入口（AType × YType 组合）────────────────────────────────
//
// 形参顺序与启动器 gemv_mixed_launcher.cc 的 kernel_params 逐字一致：
//   (a, x, y, len, k, lda, trans, alpha, beta)。blockDim = 256。

extern "C" __global__ __launch_bounds__(256) void
gemv_mixed_f16_f16(const __half* a, const __half* x, __half* y, int len, int k, int lda, int trans,
                   float alpha, float beta) {
  opencuda::kernels::gemv_mixed_detail::GemvMixedBody<__half, __half>(a, x, y, len, k, lda, trans,
                                                                      alpha, beta);
}

extern "C" __global__ __launch_bounds__(256) void
gemv_mixed_f16_f32(const __half* a, const __half* x, float* y, int len, int k, int lda, int trans,
                   float alpha, float beta) {
  opencuda::kernels::gemv_mixed_detail::GemvMixedBody<__half, float>(a, x, y, len, k, lda, trans,
                                                                     alpha, beta);
}

extern "C" __global__ __launch_bounds__(256) void
gemv_mixed_bf16_bf16(const __nv_bfloat16* a, const __nv_bfloat16* x, __nv_bfloat16* y, int len,
                     int k, int lda, int trans, float alpha, float beta) {
  opencuda::kernels::gemv_mixed_detail::GemvMixedBody<__nv_bfloat16, __nv_bfloat16>(
      a, x, y, len, k, lda, trans, alpha, beta);
}

extern "C" __global__ __launch_bounds__(256) void
gemv_mixed_bf16_f32(const __nv_bfloat16* a, const __nv_bfloat16* x, float* y, int len, int k,
                    int lda, int trans, float alpha, float beta) {
  opencuda::kernels::gemv_mixed_detail::GemvMixedBody<__nv_bfloat16, float>(
      a, x, y, len, k, lda, trans, alpha, beta);
}