// OpenCuda · 自写内核 · amax 比较归约（Isamax/Idamax/Icamax/Izamax 四数值域）
//
// 任务：T-cublas-dot-nrm2-amax-family · SA-0114（类 (iii) 爬坡第五 batch）
//
// ── 语义（官方公开文档 + 头文件 + **值级探针**钉死，2026-12-09 ~/sa0114/probe/）──
//
//   amax = 「首个最大**幅值**元素的 1-based 索引」：
//   * 实数（f32/f64）：判据 = fabs(x)（mixsign 探针：{-9,5,3}→idx=1 钉死幅值而非值）；
//   * 复数（c32/c64）：判据 = hypot(re, im) —— **真幅值**，非 re²+im²（cplx_sqovf
//     探针：{(2e19,0),(1.5e19,1.5e19)}→idx=2 钉死：平方判据两者皆 inf → tie → 1，
//     幅值判据 2.12e19 > 2e19 → 2）；
//   * tie → **首个**（tie_first/tie_all/tie_neg/cplx_tie 探针）；
//   * NaN **跳过**（nan_first {nan,1,2}→3 / nan_mid→3 / cplx_nan→2 探针：NaN 比较
//     恒 false → 永不入选）；全 NaN → idx=1（nan_all 探针：无胜者 → 默认首元素）；
//   * ±0 同幅值 → tie → 首个（zerosign 探针）；inf → 首个（inf 探针）；
//   * 1-based 输出（base 探针 {5,9,3}→2；v64 int64 同值）。
//
// ── 确定性（红线 A：禁 atomics；官方逐位确定 → 官方必非 atomics 形态）──────────
//
//   单块（grid=1, block=kReduceBlockThreads=256）+ 块内条带循环（i = tid, tid+B, …）
//   + **固定二叉树合并**（offset 128/64/…/1，__syncthreads 分隔）：
//   合并规则 = (val 严格大者胜；同值 → idx 小者胜) —— 即 (val, -idx) 字典序最大，
//   结合 + 交换 → 树形任意但**固定** → 跨运行逐位一致（任务书红线 A#3 自检内置）。
//   线程局部：best 初始 (-inf, 0)；严格 > 更新 → 线程内首个胜；NaN 恒 false 跳过。
//
// ── 步长（准入已保证 inc > 0；负步长/quirk 一律转发 —— 见 cublas_reduce.cc）──────
//
//   槽位 = i·inc（inc>0 直接乘；跨度溢出准入已拦 → 内核内无 UB）。
//
// ── 复数布局 ─────────────────────────────────────────────────────────────────
//   cuComplex = float2、cuDoubleComplex = double2（re 在 2i、im 在 2i+1）。
//   内核把复数向量当 T*（分量指针）按 2·slot / 2·slot+1 索引。
//
// ── 输出 ─────────────────────────────────────────────────────────────────────
//   *out = best_idx + 1（1-based）。staging 由启动器分配（long long，8B）；
//   v2 int 结果回抄低 4 字节（小端），_v2_64 回抄 8 字节。
//
// ── GLOB+PTX 模式（照 rot_kernel.cu 先例）────────────────────────────────────
//   本文件只有 __global__ 内核，由 CMake 编成 PTX 内嵌进产物；运行时驱动
//   cuModuleLoadData 加载。extern "C" 入口名 = 启动器 reduce_launcher.cc 里
//   cuModuleGetFunction 的查找名。

#include <cuda_runtime.h>

namespace opencuda {
namespace kernels {
namespace reduce_detail {

// 合并规则：(val, -idx) 字典序最大（val 严格大者胜；同值 idx 小者胜）。
// NaN 不会进入合并（线程局部已挡：NaN 比较恒 false）。
template <typename T>
__device__ __forceinline__ bool Better(T a_val, long long a_idx, T b_val, long long b_idx) {
  if (a_val > b_val) return true;
  if (b_val > a_val) return false;
  return a_idx <= b_idx;  // 同值 → idx 小者（含相等 —— 稳定）。
}

// 实数 amax body：fabs 判据。grid=1（启动器保证）；块内条带 + 固定树合并。
template <typename T>
__device__ __forceinline__ void RealAmaxBody(const T* x, long long n, long long inc,
                                             long long* out) {
  __shared__ T s_val[256];
  __shared__ long long s_idx[256];
  const long long tid = static_cast<long long>(threadIdx.x);
  const long long bsz = static_cast<long long>(blockDim.x);
  T best = -INFINITY;
  long long best_idx = 0;
  for (long long i = tid; i < n; i += bsz) {
    const T v = x[i * inc];
    const T m = (v < T(0)) ? -v : v;  // fabs（精确；NaN 保持 NaN）
    if (m > best) {
      best = m;
      best_idx = i;
    }
  }
  s_val[tid] = best;
  s_idx[tid] = best_idx;
  __syncthreads();
  for (long long off = bsz / 2; off >= 1; off /= 2) {
    if (tid < off) {
      const long long j = tid + off;
      if (Better(s_val[j], s_idx[j], s_val[tid], s_idx[tid])) {
        s_val[tid] = s_val[j];
        s_idx[tid] = s_idx[j];
      }
    }
    __syncthreads();
  }
  if (tid == 0) *out = s_idx[0] + 1;  // 1-based。
}

// 复数 amax body：hypot 判据（真幅值 —— cplx_sqovf 探针钉死非平方）。
template <typename T>
__device__ __forceinline__ T CmplxAmaxMag(T re, T im);
template <>
__device__ __forceinline__ float CmplxAmaxMag<float>(float re, float im) {
  return hypotf(re, im);
}
template <>
__device__ __forceinline__ double CmplxAmaxMag<double>(double re, double im) {
  return hypot(re, im);
}

template <typename T>
__device__ __forceinline__ void CplxAmaxBody(const T* x, long long n, long long inc,
                                             long long* out) {
  __shared__ T s_val[256];
  __shared__ long long s_idx[256];
  const long long tid = static_cast<long long>(threadIdx.x);
  const long long bsz = static_cast<long long>(blockDim.x);
  T best = -INFINITY;
  long long best_idx = 0;
  for (long long i = tid; i < n; i += bsz) {
    const long long slot = i * inc;
    const T m = CmplxAmaxMag<T>(x[2 * slot], x[2 * slot + 1]);
    if (m > best) {
      best = m;
      best_idx = i;
    }
  }
  s_val[tid] = best;
  s_idx[tid] = best_idx;
  __syncthreads();
  for (long long off = bsz / 2; off >= 1; off /= 2) {
    if (tid < off) {
      const long long j = tid + off;
      if (Better(s_val[j], s_idx[j], s_val[tid], s_idx[tid])) {
        s_val[tid] = s_val[j];
        s_idx[tid] = s_idx[j];
      }
    }
    __syncthreads();
  }
  if (tid == 0) *out = s_idx[0] + 1;
}

}  // namespace reduce_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（4 个）。名字 = 启动器 cuModuleGetFunction 的查找名。
// 形参顺序 = 启动器 kernelParams 顺序。复数向量用 T*（分量指针）。
// blockDim 由启动器固定为 256（共享数组尺寸 256 配套）。
// ════════════════════════════════════════════════════════════════════════════

using opencuda::kernels::reduce_detail::CplxAmaxBody;
using opencuda::kernels::reduce_detail::RealAmaxBody;

// ── amax · f32（Isamax）───────────────────────────────────────────────────────
extern "C" __global__ void op_amax_f32(const float* x, long long n, long long inc,
                                       long long* out) {
  RealAmaxBody<float>(x, n, inc, out);
}
// ── amax · f64（Idamax）───────────────────────────────────────────────────────
extern "C" __global__ void op_amax_f64(const double* x, long long n, long long inc,
                                       long long* out) {
  RealAmaxBody<double>(x, n, inc, out);
}
// ── amax · c32（Icamax；re/im 分量指针）───────────────────────────────────────
extern "C" __global__ void op_amax_c32(const float* x, long long n, long long inc,
                                       long long* out) {
  CplxAmaxBody<float>(x, n, inc, out);
}
// ── amax · c64（Izamax；re/im 分量指针）───────────────────────────────────────
extern "C" __global__ void op_amax_c64(const double* x, long long n, long long inc,
                                       long long* out) {
  CplxAmaxBody<double>(x, n, inc, out);
}