// OpenCuda · 自写内核 · amin 比较归约（Isamin/Idamin/Icamin/Izamin 四数值域）
//
// 任务：T-cublas-v1-l1-ex-family · SA-0117（类 (iii) 爬坡第八 batch）
//
// ── 语义（官方公开文档 + 头文件 + **值级探针**钉死，2026-12-10 ~/sa0117/probe/）──
//
//   amin = 「首个最小**幅值**元素的 1-based 索引」（= amax 的比较反相）：
//   * 实数（f32/f64）：判据 = fabs(x)（mixsign 探针 {5,-9,3}→3 钉死幅值而非值：
//     |-9|=9 非最小，3 最小 → idx=3；值判据会得 1）；
//   * 复数（c32/c64）：判据 = hypot(re, im) —— **真幅值**，非 re²+im²
//     （cplx_sqovf 探针 {(1.5e19,1.5e19),(2e19,0)}→idx=2 钉死：平方判据两者皆
//     inf → 无 min → tie → 1，幅值判据 2e19 < 2.12e19 → 2；double 同 cplx_sqovf2）；
//   * tie → **首个**（tie {2,5,2}→1 / cplx_tie→1 探针）；
//   * NaN **跳过**（nan_first {nan,2,1}→3 / nan_mid→3 / cplx_nan→2 探针：NaN 比较
//     恒 false → 永不入选）；全 NaN → idx=1（nan_all 探针：无胜者 → 默认首元素，
//     与 amax 先例一致）；
//   * ±0 同幅值 → tie → 首个（zerosign 探针）；inf → 非 min（inf {inf,5}→2 探针）；
//   * 1-based 输出（base {5,2,9}→2；v64 int64 同值 v64 探针）。
//
// ── 确定性（红线 A：禁 atomics；官方逐位确定 → det 探针 4 op × 3 trial 一致）──
//
//   单块（grid=1, block=256）+ 块内条带循环（i = tid, tid+B, …）
//   + **固定二叉树合并**（offset 128/64/…/1，__syncthreads 分隔）：
//   合并规则 = (val 严格小者胜；同值 → idx 小者胜) —— 即 (val, idx) 字典序最小，
//   结合 + 交换 → 树形任意但**固定** → 跨运行逐位一致。
//   线程局部：best 初始 (+inf, 0)；严格 < 更新 → 线程内首个胜；NaN 恒 false 跳过。
//   **结构 = reduce_kernel.cu（SA-0114 amax）的比较反相**（独立新文件 —— 红线 B：
//   既有内核零改动；合并规则 Better → BetterMin，初值 -inf → +inf）。
//
// ── 步长（准入已保证 inc > 0；负步长/退化一律转发 —— 见 cublas_l1_index.cc）────
//
//   探针：负步长官方 idx=0（no-op，与 amax 同）；n≤0 / inc=0 官方 rc=0 idx=0
//   （健康 quirk）→ 全部转发（官方定真相，§9.2.1 纪律）。
//
// ── 复数布局 ─────────────────────────────────────────────────────────────────
//   cuComplex = float2、cuDoubleComplex = double2（re 在 2i、im 在 2i+1）。
//   内核把复数向量当 T*（分量指针）按 2·slot / 2·slot+1 索引。
//
// ── 输出 ─────────────────────────────────────────────────────────────────────
//   *out = best_idx + 1（1-based）。staging 由启动器分配（long long，8B）；
//   v2 int 结果回抄低 4 字节（小端），_v2_64 回抄 8 字节。
//
// ── GLOB+PTX 模式（照 reduce_kernel.cu 先例）────────────────────────────────
//   本文件只有 __global__ 内核，由 CMake 编成 PTX 内嵌进产物；运行时驱动
//   cuModuleLoadData 加载。extern "C" 入口名 = 启动器 amin_launcher.cc 里
//   cuModuleGetFunction 的查找名。

#include <cuda_runtime.h>

namespace opencuda {
namespace kernels {
namespace amin_detail {

// 合并规则：(val, idx) 字典序最小（val 严格小者胜；同值 idx 小者胜 = 首个胜）。
// NaN 不会进入合并（线程局部已挡：NaN 比较恒 false）。
template <typename T>
__device__ __forceinline__ bool BetterMin(T a_val, long long a_idx, T b_val, long long b_idx) {
  if (a_val < b_val) return true;
  if (b_val < a_val) return false;
  return a_idx <= b_idx;  // 同值 → idx 小者（含相等 —— 稳定）。
}

// 实数 amin body：fabs 判据。grid=1（启动器保证）；块内条带 + 固定树合并。
template <typename T>
__device__ __forceinline__ void RealAminBody(const T* x, long long n, long long inc,
                                             long long* out) {
  __shared__ T s_val[256];
  __shared__ long long s_idx[256];
  const long long tid = static_cast<long long>(threadIdx.x);
  const long long bsz = static_cast<long long>(blockDim.x);
  T best = INFINITY;  // +inf：任何有限 |x| 都更小 → 更新；全 NaN → 保持 (inf, 0) → 输出 1。
  long long best_idx = 0;
  for (long long i = tid; i < n; i += bsz) {
    const T v = x[i * inc];
    const T m = (v < T(0)) ? -v : v;  // fabs（精确；NaN 保持 NaN）
    if (m < best) {                   // NaN < x 恒 false → 跳过（探针语义）。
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
      if (BetterMin(s_val[j], s_idx[j], s_val[tid], s_idx[tid])) {
        s_val[tid] = s_val[j];
        s_idx[tid] = s_idx[j];
      }
    }
    __syncthreads();
  }
  if (tid == 0) *out = s_idx[0] + 1;  // 1-based。
}

// 复数 amin body：hypot 判据（真幅值 —— cplx_sqovf 探针钉死非平方）。
template <typename T>
__device__ __forceinline__ T CmplxAminMag(T re, T im);
template <>
__device__ __forceinline__ float CmplxAminMag<float>(float re, float im) {
  return hypotf(re, im);
}
template <>
__device__ __forceinline__ double CmplxAminMag<double>(double re, double im) {
  return hypot(re, im);
}

template <typename T>
__device__ __forceinline__ void CplxAminBody(const T* x, long long n, long long inc,
                                             long long* out) {
  __shared__ T s_val[256];
  __shared__ long long s_idx[256];
  const long long tid = static_cast<long long>(threadIdx.x);
  const long long bsz = static_cast<long long>(blockDim.x);
  T best = INFINITY;
  long long best_idx = 0;
  for (long long i = tid; i < n; i += bsz) {
    const long long slot = i * inc;
    const T m = CmplxAminMag<T>(x[2 * slot], x[2 * slot + 1]);
    if (m < best) {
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
      if (BetterMin(s_val[j], s_idx[j], s_val[tid], s_idx[tid])) {
        s_val[tid] = s_val[j];
        s_idx[tid] = s_idx[j];
      }
    }
    __syncthreads();
  }
  if (tid == 0) *out = s_idx[0] + 1;
}

}  // namespace amin_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（4 个）。名字 = 启动器 cuModuleGetFunction 的查找名。
// 形参顺序 = 启动器 kernelParams 顺序。复数向量用 T*（分量指针）。
// blockDim 由启动器固定为 256（共享数组尺寸 256 配套）。
// ════════════════════════════════════════════════════════════════════════════

using opencuda::kernels::amin_detail::CplxAminBody;
using opencuda::kernels::amin_detail::RealAminBody;

// ── amin · f32（Isamin）──────────────────────────────────────────────────────
extern "C" __global__ void op_amin_f32(const float* x, long long n, long long inc,
                                       long long* out) {
  RealAminBody<float>(x, n, inc, out);
}
// ── amin · f64（Idamin）──────────────────────────────────────────────────────
extern "C" __global__ void op_amin_f64(const double* x, long long n, long long inc,
                                       long long* out) {
  RealAminBody<double>(x, n, inc, out);
}
// ── amin · c32（Icamin；re/im 分量指针）───────────────────────────────────────
extern "C" __global__ void op_amin_c32(const float* x, long long n, long long inc,
                                       long long* out) {
  CplxAminBody<float>(x, n, inc, out);
}
// ── amin · c64（Izamin；re/im 分量指针）───────────────────────────────────────
extern "C" __global__ void op_amin_c64(const double* x, long long n, long long inc,
                                       long long* out) {
  CplxAminBody<double>(x, n, inc, out);
}
