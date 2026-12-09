// OpenCuda · 自写内核 · 元素级 axpy / scal（fp32 / fp64 / cfp32 / cfp64 四数值域）
//
// 任务：T-cublas-axpy-scal-family · SA-0112（类 (iii) 首批真内核）
//
// ── 语义（官方公开文档 + 头文件 + **值级探针**三重锚定，全部逐位钉死）──────────
//
//   axpy: y[i] := alpha * x[i] + y[i]
//   scal: x[i] := alpha * x[i]
//
// 算术结构（~/sa0112/probe/ 值级探针 1920/1920 逐位实证；FMA=单舍入 __fma*_rn）：
//   实数 axpy（S/D）  ：y = FmaRn(alpha, x, y)
//   复数 axpy（C/Z）  ：实 = FmaRn(-ai, xi, FmaRn(ar, xr, yr))
//                      虚 = FmaRn(ai, xr, FmaRn(ar, xi, yi))   （= cuCfma + FMA 收缩）
//   实数 scal（S/D）  ：x = MulRn(alpha, x)                     （单乘）
//   复数 scal（C/Z）  ：实 = FmaRn(ar, xr, -MulRn(ai, xi))
//                      虚 = FmaRn(ar, xi, MulRn(ai, xr))        （= cuCmull + 首项 FMA）
//   实 alpha × 复数（Csscal/Zdscal）：re' = MulRn(alpha, re)、im' = MulRn(alpha, im)
//
// alpha == 0 的**不对称**行为（探针实证，关键）：
//   axpy：alpha==0 → **短路**（y 不变、**不读 x**；x=NaN 也不传播）—— BLAS 约定。
//   scal：alpha==0 → **不短路**（恒算 0*x；x=NaN → 结果 NaN）。
//
// 步长（红线 E：内核内索引，绝不 O(n) 驱动调用）—— 官方约定（SA-0111 doctrine 复核适用）：
//   inc > 0 → 元素 i 在槽位 i·inc；inc < 0 → 槽位 (n-1-i)·|inc|（跨度内反向、无负偏移）。
//
// ── alpha 的两种投递（指针模式，探针 axpysem 实证）────────────────────────────
//   官方 alpha 跟随 handle 指针模式：HOST（默认）→ alpha 主机指针；DEVICE → alpha 设备指针。
//   本内核提供两种 wrapper（共享同一 device body）：
//     *_va：alpha **按值**进内核参数（HOST 模式读主机 alpha 后按值传入 / v1 legacy 传值）。
//     *_da：alpha 是**设备指针**，内核内 *alpha 读值（DEVICE 模式）。
//   算术与投递方式无关（探针 cfg1/cfg2 同结果）。
//
// ── 复数布局 ─────────────────────────────────────────────────────────────────
//   cuComplex = float2、cuDoubleComplex = double2（re 在 2i、im 在 2i+1）。
//   内核把复数向量当 T*（分量指针）按 2i / 2i+1 索引；复数 alpha 按值用 float2/double2。
//
// ── GLOB+PTX 模式（照 gemm_half_kernel.cu 先例）──────────────────────────────
//   本文件只有 __global__ 内核，由 CMake 编成 PTX 内嵌进产物；运行时驱动 cuModuleLoadData
//   加载。extern "C" 入口名 = 启动器 axpy_scal_launcher.cc 里 cuModuleGetFunction 的查找名。

#include <cuda_runtime.h>

namespace opencuda {
namespace kernels {
namespace axpy_scal_detail {

// ── 单舍入 FMA / MUL（float→__fmaf_rn/__fmul_rn；double→__fma_rn/__dmul_rn）──
// 显式 _rn 内建 → 编译器绝不把 mul+add 再收缩或改写（结构即探针钉死的结构）。
template <typename T>
__device__ __forceinline__ T FmaRn(T a, T b, T c);
template <>
__device__ __forceinline__ float FmaRn<float>(float a, float b, float c) {
  return __fmaf_rn(a, b, c);
}
template <>
__device__ __forceinline__ double FmaRn<double>(double a, double b, double c) {
  return __fma_rn(a, b, c);
}
template <typename T>
__device__ __forceinline__ T MulRn(T a, T b);
template <>
__device__ __forceinline__ float MulRn<float>(float a, float b) {
  return __fmul_rn(a, b);
}
template <>
__device__ __forceinline__ double MulRn<double>(double a, double b) {
  return __dmul_rn(a, b);
}

// 槽位（元素单位）：inc>0 → i·inc；inc<0 → (n-1-i)·|inc|。
// |inc| 用无符号计算（inc=INT64_MIN 时 -(long long)inc 溢出；准入已拦跨度溢出，
// 这里仍按 SA-0111 的 AbsInc 口径算，内核内不产生 UB）。
__device__ __forceinline__ long long Slot(long long i, long long n, long long inc) {
  if (inc > 0) {
    return i * inc;
  }
  const unsigned long long mag =
      (inc < 0) ? ((~static_cast<unsigned long long>(inc)) + 1ULL)
                : static_cast<unsigned long long>(inc);
  const unsigned long long idx = static_cast<unsigned long long>(n - 1 - i);
  return static_cast<long long>(idx * mag);
}

// ── 实数 axpy：y[i] = FmaRn(alpha, x[i], y[i])；alpha==0 → 短路（不读 x）────────
template <typename T>
__device__ __forceinline__ void RealAxpyBody(T alpha, const T* x, T* y, long long n,
                                             long long incx, long long incy) {
  if (alpha == static_cast<T>(0)) {
    return;  // BLAS：alpha==0 → 不读 x、y 不变（探针 a0_xnan 实证）。
  }
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const long long sx = Slot(i, n, incx);
    const long long sy = Slot(i, n, incy);
    y[sy] = FmaRn<T>(alpha, x[sx], y[sy]);
  }
}

// ── 实数 scal：x[i] = MulRn(alpha, x[i])；无 alpha==0 守卫（探针实证 scal 不短路）──
// ⚠ 负步长 no-op（探针 probe_neg 实证）：官方 Sscal/Dscal 对 incx<0 **完全不写**
//   （rc=0、x 不变；incx=-1/-2 皆然）—— 与 axpy（负步长走 (n-1-i)·|inc|）不同。
//   这是官方 cuBLAS 的 scal 负步长 quirk；本地复刻该 no-op 以逐位对齐官方。
template <typename T>
__device__ __forceinline__ void RealScalBody(T alpha, T* x, long long n, long long incx) {
  if (incx < 0) {
    return;  // 官方 scal 负步长 = no-op（探针实证）—— 复刻。
  }
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const long long sx = Slot(i, n, incx);
    x[sx] = MulRn<T>(alpha, x[sx]);
  }
}

// ── 复数 axpy：cuCfma + FMA 收缩；alpha==0（实虚皆 0）→ 短路 ────────────────────
template <typename T>
__device__ __forceinline__ void CplxAxpyBody(T ar, T ai, const T* x, T* y, long long n,
                                             long long incx, long long incy) {
  if (ar == static_cast<T>(0) && ai == static_cast<T>(0)) {
    return;  // alpha==0 → 不读 x、y 不变（探针 C axpy a0_xnan 实证）。
  }
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const long long sx = Slot(i, n, incx);
    const long long sy = Slot(i, n, incy);
    const T xr = x[2 * sx];
    const T xi = x[2 * sx + 1];
    const T yr = y[2 * sy];
    const T yi = y[2 * sy + 1];
    // 实 = fma(-ai, xi, fma(ar, xr, yr))；虚 = fma(ai, xr, fma(ar, xi, yi))。
    y[2 * sy] = FmaRn<T>(-ai, xi, FmaRn<T>(ar, xr, yr));
    y[2 * sy + 1] = FmaRn<T>(ai, xr, FmaRn<T>(ar, xi, yi));
  }
}

// ── 复数 scal：cuCmull + 首项 FMA（无 alpha==0 守卫）──
// ⚠ 负步长 no-op（同 RealScalBody：官方 Cscal/Zscal 对 incx<0 完全不写 —— 探针实证）。
template <typename T>
__device__ __forceinline__ void CplxScalBody(T ar, T ai, T* x, long long n, long long incx) {
  if (incx < 0) {
    return;  // 官方 scal 负步长 = no-op（探针实证）—— 复刻。
  }
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const long long sx = Slot(i, n, incx);
    const T xr = x[2 * sx];
    const T xi = x[2 * sx + 1];
    // 实 = fma(ar, xr, -(ai*xi))；虚 = fma(ar, xi, ai*xr)（ai*x / ar*xi 先单乘舍入）。
    x[2 * sx] = FmaRn<T>(ar, xr, -MulRn<T>(ai, xi));
    x[2 * sx + 1] = FmaRn<T>(ar, xi, MulRn<T>(ai, xr));
  }
}

// ── 实 alpha × 复数 scal（Csscal/Zdscal）──────────────────────────────────────
// ⚠ 官方实现 = **复数 scal 内核把 alpha 提升为 (alpha + 0i)**（probe_alpha0 全符号组合
//   逐位实证：官方 Csscal alpha=0 输出 [-0,+0]/[+0,-0] 等**符号零**模式 == CplxScalBody
//   以 ai=0 的 cuCmull+首项 FMA 结构预测，而非简单单乘、也非「全 +0.0」）。
//   故直接复用 CplxScalBody(ar=alpha, ai=0)：
//     实 = fma(alpha, re, -(0*im))、虚 = fma(alpha, im, 0*re)
//   —— alpha≠0（re/im 非零）时 == alpha*re / alpha*im（与单乘逐位同）；alpha=0 时给出
//   官方那套符号零。负步长 no-op 亦由 CplxScalBody 的守卫覆盖（官方 scal 负步长 no-op）。
template <typename T>
__device__ __forceinline__ void CplxRealScalBody(T alpha, T* x, long long n, long long incx) {
  CplxScalBody<T>(alpha, static_cast<T>(0), x, n, incx);
}

}  // namespace axpy_scal_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（20 个 = 10 (op,type) × {按值 alpha, 设备指针 alpha}）。
// 名字 = 启动器 cuModuleGetFunction 的查找名。形参顺序 = 启动器 kernelParams 顺序。
// 复数向量用 T*（分量指针；启动器把 cuComplex* 转成 float* / cuDoubleComplex* 转 double*）。
// ════════════════════════════════════════════════════════════════════════════

using opencuda::kernels::axpy_scal_detail::CplxRealScalBody;
using opencuda::kernels::axpy_scal_detail::CplxScalBody;
using opencuda::kernels::axpy_scal_detail::CplxAxpyBody;
using opencuda::kernels::axpy_scal_detail::RealAxpyBody;
using opencuda::kernels::axpy_scal_detail::RealScalBody;

// ── axpy · f32（Saxpy）───────────────────────────────────────────────────────
extern "C" __global__ void op_axpy_f32_va(float alpha, const float* x, float* y, long long n,
                                          long long incx, long long incy) {
  RealAxpyBody<float>(alpha, x, y, n, incx, incy);
}
extern "C" __global__ void op_axpy_f32_da(const float* alpha, const float* x, float* y,
                                          long long n, long long incx, long long incy) {
  RealAxpyBody<float>(*alpha, x, y, n, incx, incy);
}
// ── axpy · f64（Daxpy）──────────────────────────────────────────────────────
extern "C" __global__ void op_axpy_f64_va(double alpha, const double* x, double* y, long long n,
                                          long long incx, long long incy) {
  RealAxpyBody<double>(alpha, x, y, n, incx, incy);
}
extern "C" __global__ void op_axpy_f64_da(const double* alpha, const double* x, double* y,
                                          long long n, long long incx, long long incy) {
  RealAxpyBody<double>(*alpha, x, y, n, incx, incy);
}
// ── axpy · c32（Caxpy；alpha=float2 按值 / const float2* 设备）──────────────────
extern "C" __global__ void op_axpy_c32_va(float2 alpha, const float* x, float* y, long long n,
                                          long long incx, long long incy) {
  CplxAxpyBody<float>(alpha.x, alpha.y, x, y, n, incx, incy);
}
extern "C" __global__ void op_axpy_c32_da(const float2* alpha, const float* x, float* y,
                                          long long n, long long incx, long long incy) {
  const float2 a = *alpha;
  CplxAxpyBody<float>(a.x, a.y, x, y, n, incx, incy);
}
// ── axpy · c64（Zaxpy）──────────────────────────────────────────────────────
extern "C" __global__ void op_axpy_c64_va(double2 alpha, const double* x, double* y, long long n,
                                          long long incx, long long incy) {
  CplxAxpyBody<double>(alpha.x, alpha.y, x, y, n, incx, incy);
}
extern "C" __global__ void op_axpy_c64_da(const double2* alpha, const double* x, double* y,
                                          long long n, long long incx, long long incy) {
  const double2 a = *alpha;
  CplxAxpyBody<double>(a.x, a.y, x, y, n, incx, incy);
}

// ── scal · f32（Sscal）──────────────────────────────────────────────────────
extern "C" __global__ void op_scal_f32_va(float alpha, float* x, long long n, long long incx) {
  RealScalBody<float>(alpha, x, n, incx);
}
extern "C" __global__ void op_scal_f32_da(const float* alpha, float* x, long long n,
                                          long long incx) {
  RealScalBody<float>(*alpha, x, n, incx);
}
// ── scal · f64（Dscal）──────────────────────────────────────────────────────
extern "C" __global__ void op_scal_f64_va(double alpha, double* x, long long n, long long incx) {
  RealScalBody<double>(alpha, x, n, incx);
}
extern "C" __global__ void op_scal_f64_da(const double* alpha, double* x, long long n,
                                          long long incx) {
  RealScalBody<double>(*alpha, x, n, incx);
}
// ── scal · c32（Cscal；复数 alpha）──────────────────────────────────────────
extern "C" __global__ void op_scal_c32_va(float2 alpha, float* x, long long n, long long incx) {
  CplxScalBody<float>(alpha.x, alpha.y, x, n, incx);
}
extern "C" __global__ void op_scal_c32_da(const float2* alpha, float* x, long long n,
                                          long long incx) {
  const float2 a = *alpha;
  CplxScalBody<float>(a.x, a.y, x, n, incx);
}
// ── scal · f32×c32（Csscal；实 alpha）───────────────────────────────────────
extern "C" __global__ void op_scal_f32c32_va(float alpha, float* x, long long n,
                                             long long incx) {
  CplxRealScalBody<float>(alpha, x, n, incx);
}
extern "C" __global__ void op_scal_f32c32_da(const float* alpha, float* x, long long n,
                                             long long incx) {
  CplxRealScalBody<float>(*alpha, x, n, incx);
}
// ── scal · c64（Zscal；复数 alpha）──────────────────────────────────────────
extern "C" __global__ void op_scal_c64_va(double2 alpha, double* x, long long n, long long incx) {
  CplxScalBody<double>(alpha.x, alpha.y, x, n, incx);
}
extern "C" __global__ void op_scal_c64_da(const double2* alpha, double* x, long long n,
                                          long long incx) {
  const double2 a = *alpha;
  CplxScalBody<double>(a.x, a.y, x, n, incx);
}
// ── scal · f64×c64（Zdscal；实 alpha）───────────────────────────────────────
extern "C" __global__ void op_scal_f64c64_va(double alpha, double* x, long long n,
                                             long long incx) {
  CplxRealScalBody<double>(alpha, x, n, incx);
}
extern "C" __global__ void op_scal_f64c64_da(const double* alpha, double* x, long long n,
                                             long long incx) {
  CplxRealScalBody<double>(*alpha, x, n, incx);
}