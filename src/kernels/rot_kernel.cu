// OpenCuda · 自写内核 · 元素级 rot（Givens 旋转，fp32/fp64/cfp32/cfp64 四数值域）
//            + rotg 标量设备内核（fp32/fp64）
//
// 任务：T-cublas-rot-family · SA-0113（类 (iii) 爬坡第四 batch）
//
// ── 语义（官方公开文档 + 头文件 + **值级探针**三重锚定，全部逐位钉死）──────────
//
//   rot:  x[i] := c·x[i] + s·y[i]；y[i] := -s·x[i] + c·y[i]
//         —— **同时更新**（y 用旧 x；探针 SEQ 候选 0/400 钉死）。
//
// 算术结构（~/sa0113/probe/ rotfma 探针 400/400 逐位实证；FMA=单舍入 __fma*_rn）：
//   实数 rot（S/D）：
//     x' = FmaRn(c, x, MulRn(s, y))
//     y' = FmaRn(c, y, -MulRn(s, x))
//   复数 rot、复 s（C/Z；c 实、s 复；y' = -conj(s)·x + c·y —— nc 候选 0/400 钉死共轭）：
//     x'r = FmaRn(c, xr, FmaRn(sr, yr, -MulRn(si, yi)))
//     x'i = FmaRn(c, xi, FmaRn(si, yr,  MulRn(sr, yi)))
//     y'r = FmaRn(c, yr, FmaRn(-sr, xr, -MulRn(si, xi)))
//     y'i = FmaRn(c, yi, FmaRn(si, xr, -MulRn(sr, xi)))
//   复数 rot、实 s（Cs/Zd；分量级实标量）：
//     x'r = FmaRn(c, xr, MulRn(s, yr))      x'i = FmaRn(c, xi, MulRn(s, yi))
//     y'r = FmaRn(c, yr, -MulRn(s, xr))     y'i = FmaRn(c, yi, -MulRn(s, xi))
//
// 步长（红线 E：内核内索引；negstride 探针逐 op 实证 = 标准约定，与 axpy 一致 ——
// rot 无 scal 式负步长 no-op）：
//   inc > 0 → 元素 i 在槽位 i·inc；inc < 0 → 槽位 (n-1-i)·|inc|。
//
// ── c/s 的两种投递（指针模式，rotsem 探针实证：跟随 handle）────────────────────
//   HOST（默认）→ c/s 主机指针（读值后按值进内核参数 / v1 传值）；
//   DEVICE → c/s 设备指针（内核内 *c/*s 读）。错误组合（HOST+设备指针）官方段错误
//   → 实现层转发（准入不做，官方自己面对）。算术与投递方式无关。
//
// ── rotg（标量公式）──────────────────────────────────────────────────────────
//   HOST 模式 = 主机计算（cublas_rot.cc 走 rot_scalar_formula.h —— 与下方设备内核
//   共享同一公式头，逐位一致）；DEVICE 模式 = 本文件的单线程设备内核
//   （op_rotg_f32/f64：读设备 a/b → 公式 → 写设备 c/s/a(r)/b(z)）。
//   公式 = 探针钉死的模型（阈值分支 + 链式 c/s + z 规则 + 双零特例 + min-subnormal
//   flush —— 详见 rot_scalar_formula.h 头注）。复数 rotg（C/Z）本批转发（FP 结构
//   未钉死 —— 见交付报告）。
//
// ── 复数布局 ─────────────────────────────────────────────────────────────────
//   cuComplex = float2、cuDoubleComplex = double2（re 在 2i、im 在 2i+1）。
//   内核把复数向量当 T*（分量指针）按 2i / 2i+1 索引。
//
// ── GLOB+PTX 模式（照 axpy_scal_kernel.cu 先例）──────────────────────────────
//   本文件只有 __global__ 内核，由 CMake 编成 PTX 内嵌进产物；运行时驱动
//   cuModuleLoadData 加载。extern "C" 入口名 = 启动器 rot_launcher.cc 里
//   cuModuleGetFunction 的查找名。

#include <cuda_runtime.h>

#include "kernels/rot_scalar_formula.h"

namespace opencuda {
namespace kernels {
namespace rot_detail {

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

// 槽位（元素单位）：inc>0 → i·inc；inc<0 → (n-1-i)·|inc|（SA-0112 同款；
// |inc| 无符号计算防 INT64_MIN 溢出 —— 准入已拦跨度溢出，内核内仍不产生 UB）。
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

// ── 实数 rot（S/D）：x' = FmaRn(c, x, MulRn(s, y))；y' = FmaRn(c, y, -MulRn(s, x))
//    同时更新（y 用旧 x）。──────────────────────────────────────────────────────
template <typename T>
__device__ __forceinline__ void RealRotBody(T c, T s, T* x, T* y, long long n, long long incx,
                                            long long incy) {
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const long long sx = Slot(i, n, incx);
    const long long sy = Slot(i, n, incy);
    const T xs = x[sx];
    const T ys = y[sy];
    x[sx] = FmaRn<T>(c, xs, MulRn<T>(s, ys));
    y[sy] = FmaRn<T>(c, ys, -MulRn<T>(s, xs));
  }
}

// ── 复数 rot、复 s（C/Z）：x' = c·x + s·y；y' = -conj(s)·x + c·y ────────────────
template <typename T>
__device__ __forceinline__ void CplxRotBody(T c, T sr, T si, T* x, T* y, long long n, long long incx,
                                            long long incy) {
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const long long sx = Slot(i, n, incx);
    const long long sy = Slot(i, n, incy);
    const T xr = x[2 * sx];
    const T xi = x[2 * sx + 1];
    const T yr = y[2 * sy];
    const T yi = y[2 * sy + 1];
    // x' = c·x + s·y（s·y 实部 = sr·yr - si·yi 收缩为 fma(sr,yr,-(si·yi))）。
    x[2 * sx] = FmaRn<T>(c, xr, FmaRn<T>(sr, yr, -MulRn<T>(si, yi)));
    x[2 * sx + 1] = FmaRn<T>(c, xi, FmaRn<T>(si, yr, MulRn<T>(sr, yi)));
    // y' = -conj(s)·x + c·y（-conj(s) = (-sr, +si)）。
    y[2 * sy] = FmaRn<T>(c, yr, FmaRn<T>(-sr, xr, -MulRn<T>(si, xi)));
    y[2 * sy + 1] = FmaRn<T>(c, yi, FmaRn<T>(si, xr, -MulRn<T>(sr, xi)));
  }
}

// ── 复数 rot、实 s（Cs/Zd）：分量级实标量 ───────────────────────────────────────
template <typename T>
__device__ __forceinline__ void RealSRotCplxBody(T c, T s, T* x, T* y, long long n, long long incx,
                                                 long long incy) {
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const long long sx = Slot(i, n, incx);
    const long long sy = Slot(i, n, incy);
    const T xr = x[2 * sx];
    const T xi = x[2 * sx + 1];
    const T yr = y[2 * sy];
    const T yi = y[2 * sy + 1];
    x[2 * sx] = FmaRn<T>(c, xr, MulRn<T>(s, yr));
    x[2 * sx + 1] = FmaRn<T>(c, xi, MulRn<T>(s, yi));
    y[2 * sy] = FmaRn<T>(c, yr, -MulRn<T>(s, xr));
    y[2 * sy + 1] = FmaRn<T>(c, yi, -MulRn<T>(s, xi));
  }
}

}  // namespace rot_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（14 个 = rot 6 op × {按值 c/s, 设备指针 c/s} + rotg 2 设备内核）。
// 名字 = 启动器 cuModuleGetFunction 的查找名。形参顺序 = 启动器 kernelParams 顺序。
// 复数向量用 T*（分量指针；启动器把 cuComplex* 转 float* / cuDoubleComplex* 转 double*）。
// ════════════════════════════════════════════════════════════════════════════

using opencuda::kernels::rot_detail::CplxRotBody;
using opencuda::kernels::rot_detail::RealRotBody;
using opencuda::kernels::rot_detail::RealSRotCplxBody;

// ── rot · f32（Srot）──────────────────────────────────────────────────────────
extern "C" __global__ void op_rot_f32_va(float c, float s, float* x, float* y, long long n,
                                         long long incx, long long incy) {
  RealRotBody<float>(c, s, x, y, n, incx, incy);
}
extern "C" __global__ void op_rot_f32_da(const float* c, const float* s, float* x, float* y,
                                         long long n, long long incx, long long incy) {
  RealRotBody<float>(*c, *s, x, y, n, incx, incy);
}
// ── rot · f64（Drot）──────────────────────────────────────────────────────────
extern "C" __global__ void op_rot_f64_va(double c, double s, double* x, double* y, long long n,
                                         long long incx, long long incy) {
  RealRotBody<double>(c, s, x, y, n, incx, incy);
}
extern "C" __global__ void op_rot_f64_da(const double* c, const double* s, double* x, double* y,
                                         long long n, long long incx, long long incy) {
  RealRotBody<double>(*c, *s, x, y, n, incx, incy);
}
// ── rot · c32（Crot；c=float 实、s=float2 复）──────────────────────────────────
extern "C" __global__ void op_rot_c32_va(float c, float2 s, float* x, float* y, long long n,
                                         long long incx, long long incy) {
  CplxRotBody<float>(c, s.x, s.y, x, y, n, incx, incy);
}
extern "C" __global__ void op_rot_c32_da(const float* c, const float2* s, float* x, float* y,
                                         long long n, long long incx, long long incy) {
  const float2 sv = *s;
  CplxRotBody<float>(*c, sv.x, sv.y, x, y, n, incx, incy);
}
// ── rot · c32 实 s（Csrot；c/s 皆 float）───────────────────────────────────────
extern "C" __global__ void op_rot_cs32_va(float c, float s, float* x, float* y, long long n,
                                          long long incx, long long incy) {
  RealSRotCplxBody<float>(c, s, x, y, n, incx, incy);
}
extern "C" __global__ void op_rot_cs32_da(const float* c, const float* s, float* x, float* y,
                                          long long n, long long incx, long long incy) {
  RealSRotCplxBody<float>(*c, *s, x, y, n, incx, incy);
}
// ── rot · c64（Zrot；c=double 实、s=double2 复）────────────────────────────────
extern "C" __global__ void op_rot_c64_va(double c, double2 s, double* x, double* y, long long n,
                                         long long incx, long long incy) {
  CplxRotBody<double>(c, s.x, s.y, x, y, n, incx, incy);
}
extern "C" __global__ void op_rot_c64_da(const double* c, const double2* s, double* x, double* y,
                                         long long n, long long incx, long long incy) {
  const double2 sv = *s;
  CplxRotBody<double>(*c, sv.x, sv.y, x, y, n, incx, incy);
}
// ── rot · c64 实 s（Zdrot；c/s 皆 double）──────────────────────────────────────
extern "C" __global__ void op_rot_cd64_va(double c, double s, double* x, double* y, long long n,
                                          long long incx, long long incy) {
  RealSRotCplxBody<double>(c, s, x, y, n, incx, incy);
}
extern "C" __global__ void op_rot_cd64_da(const double* c, const double* s, double* x, double* y,
                                          long long n, long long incx, long long incy) {
  RealSRotCplxBody<double>(*c, *s, x, y, n, incx, incy);
}

// ── rotg · f32/f64 设备内核（DEVICE 模式专用；单线程；公式与主机路径共享
//    rot_scalar_formula.h —— 逐位一致）──────────────────────────────────────────
extern "C" __global__ void op_rotg_f32(float* a, float* b, float* c, float* s) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const float av = *a;
  const float bv = *b;
  opencuda::kernels::rot_scalar::RotgOut<float> o =
      opencuda::kernels::rot_scalar::RotgReal<float>(av, bv);
  *c = o.c;
  *s = o.s;
  *a = o.r;
  *b = o.z;
}
extern "C" __global__ void op_rotg_f64(double* a, double* b, double* c, double* s) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const double av = *a;
  const double bv = *b;
  opencuda::kernels::rot_scalar::RotgOut<double> o =
      opencuda::kernels::rot_scalar::RotgReal<double>(av, bv);
  *c = o.c;
  *s = o.s;
  *a = o.r;
  *b = o.z;
}
