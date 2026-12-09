// OpenCuda · 自写内核 · 元素级 axpy/scal 的**主机侧启动器**接口（SA-0112）
//
// 机制与 gemm_half_launcher.h **完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存
// 模块）；差异只在：内核是元素级 axpy/scal（10 (op,type) × {按值 alpha, 设备指针
// alpha} = 20 个入口），且 alpha 有两种投递（指针模式，见下）。
//
// ── alpha 的两种投递（探针 axpysem 实证：官方 alpha 跟随 handle 指针模式）────────
//   HOST 模式（默认）/ v1 legacy：alpha 是**主机**值 → kAxpyScalAlphaValue，
//     problem.alpha_value 指向主机 alpha 值（cuLaunchKernel 在启动时同步拷走）。
//   DEVICE 模式：alpha 是**设备**指针 → kAxpyScalAlphaDevice，problem.alpha_dev
//     是设备指针，内核内 *alpha 读值。
//   算术与投递方式无关（同一条 device body）。
//
// ⚠️ 观测钩子（opencuda_cublas_*）**不在本文件**：本启动器编进所有 kernels=ON 的
// 产物（cublas / cublasLt / cudnn），而 opencuda_cublas_* 只允许出现在 libcublas
// → 钩子定义在 src/libcudart/cublas/cublas_axpy_scal.cc，读这里的 C++ 计数。

#ifndef OPENCUDA_KERNELS_AXPY_SCAL_LAUNCHER_H_
#define OPENCUDA_KERNELS_AXPY_SCAL_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// (op, type) 组合（10 个）。前 4 个是 axpy，后 6 个是 scal。
enum AxpyScalKind {
  kAxpyScalSaxpy = 0,  // y = alpha*x + y（float）
  kAxpyScalDaxpy,      // （double）
  kAxpyScalCaxpy,      // （cuComplex）
  kAxpyScalZaxpy,      // （cuDoubleComplex）
  kAxpyScalSscal,      // x = alpha*x（float）
  kAxpyScalDscal,      // （double）
  kAxpyScalCscal,      // （cuComplex alpha × cuComplex x）
  kAxpyScalCsscal,     // （float alpha × cuComplex x）
  kAxpyScalZscal,      // （cuDoubleComplex alpha × cuDoubleComplex x）
  kAxpyScalZdscal,     // （double alpha × cuDoubleComplex x）
  kAxpyScalKindCount
};

// alpha 投递方式。
enum AxpyScalAlphaSrc {
  kAxpyScalAlphaValue = 0,  // alpha 主机值（HOST 模式 / v1）
  kAxpyScalAlphaDevice,     // alpha 设备指针（DEVICE 模式）
};

// 一次 axpy/scal 的完整描述。
struct AxpyScalProblem {
  AxpyScalKind kind = kAxpyScalSaxpy;
  AxpyScalAlphaSrc asrc = kAxpyScalAlphaValue;
  const void* x = nullptr;         // 设备指针（输入向量）
  void* y = nullptr;               // 设备指针（axpy 的输出；scal 不用，留 null）
  const void* alpha_value = nullptr;  // kAxpyScalAlphaValue：指向主机 alpha 值
                                      //   （Saxpy/Sscal/Csscal=float 4B；Daxpy/Dscal/Zdscal=double 8B；
                                      //    Caxpy/Cscal=float2 8B；Zaxpy/Zscal=double2 16B）。
  const void* alpha_dev = nullptr;    // kAxpyScalAlphaDevice：设备 alpha 指针。
  long long n = 0;
  long long incx = 0;
  long long incy = 0;               // scal 不用
  void* stream = nullptr;           // cudaStream_t（不透明）；nullptr = 默认流
};

// 启动一次 axpy/scal。返回值语义与 gemm 启动器一致：
//   0 = 成功；kAxpyScalNoContext = 无当前上下文（上层应转发放行）；其他 = CUresult 原样。
int LaunchAxpyScal(const AxpyScalProblem& problem);

// 无当前上下文的哨兵返回值（与 gemm_launcher 的 kGemmNoContext 同性质）。
constexpr int kAxpyScalNoContext = -0x0c0c;

// 观测计数（C++ 接口；由 cublas_axpy_scal.cc 的 opencuda_cublas_* 钩子读取）。
uint64_t AxpyScalLaunchCount();  // 内核启动成功总次数
uint64_t AxpyScalAxpyCount();    // 其中 axpy 族
uint64_t AxpyScalScalCount();    // 其中 scal 族

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_AXPY_SCAL_LAUNCHER_H_