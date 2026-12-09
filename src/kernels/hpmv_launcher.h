// OpenCuda · 自写内核 · hermitian packed matvec 设备内核的**主机侧启动器**接口（SA-0117）
//
// 机制与 reduce_launcher.h（SA-0114）/ amin_launcher.h（SA-0117）**同款**
// （驱动 API + 运行时 dlopen + 按上下文缓存模块）；差异：
//   * 内核是 hpmv（2 入口：c32/c64），**多块启动**（grid = ceil(n/256)，每线程一行）；
//   * **无同步回抄**（y 是设备缓冲；v1/v2 契约均异步 —— SA-0111 v1sync2 先例：
//     v1 非主机同步 → 本地异步 kernel 与官方时序契约一致）；
//   * alpha/beta 分量传值（HOST 指针模式准入保证 —— 主机侧已读复数标量）。
//
// ⚠ 观测钩子（opencuda_cublas_*）**不在本文件**：本启动器编进所有 kernels=ON 的
// 产物（cublas / cublasLt / cudnn），而 opencuda_cublas_* 只允许出现在 libcublas
// → 钩子定义在 src/libcudart/cublas/cublas_hpmv.cc，读这里的 C++ 计数。

#ifndef OPENCUDA_KERNELS_HPMV_LAUNCHER_H_
#define OPENCUDA_KERNELS_HPMV_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 一次 hpmv 设备内核的完整描述（准入已保证 n ≥ 1、incx/incy > 0、跨度不溢出、
// HOST 指针模式、uplo ∈ {L, U}）。
struct HpmvProblem {
  bool is64 = false;         // false = c32（Chpmv，float 分量）；true = c64（Zhpmv，double 分量）
  int uplo = 0;              // 0 = lower，1 = upper（cublasFillMode_t 数值化）
  long long n = 0;
  const void* ap = nullptr;  // 设备指针（packed 矩阵，分量布局 re 在 2i、im 在 2i+1）
  const void* x = nullptr;   // 设备指针（输入向量）
  long long incx = 1;        // > 0（准入保证）
  double alpha_re = 0, alpha_im = 0;  // alpha 分量（主机侧已读 —— HOST 模式）
  double beta_re = 0, beta_im = 0;    // beta 分量
  void* y = nullptr;         // 设备指针（输出向量）
  long long incy = 1;        // > 0（准入保证）
  void* stream = nullptr;    // cudaStream_t（不透明）；nullptr = 默认流（v1 legacy）
};

// 启动一次 hpmv 设备内核（异步 —— 无同步回抄；y 在 stream 上定序）。
// 返回值语义与 amin_launcher 一致：
//   0 = 成功；kHpmvNoContext = 无当前上下文（上层应转发放行）；其他 = CUresult 原样。
// ⚠ 启动失败 = 内核未入队 → 上层可安全计数归因（driver_launch）但**绝不转发**
//   （cublas_hpmv.cc 契约：入队失败可能已部分入队）。
int LaunchHpmv(const HpmvProblem& problem);

// 无当前上下文的哨兵返回值（与 reduce/amin launcher 同性质）。
constexpr int kHpmvNoContext = -0x0b0d;

// 观测计数（C++ 接口；由 cublas_hpmv.cc 的 opencuda_cublas_* 钩子读取）。
uint64_t HpmvLaunchCount();  // hpmv 内核启动成功总次数

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_HPMV_LAUNCHER_H_
