// OpenCuda · 自写内核 · 元素级 rot + rotg 标量设备内核的**主机侧启动器**接口（SA-0113）
//
// 机制与 axpy_scal_launcher.h **完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存
// 模块）；差异：内核是 rot（6 op × {按值 c/s, 设备指针 c/s} = 12 入口）+ rotg 设备
// 内核（2 入口，DEVICE 模式专用）。
//
// ── c/s 的两种投递（rotsem 探针实证：官方 c/s 跟随 handle 指针模式）────────────
//   HOST 模式（默认）/ v1 legacy：c/s 是**主机**值 → kRotParamValue，
//     problem.c_value/s_value 指向主机 c/s 值（cuLaunchKernel 在启动时同步拷走）。
//   DEVICE 模式：c/s 是**设备**指针 → kRotParamDevice，problem.c_dev/s_dev，
//     内核内 *c/*s 读值。
//   算术与投递方式无关（同一条 device body）。
//
// ⚠️ 观测钩子（opencuda_cublas_*）**不在本文件**：本启动器编进所有 kernels=ON 的
// 产物（cublas / cublasLt / cudnn），而 opencuda_cublas_* 只允许出现在 libcublas
// → 钩子定义在 src/libcudart/cublas/cublas_rot.cc，读这里的 C++ 计数。

#ifndef OPENCUDA_KERNELS_ROT_LAUNCHER_H_
#define OPENCUDA_KERNELS_ROT_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// (op) 组合：前 6 个是 rot（元素级），后 2 个是 rotg 设备内核（DEVICE 模式专用）。
enum RotKind {
  kRotSrot = 0,  // x/y float；c/s float（实）
  kRotDrot,      // （double）
  kRotCrot,      // x/y cuComplex；c float（实）、s cuComplex（复）
  kRotCsrot,     // x/y cuComplex；c/s float（实 s × 复向量）
  kRotZrot,      // x/y cuDoubleComplex；c double（实）、s cuDoubleComplex（复）
  kRotZdrot,     // x/y cuDoubleComplex；c/s double（实 s × 复向量）
  kRotgSrotg,    // rotg f32 设备内核（a/b in-out、c/s out，全设备指针）
  kRotgDrotg,    // rotg f64
  kRotKindCount
};

// c/s 投递方式。
enum RotParamSrc {
  kRotParamValue = 0,  // c/s 主机值（HOST 模式 / v1）
  kRotParamDevice,     // c/s 设备指针（DEVICE 模式）
};

// 一次 rot / rotg 设备内核的完整描述。
struct RotProblem {
  RotKind kind = kRotSrot;
  RotParamSrc psrc = kRotParamValue;
  // rot（元素级）：
  void* x = nullptr;             // 设备指针
  void* y = nullptr;             // 设备指针
  const void* c_value = nullptr;  // psrc=Value：指向主机 c 值（S/D/C/CS：4B；Z/CD：8B）
  const void* s_value = nullptr;  // psrc=Value：指向主机 s 值（C/Z：float2/double2 8B/16B；
                                  //   其余同 c）
  const void* c_dev = nullptr;   // psrc=Device：设备 c 指针
  const void* s_dev = nullptr;   // psrc=Device：设备 s 指针
  long long n = 0;
  long long incx = 0;
  long long incy = 0;
  // rotg 设备内核（kRotgSrotg/kRotgDrotg；仅 DEVICE 模式走到这里）：
  void* a_dev = nullptr;  // in/out（r 写回）
  void* b_dev = nullptr;  // in/out（z 写回）
  void* c_out_dev = nullptr;  // out
  void* s_out_dev = nullptr;  // out
  void* stream = nullptr;  // cudaStream_t（不透明）；nullptr = 默认流
};

// 启动一次 rot / rotg 设备内核。返回值语义与 axpy_scal 启动器一致：
//   0 = 成功；kRotNoContext = 无当前上下文（上层应转发放行）；其他 = CUresult 原样。
int LaunchRot(const RotProblem& problem);

// 无当前上下文的哨兵返回值（与 axpy_scal_launcher 的 kAxpyScalNoContext 同性质）。
constexpr int kRotNoContext = -0x0d0d;

// 观测计数（C++ 接口；由 cublas_rot.cc 的 opencuda_cublas_* 钩子读取）。
uint64_t RotLaunchCount();    // rot 内核启动成功总次数
uint64_t RotRotgLaunchCount();  // rotg 设备内核启动成功总次数

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_ROT_LAUNCHER_H_
