// OpenCuda · 自写内核 · amin 比较归约设备内核的**主机侧启动器**接口（SA-0117）
//
// 机制与 reduce_launcher.h（SA-0114）**完全同款**（驱动 API + 运行时 dlopen +
// 按上下文缓存模块 + 同步回抄）；差异：内核是 amin 比较归约（4 入口：
// f32/f64/c32/c64，比较反相 —— min|x| / min hypot）。
//
// ⚠ 观测钩子（opencuda_cublas_*）**不在本文件**：本启动器编进所有 kernels=ON 的
// 产物（cublas / cublasLt / cudnn），而 opencuda_cublas_* 只允许出现在 libcublas
// → 钩子定义在 src/libcudart/cublas/cublas_l1_index.cc，读这里的 C++ 计数。

#ifndef OPENCUDA_KERNELS_AMIN_LAUNCHER_H_
#define OPENCUDA_KERNELS_AMIN_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// amin 数值域（与 cublas_api.h 的 I*amin 一一对应）。
enum AminKind {
  kAminIsamin = 0,  // float
  kAminIdamin,      // double
  kAminIcamin,      // cuComplex（float2 分量）
  kAminIzamin,      // cuDoubleComplex（double2 分量）
  kAminKindCount
};

// 一次 amin 设备内核的完整描述（准入已保证 n ≥ 1、inc > 0、跨度不溢出）。
struct AminProblem {
  AminKind kind = kAminIsamin;
  const void* x = nullptr;  // 设备指针（输入向量；复数 = 分量指针）
  long long n = 0;
  long long inc = 0;        // > 0（负步长/零步长一律转发 —— 官方 quirk）
  void* stream = nullptr;   // cudaStream_t（不透明）；nullptr = 默认流（v1 legacy）
};

// 启动一次 amin 设备内核并（host_result 非空时）同步回抄索引。
//   host_result：主机指针（int* 4B 或 int64* 8B）；nullptr = 不回抄（DEVICE
//     指针模式一律转发 —— 本批不会走到）。
//   result_bytes：回抄字节数（4 或 8；staging 是 long long 8B，小端取低位）。
// 返回值语义与 reduce_launcher 一致：
//   0 = 成功；kAminNoContext = 无当前上下文（上层应转发放行）；其他 = CUresult 原样。
// ⚠ 失败路径内部已释放 staging（绝不泄漏）；启动失败 = 内核未入队 → 上层可安全
//   计数归因（driver_launch）但**绝不转发**（cublas_l1_index.cc 契约）。
int LaunchAmin(const AminProblem& problem, void* host_result, int result_bytes);

// 无当前上下文的哨兵返回值（与 reduce_launcher 的 kReduceNoContext 同性质）。
constexpr int kAminNoContext = -0x0a0d;

// 观测计数（C++ 接口；由 cublas_l1_index.cc 的 opencuda_cublas_* 钩子读取）。
uint64_t AminLaunchCount();  // amin 内核启动成功总次数

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_AMIN_LAUNCHER_H_
