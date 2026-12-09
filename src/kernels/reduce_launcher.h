// OpenCuda · 自写内核 · amax 比较归约设备内核的**主机侧启动器**接口（SA-0114）
//
// 机制与 rot_launcher.h **完全同款**（驱动 API + 运行时 dlopen + 按上下文缓存模块）；
// 差异：内核是 amax 比较归约（4 入口：f32/f64/c32/c64），且**带同步回抄**——
// 归约结果是单值（1-based 索引），官方契约（v1 与 HOST 指针模式）要求调用返回后
// 主机侧可见 → 启动器负责：staging 分配 → 启动 → 流同步 → DtoH 回抄 → 释放。
//
// ⚠️ 观测钩子（opencuda_cublas_*）**不在本文件**：本启动器编进所有 kernels=ON 的
// 产物（cublas / cublasLt / cudnn），而 opencuda_cublas_* 只允许出现在 libcublas
// → 钩子定义在 src/libcudart/cublas/cublas_reduce.cc，读这里的 C++ 计数。

#ifndef OPENCUDA_KERNELS_REDUCE_LAUNCHER_H_
#define OPENCUDA_KERNELS_REDUCE_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// amax 数值域（与 cublas_api.h 的 I*amax 一一对应）。
enum AmaxKind {
  kAmaxIsamax = 0,  // float
  kAmaxIdamax,      // double
  kAmaxIcamax,      // cuComplex（float2 分量）
  kAmaxIzamax,      // cuDoubleComplex（double2 分量）
  kAmaxKindCount
};

// 一次 amax 设备内核的完整描述（准入已保证 n ≥ 1、inc > 0、跨度不溢出）。
struct AmaxProblem {
  AmaxKind kind = kAmaxIsamax;
  const void* x = nullptr;  // 设备指针（输入向量；复数 = 分量指针）
  long long n = 0;
  long long inc = 0;        // > 0（负步长/零步长一律转发 —— 官方 quirk）
  void* stream = nullptr;   // cudaStream_t（不透明）；nullptr = 默认流（v1 legacy）
};

// 启动一次 amax 设备内核并（host_result 非空时）同步回抄索引。
//   host_result：主机指针（int* 4B 或 int64* 8B）；nullptr = 不回抄（保留给未来
//     DEVICE 指针模式 —— 本批 DEVICE 一律转发，不会走到）。
//   result_bytes：回抄字节数（4 或 8；staging 是 long long 8B，小端取低位）。
// 返回值语义与 rot 启动器一致：
//   0 = 成功；kReduceNoContext = 无当前上下文（上层应转发放行）；其他 = CUresult 原样。
// ⚠ 失败路径内部已释放 staging（绝不泄漏）；启动失败 = 内核未入队 → 上层可安全
//   计数归因（driver_launch）但**绝不转发**（cublas_reduce.cc 契约）。
int LaunchAmax(const AmaxProblem& problem, void* host_result, int result_bytes);

// 无当前上下文的哨兵返回值（与 rot_launcher 的 kRotNoContext 同性质）。
constexpr int kReduceNoContext = -0x0d0d;

// 观测计数（C++ 接口；由 cublas_reduce.cc 的 opencuda_cublas_* 钩子读取）。
uint64_t AmaxLaunchCount();  // amax 内核启动成功总次数

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_REDUCE_LAUNCHER_H_