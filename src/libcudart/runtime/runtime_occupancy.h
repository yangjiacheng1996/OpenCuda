// OpenCuda · libcudart · runtime · 占用率查询（occupancy）这一族的内部接口
//
// 任务：T-m2-runtime-occupancy · SA-0031
//
// ── 本文件负责的 4 个符号 ─────────────────────────────────────────────────────
//
//   cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
//   cudaOccupancyAvailableDynamicSMemPerBlock
//   cudaOccupancyMaxActiveClusters
//   cudaOccupancyMaxPotentialClusterSize
//
// 它们的官方声明在 CUDA 13.0 的 `cuda_runtime_api.h` 里（只抄声明，不抄实现，
// AGENTS.md §7.2 净室要求）；本文件**不重复抄写**那 4 条原型 ——
// 一来 `cuda_runtime_api.h` 已经随 CUDA toolkit 提供，二来避免
// tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」误判成
// 「已实现的强定义」（它不区分注释与代码，见 runtime_vdpau.cc 的说明）。
//
// ── 实现方式（为什么是「自研」而不是转发） ───────────────────────────────────
//
// 官方的这 4 个函数是**驱动 API（cuOccupancy*）的薄封装**：
// 输入的「函数指针」被换成 CUfunction，然后交给驱动算。
// → 我们走同一条路（同样的 CUfunction、同样的驱动函数），
//   算出来的数与官方**逐位一致**（不是「按公式重推」，没有近似风险）。
//
// 关键细节：**host stub → CUfunction 的转换**只能由 runtime 做（公开 API 是
// cudaGetFuncBySymbol）。我们**不自己实现**那张表，而是转发给官方那份
// （走转发层，AGENTS.md §5.3），拿到与官方**同一个** CUfunction。
//
// ⚠ **驱动 API 全部 dlsym** —— 构建期绝不链接 libcuda.so.1
//    （那会给产物新增 NEEDED libcuda.so.1 → 违反 ADR-002「产物不得 NEEDED
//    任何可被替换的库」）。做法与 src/kernels/gemm_launcher.cc 相同：
//    运行时 dlopen("libcuda.so.1") + dlsym，进程内缓存一次。
//
// ⚠ **注释风格的一条硬约束（PM 已实测的坑）** ───────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 // 行注释，且注释里绝不写「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_OCCUPANCY_H_
#define OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_OCCUPANCY_H_

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的占用率实现被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动 API）」而不是
// 「转发给官方」—— 这两条路径的**返回值与数值完全一样**（本地路径必须与
// 官方一致才有意义），光看结果无法区分（与 src/kernels/gemm_launcher.cc 的
// opencuda_gemm_fp32_launch_count 同一思路）。
uint64_t OccupancyLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_OCCUPANCY_H_
