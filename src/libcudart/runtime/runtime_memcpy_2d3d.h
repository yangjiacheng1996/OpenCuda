// OpenCuda · libcudart · runtime · 2D/3D 拷贝这一族的内部接口
//
// 任务：T-m7-runtime-memcpy-2d3d · SA-0032
//
// ── 本文件负责的 12 个符号 ───────────────────────────────────────────────────
//
//   cudaMemcpy2D            cudaMemcpy2DAsync
//   cudaMemcpy2DFromArray   cudaMemcpy2DFromArrayAsync
//   cudaMemcpy2DToArray     cudaMemcpy2DToArrayAsync
//   cudaMemcpy2DArrayToArray
//   cudaMemcpy3D            cudaMemcpy3DAsync
//   cudaMemcpy3DBatchAsync  cudaMemcpy3DPeer  cudaMemcpy3DPeerAsync
//
// 它们的官方声明在 CUDA 13.0 的 `cuda_runtime_api.h` 里（只抄声明，不抄实现，
// AGENTS.md §7.2 净室要求）；本文件**不重复抄写**那 12 条原型 ——
// 一来 `cuda_runtime_api.h` 已经随 CUDA toolkit 提供，二来避免
// tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」误判成
// 「已实现的强定义」（它不区分注释与代码，见 runtime_vdpau.cc 的说明）。
//
// ── 实现方式（为什么是「自研」而不是转发） ───────────────────────────────────
//
// 官方这一族是**驱动 API 的薄封装**：把 runtime 的「kind + 指针」翻译成驱动的
// 「memorytype + 指针」，然后交给驱动搬字节。
// → 我们走同一条路（同一个驱动函数）→ 搬运结果与官方**逐字节一致**
//   （这一族只搬字节，没有数值误差）。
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

#ifndef OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_MEMCPY_2D3D_H_
#define OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_MEMCPY_2D3D_H_

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的 2D/3D 拷贝实现被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动 API）」而不是
// 「转发给官方」—— 这两条路径的**返回值与数值完全一样**（本地路径必须与
// 官方一致才有意义），光看结果无法区分（与 src/kernels/gemm_launcher.cc 的
// opencuda_gemm_fp32_launch_count 同一思路）。
uint64_t Memcpy2D3DLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_MEMCPY_2D3D_H_
