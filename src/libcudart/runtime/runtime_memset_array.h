// OpenCuda · libcudart · runtime · 2D/3D memset + array 1D 拷贝这一族的内部接口
//
// 任务：T-m7-runtime-memset-array-copy · SA-0040
//
// ── 本文件负责的 9 个符号 ────────────────────────────────────────────────────
//
//   2D / 3D memset（4 个）：
//     cudaMemset2D  cudaMemset2DAsync  cudaMemset3D  cudaMemset3DAsync
//
//   array 的 1D 拷贝（5 个）：
//     cudaMemcpyToArray        cudaMemcpyFromArray
//     cudaMemcpyToArrayAsync   cudaMemcpyFromArrayAsync
//     cudaMemcpyArrayToArray
//
// 它们的官方声明在 CUDA 13.0 的 `cuda_runtime_api.h` 里（只抄声明，不抄实现，
// AGENTS.md §7.2 净室要求）；本文件**不重复抄写**那 9 条原型 ——
// 一来 `cuda_runtime_api.h` 已经随 CUDA toolkit 提供，二来避免
// tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」误判成
// 「已实现的强定义」（它不区分注释与代码，见 runtime_vdpau.cc 的说明）。
//
// ── 实现方式 ─────────────────────────────────────────────────────────────────
//
// * `cudaMemset2D` / `cudaMemset2DAsync`：**驱动直通**（`cuMemsetD2D8_v2` /
//   `cuMemsetD2D8Async`）。实测驱动单独就能复现官方的**全部**行为
//   （含「width/height 为 0 → 直接返回 0」这条短路），所以我们**不加任何自己的
//   校验**。
//
// * `cudaMemset3D` / `cudaMemset3DAsync`：**自己拼** —— 驱动**没有** 3D memset
//   （`libcuda.so.1` 只导出 `cuMemsetD{8,16,32}` 与 `cuMemsetD2D{8,16,32}`），
//   所以按 depth 逐层调 2D memset，层步进 = `pitch * ysize`（实测）。
//
// * 5 个 array 拷贝：**自己拼** —— 按「线性偏移 + 逐行分段」用
//   `cuMemcpy2D_v2` / `cuMemcpy2DAsync_v2`（`memorytype = ARRAY`）搬。
//   驱动的专用 1D 函数（`cuMemcpyHtoA_v2` 等）在 **2D array 上只认第一行**
//   （实测 `offset + count > rowBytes` 一律回 1），表达不了官方的「跨行线性
//   语义」，所以不能用。
//
// ⚠️ **驱动 API 全部 dlsym** —— 构建期绝不链接 libcuda.so.1
//    （那会给产物新增 NEEDED libcuda.so.1 → 违反 ADR-002）。做法与
//    src/libcudart/runtime/runtime_memcpy_2d3d.cc 相同：运行时
//    dlopen("libcuda.so.1") + dlsym，进程内缓存一次。
//
// ⚠️ **注释风格的一条硬约束（PM 已实测的坑）** ───────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 // 行注释，且注释里绝不写「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_MEMSET_ARRAY_H_
#define OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_MEMSET_ARRAY_H_

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的 2D/3D memset + array 1D 拷贝实现被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动 API）」而不是「转发给官方」——
// 这两条路径的**返回值与字节结果完全一样**（本地路径必须与官方一致才有意义），
// 光看结果无法区分（与 runtime_memcpy_2d3d.h / gemm_launcher.cc 同一思路）。
uint64_t MemsetArrayLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_RUNTIME_RUNTIME_MEMSET_ARRAY_H_
