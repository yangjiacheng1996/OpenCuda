// OpenCuda · libcudart · memory · array / mipmapped array 对象族（13 个符号）的内部接口
//
// 任务：T-m7-array-mipmapped-objects · SA-0048（重派自 SA-0041）
//
// ── 本文件负责的 13 个符号 ────────────────────────────────────────────────────
//
//   分配与释放（5 个）：
//     cudaMallocArray  cudaMalloc3DArray  cudaFreeArray
//     cudaMallocMipmappedArray  cudaFreeMipmappedArray
//
//   查询（8 个）：
//     cudaGetChannelDesc  cudaArrayGetInfo  cudaArrayGetPlane
//     cudaArrayGetMemoryRequirements  cudaArrayGetSparseProperties
//     cudaMipmappedArrayGetMemoryRequirements  cudaMipmappedArrayGetSparseProperties
//     cudaGetMipmappedArrayLevel
//
// 全部 **13 个自研（驱动直通 + 自己的校验/映射表），0 个转发**。
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（只抄声明，不抄实现）；本文件
// **不复写**那 13 条原型（理由与 runtime_memset_array.h 相同：避免
// tools/forward/gen_forwarders.py 的行扫描把注释里的签名误判成强定义）。
//
// ── 实现方式 ─────────────────────────────────────────────────────────────────
//
// * 分配族：**自己拼** —— runtime 的 `cudaChannelFormatDesc` 与驱动只认的
//   `(CUarray_format, NumChannels)` 之间没有现成转换 → 两张**实测**映射表
//   （正向：desc → (fmt, ch)；反向：(fmt, ch) → desc），见 array_object.cc。
//   驱动入口一律 `cuArray3DCreate_v2` / `cuMipmappedArrayCreate`（实测：
//   1D array 也走 3D create，Depth=0；cuArrayCreate_v2 用不上）。
// * 查询族：**驱动直通** —— `cuArray3DGetDescriptor_v2` /
//   `cuArrayGetDescriptor_v2` / `cuArrayGetPlane` / `cuArrayGetSparseProperties` /
//   `cuArrayGetMemoryRequirements` / `cuMipmappedArray*` 一一对应；
//   驱动句柄与 runtime 句柄**字节级相同**（SA-0040 已证），直接 reinterpret_cast。
// * 校验顺序**逐符号**照实测表实现（每个符号的「两个参数同时非法」都测过，
//   见 docs/reports/surface/SA-0041.md）—— 本项目已因校验顺序错过 4 次。
//
// ⚠️ **驱动 API 全部 dlsym** —— 构建期绝不链接 libcuda.so.1（ADR-002）。
// ⚠️ **每个公开入口先调 ::opencuda::common::EnsureDriverInitialized()**（ISSUE-0001）。
// ⚠️ **版本后缀逐个查过导出表**（nm -D 于 /usr/lib/wsl/lib/libcuda.so.1）：
//    `cuArrayCreate/GetDescriptor/3DCreate/3DGetDescriptor` 有 `_v2`（**必须用**）；
//    `cuArrayDestroy` / `cuArrayGetPlane` / `cuArrayGet*` / 整个 `cuMipmappedArray*`
//    家族**没有** `_v2`。
// ⚠️ **注释风格的一条硬约束** ─────────────────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 // 行注释，且注释里绝不写「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_MEMORY_ARRAY_OBJECT_H_
#define OPENCUDA_LIBCUDART_MEMORY_ARRAY_OBJECT_H_

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的 array / mipmapped array 对象族实现被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动 API + 自己的映射表）」而不是
// 「转发给官方」—— 这两条路径的返回值在多数场景下一样，光看结果无法区分
// （与 runtime_memset_array.h 的 MemsetArrayLocalCallCount 同一思路）。
uint64_t ArrayObjectLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_MEMORY_ARRAY_OBJECT_H_