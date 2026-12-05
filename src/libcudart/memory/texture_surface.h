// OpenCuda · libcudart · memory · 纹理/表面对象 + user objects + profiler（13 个符号）的内部接口
//
// 任务：T-m7-texture-surface-userobj-profiler · SA-0060（阶段 2 批次 E7）
//
// ── 本文件负责的 13 个符号 ────────────────────────────────────────────────────
//
//   纹理对象（4）：
//     cudaCreateTextureObject  cudaDestroyTextureObject
//     cudaGetTextureObjectResourceDesc  cudaGetTextureObjectTextureDesc
//     cudaGetTextureObjectResourceViewDesc   ← 共 5 个
//   表面对象（3）：
//     cudaCreateSurfaceObject  cudaDestroySurfaceObject
//     cudaGetSurfaceObjectResourceDesc
//   user objects（3）：
//     cudaUserObjectCreate  cudaUserObjectRelease  cudaUserObjectRetain
//   profiler（2）：
//     cudaProfilerStart  cudaProfilerStop
//
// 全部 **13 个自研（驱动直通 + 实测校验/映射），0 个转发**。
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h` / `cuda_profiler_api.h`
// （只抄声明，不抄实现）；本文件**不复写**那 13 条原型（理由与
// array_object.h 相同：避免 tools/forward/gen_forwarders.py 的行扫描把注释里
// 的签名误判成强定义）。
//
// ── 实现方式（逐个判定依据见 docs/reports/surface/SA-0060.md）───────────────
//
// * 纹理/表面 8 个：**驱动直通** —— 驱动导出表（nm -D 于
//   /usr/lib/wsl/lib/libcuda.so.1，2026-12-05）有 `cuTexObjectCreate/Destroy/
//   GetResourceDesc/GetTextureDesc/GetResourceViewDesc` 与 `cuSurfObjectCreate/
//   Destroy/GetResourceDesc`（全部无版本后缀）。句柄是 u64 小整数、运行时与
//   驱动**同一张表**（实测互通：驱动建的句柄官方能读能毁，反之亦然）。
//   但 runtime 与驱动的 desc 结构**布局不同**（cudaResourceDesc 与
//   CUDA_RESOURCE_DESC 同为 144B 但字段布局不同；cudaTextureDesc 72B vs
//   CUDA_TEXTURE_DESC 104B）
//   → 必须逐字段转换：linear/pitch2D 的通道描述符走与 cudaMallocArray 同一张
//   结构表 + 纹理特有的 27（cudaErrorInvalidNormSetting）规则；textureDesc 的
//   readMode/sRGB/normalizedCoords/disTrilinear/seamless 折进驱动的 flags 位。
// * user objects 3 个：**纯直通** —— 驱动导出 `cuUserObjectCreate/Retain/
//   Release`（无版本后缀）；全部校验点（flags=0 拒、refcount=0 拒、dtor NULL
//   拒、count=0 拒、溢出拒）实测**两侧逐点同码** → 官方就是直通，我们照做。
// * profiler 2 个：**直通 + EnsureDriverInitialized** —— 驱动导出
//   `cuProfilerStart/Stop`（任务书猜的「在 libcupti」不成立：nm -D 实测在
//   libcuda.so.1）；官方 cudaProfilerStart **惰性建 context**（实测），驱动
//   未初始化时 cuProfilerStart 回 3 → 先 EnsureDriverInitialized（副作用与
//   官方一致：建 primary context）再直通，rc 逐场景与官方一致（全 0）。
//
// ⚠️ **驱动 API 全部 dlsym** —— 构建期绝不链接 libcuda.so.1（ADR-002）。
// ⚠️ **每个公开入口先调 ::opencuda::common::EnsureDriverInitialized()**
//    （ISSUE-0001；profiler 的实测尤其说明它不可省）。
//
// ⚠️ **注释风格的一条硬约束** ─────────────────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 // 行注释，且注释里绝不写「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_MEMORY_TEXTURE_SURFACE_H_
#define OPENCUDA_LIBCUDART_MEMORY_TEXTURE_SURFACE_H_

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的纹理/表面/user object/profiler 实现被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动 API + 实测校验/映射表）」而不是
// 「转发给官方」—— 这两条路径的返回值在多数场景下一样，光看结果无法区分
// （与 array_object.h 的 ArrayObjectLocalCallCount 同一思路）。
uint64_t TextureSurfaceLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_MEMORY_TEXTURE_SURFACE_H_
