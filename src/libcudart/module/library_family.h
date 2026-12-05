// OpenCuda · libcudart · module · 「库族：cudaLibrary*」（8 个符号）
//
// 任务：T-m7-library-family · SA-0067 · 阶段 2 批次 **库族**
//
// ── 本文件负责的 8 个符号 ─────────────────────────────────────────────────────
//
//   cudaLibraryLoadData        cudaLibraryLoadFromFile     cudaLibraryUnload
//   cudaLibraryGetKernel       cudaLibraryEnumerateKernels cudaLibraryGetKernelCount
//   cudaLibraryGetGlobal       cudaLibraryGetManaged
//
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（只抄声明，不抄实现）。
// 8 个原型**不在本文件复写**（避免 tools/forward/gen_forwarders.py 的行扫描把
// 注释里的完整签名误判成「已实现的强定义」—— 见 graph_a3b.h 的说明）。
//
// ── 实现方式：**纯驱动直通**（零转换 —— 本批实测的最大红利）────────────────
//
// CUDA 13.0 的 runtime `cudaLibrary*` 与驱动 `cuLibrary*` **原型逐字同形**
// （8 参数新形态：jitOptions/jitOptionsValues/numJitOptions/libraryOptions/
// libraryOptionValues/numLibraryOptions；cuda.h:7938-8220 与
// cuda_runtime_api.h:13253-13497 逐行核对），且：
//
//   * `cudaLibrary_t` == `CUlibrary`（同为 `struct CUlib_st*`，driver_types.h:3261
//     与 cuda.h:285）；`cudaKernel_t` == `CUkernel`（同为 `struct CUkern_st*`）
//     → 句柄**同类型**，reinterpret_cast 零成本直传（static_assert 钉死）；
//   * `cudaJitOption` 与 `CUjit_option` 共有值逐一相同（0-7/10-14/30-33）；
//     `cudaLibraryOption` 与 `CUlibraryOption` 同值（0/1）
//     → 枚举 static_cast 直传（static_assert 钉死）；
//   * 驱动侧**无版本后缀**：libcuda.so.1 导出表实测 8 个基名全部 `T`
//     （cuLibraryLoadData/.../cuLibraryGetManaged），cuda.h 的重命名表
//     （:150-175）不含 cuLibrary* 一族 → dlsym 用基名（逐个查过，不猜）；
//   * 错误码**逐项一致**（2026-12-05 实测 36 条错误路径 + 成功路径 + 悬空
//     句柄行为，官方 vs 驱动全同 —— SA-0067.md §四）→ 纯直通天然同码。
//
// ⚠ 与图族 A3b（SA-0064）的关键不同：那批有 98（cudaErrorInvalidDeviceFunction，
//   驱动没有的码）需要 runtime 侧守卫；**本批没有任何「驱动没有的码」** ——
//   连「符号不存在」两侧都是 500（CUDA_ERROR_NOT_FOUND == cudaErrorSymbolNotFound，
//   数值巧合对齐，static_assert 钉死）→ 不需要任何守卫，纯直通即可。
//
// ── 已知边界（实测，SA-0067.md §五）─────────────────────────────────────────
//
//   * **坏 PTX 在 load 时不报错**（rc=0，lazy 加载）→ 首次使用时回
//     200（cudaErrorInvalidKernelImage）。两侧一致 → 直通天然同码。
//   * **悬空句柄**（Unload 后再用）：get_kernel / get_managed 回 500；
//     get_kernel_count / get_global / enumerate / 二次 unload **官方与驱动都
//     段错误**（§9.2.1 第 3 条：不进单测/差分，只留探针证据）。
//   * **GetManaged 的成功路径纯 PTX 夹具造不出**：PTX 无 managed 状态空间，
//     `.global` 变量喂 GetManaged 回 500（两侧一致）。实现仍是自研直通
//     （不依赖 fat-binary 登记表 —— 与 cudaGetSymbolAddress 的「永久转发」
//     决策区分开，任务书 §四.5 的判断成立）。
//
// ── 驱动 API 全部 dlsym（硬约束，与 graph_a3b.cc 相同）──────────────────────
//
// 构建期**绝不**引用 cuLibrary* —— 那会给产物新增 `NEEDED libcuda.so.1` →
// 违反 ADR-002。运行时 dlopen("libcuda.so.1") + dlsym，进程内只解析一次。
// **每个驱动入口单独判空**（猜名字会静默拿到 nullptr）。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）───────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号。所以本文件只用 // 行注释，且注释里绝不写
// 「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_MODULE_LIBRARY_FAMILY_H_
#define OPENCUDA_LIBCUDART_MODULE_LIBRARY_FAMILY_H_

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的「库族」实现被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动直通）」而不是「转发给官方」
// —— 两条路径的返回值在错误路径上完全一样，光看结果无法区分（与 graph_a3b.h
// 的 GraphA3bLocalCallCount 同一思路）。
//
// ⚠ 计数口径：8 个入口各 +1（一次调用只经过一个入口，无变体叠加）。
uint64_t LibraryFamilyLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_MODULE_LIBRARY_FAMILY_H_
