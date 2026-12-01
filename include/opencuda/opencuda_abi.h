// OpenCuda · ABI 锚点
//
// 这个头文件的唯一职责：**把「我们以为的 ABI」变成编译期可验证的事实**。
//
// 为什么需要它（AGENTS.md §5.3 / §7.3）：
//   转发层不做任何 ABI 变更 —— 结构体布局、枚举值、错误码数值必须与官方严格一致。
//   但「一致」这件事本身没有编译器帮忙保证：一旦我们手抄了一份 `cudaDeviceProp`
//   或者把 `cudaError_t` 的数值记错，症状会出现在**框架深处**（数值悄悄不对、
//   错误码分支走错），排查成本极高。
//   所以这里用 `static_assert` 把关键 ABI 事实钉死：**编译不过 = 立刻知道**，
//   而不是等模型跑出诡异数值。
//
// 数据来源（全部为**公开**信息，净室要求见 AGENTS.md §7.2）：
//   * 结构体大小与字段偏移：官方公开头文件 `driver_types.h`（CUDA 13.0）的声明，
//     由 gcc + offsetof 实测得到；同一组数值也记录在
//     `tests/differential/lib/probe_cudart.py` 的常量里（E4 · SA-0005 实测）。
//   * 错误码数值：官方公开头文件 `driver_types.h` 的枚举定义。
//   * 我们**不复制**任何官方实现代码 —— 本文件只含 `static_assert` 与
//     对官方公开头文件的 `#include`。
//
// 官方头文件来自 CUDA Toolkit 的安装目录（构建时由 CMake 注入 include 路径），
// **不 vendor 进本仓库**（AGENTS.md §7.2：官方 .so / 源码不入库）。

#ifndef OPENCUDA_ABI_H_
#define OPENCUDA_ABI_H_

// 官方公开头文件。__CUDACC__ 未定义时，CUDA 的 host_defines.h 会把
// `__host__` / `__device__` / `__device_builtin__` 全部展开为空，
// 因此这些头文件可以被纯 g++ 正常包含（我们只用它的**声明**）。
#include <cuda_runtime_api.h>

#include <cstddef>

namespace opencuda {
namespace abi {

// ── CUDA Runtime 错误码 ────────────────────────────────────────────────────
// 转发层在「转发不到官方实现」时必须给出一个**官方错误码**，绝不能伪造成功
// （AGENTS.md §5.3「明确的错误语义」）。这里固定两个语义：
//
//   kErrorMissingSymbol —— 真实库里没有这个符号。
//       用 `cudaErrorSymbolNotFound`（500）：语义最贴近「找不到符号」。
//   kErrorLibraryUnavailable —— 真实库加载不了 / 清单里找不到。
//       用 `cudaErrorInitializationError`（3）：语义是「初始化失败」。
//
// 两者都不是我们发明的数值，而是官方枚举里的既有值 —— 框架按错误码分支时
// 走的是官方的既有路径。
constexpr int kErrorMissingSymbol = static_cast<int>(cudaErrorSymbolNotFound);
constexpr int kErrorLibraryUnavailable = static_cast<int>(cudaErrorInitializationError);

// ── 句柄与枚举的 ABI ───────────────────────────────────────────────────────
// `cudaStream_t` / `cudaEvent_t` 在官方是**不透明指针**（`struct CUstream_st *`），
// 我们只透传指针本身，绝不解引用，所以只需确认它是指针大小。
static_assert(sizeof(cudaStream_t) == sizeof(void*),
              "cudaStream_t 必须是 8 字节不透明指针");
static_assert(sizeof(cudaEvent_t) == sizeof(void*),
              "cudaEvent_t 必须是 8 字节不透明指针");
static_assert(sizeof(cudaError_t) == sizeof(int),
              "cudaError_t 必须是 4 字节枚举");

// `cudaMemcpyKind` / `cudaStreamCaptureMode` 等枚举在 ABI 上按 int 传递。
static_assert(sizeof(cudaMemcpyKind) == sizeof(int), "cudaMemcpyKind 必须是 4 字节");
static_assert(sizeof(cudaStreamCaptureMode) == sizeof(int),
              "cudaStreamCaptureMode 必须是 4 字节");

// ── cudaDeviceProp 的布局 ──────────────────────────────────────────────────
// 这是最容易被手抄错、又最难在运行时发现的一处：
// 字段偏移一旦错位，`cudaGetDeviceProperties` 返回的 name / totalGlobalMem /
// major / minor 全部是垃圾值，而框架可能**照单全收**。
//
// 数值来源：官方公开头文件 `driver_types.h`（CUDA 13.0），
// gcc + offsetof 实测；与 `tests/differential/lib/probe_cudart.py`（E4 · SA-0005）
// 记录的一致。
static_assert(sizeof(cudaDeviceProp) == 1008, "cudaDeviceProp 大小必须是 1008 字节");
static_assert(offsetof(cudaDeviceProp, name) == 0, "cudaDeviceProp::name 偏移必须是 0");
static_assert(offsetof(cudaDeviceProp, totalGlobalMem) == 288,
              "cudaDeviceProp::totalGlobalMem 偏移必须是 288");
static_assert(offsetof(cudaDeviceProp, major) == 360, "cudaDeviceProp::major 偏移必须是 360");
static_assert(offsetof(cudaDeviceProp, minor) == 364, "cudaDeviceProp::minor 偏移必须是 364");
static_assert(offsetof(cudaDeviceProp, multiProcessorCount) == 384,
              "cudaDeviceProp::multiProcessorCount 偏移必须是 384");

// ── 错误码数值（挑最常被框架判分支的几个钉死）─────────────────────────────
// 框架会用 `rc != cudaSuccess` 之外的具体值做分支（例如 invalid device），
// 数值错了就会走进错误的恢复路径。
static_assert(static_cast<int>(cudaSuccess) == 0, "cudaSuccess 必须是 0");
static_assert(static_cast<int>(cudaErrorInvalidDevice) == 101,
              "cudaErrorInvalidDevice 必须是 101");
static_assert(static_cast<int>(cudaErrorInvalidValue) == 1,
              "cudaErrorInvalidValue 必须是 1");
static_assert(static_cast<int>(cudaErrorMemoryAllocation) == 2,
              "cudaErrorMemoryAllocation 必须是 2");
static_assert(static_cast<int>(cudaErrorInitializationError) == 3,
              "cudaErrorInitializationError 必须是 3");
static_assert(static_cast<int>(cudaErrorSymbolNotFound) == 500,
              "cudaErrorSymbolNotFound 必须是 500");
static_assert(static_cast<int>(cudaErrorUnknown) == 999, "cudaErrorUnknown 必须是 999");

}  // namespace abi
}  // namespace opencuda

#endif  // OPENCUDA_ABI_H_
