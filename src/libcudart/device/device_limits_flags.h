// OpenCuda · libcudart · device · limit / cache / shared-mem / device-flags /
// 初始化 / PCI 总线 / 指针属性（12 个符号）
//
// 任务：T-m7-device-limits-flags-pci-pointerattrs · SA-0045（阶段 2 · E3a）
//
// ── 本文件负责的 12 个符号 ───────────────────────────────────────────────────
//
//   limit / cache / shared-mem（6）：
//     cudaDeviceGetLimit          cudaDeviceSetLimit
//     cudaDeviceGetCacheConfig    cudaDeviceSetCacheConfig
//     cudaDeviceGetSharedMemConfig cudaDeviceSetSharedMemConfig
//   device flags 与初始化（3）：
//     cudaGetDeviceFlags          cudaSetDeviceFlags        cudaInitDevice
//   PCI 总线 + 指针属性（3）：
//     cudaDeviceGetPCIBusId       cudaDeviceGetByPCIBusId   cudaPointerGetAttributes
//
// 官方声明在 CUDA 13.0 的 `cuda_runtime_api.h`（runtime 侧）与 `cuda.h` +
// `driver_types.h`（驱动侧）。本文件**不重复抄写**那 12 条原型 —— 一来头文件
// 已随 toolkit 提供，二来避免 tools/forward/gen_forwarders.py 的行扫描把
// 「注释里的完整签名」误判成「已实现的强定义」（它不区分注释与代码）。
//
// ── 实现方式（逐个符号的结论，实测依据见 docs/reports/surface/SA-0045.md）──
//
//   * limit / cache / shared-mem 6 个：**驱动 API 直通**（context 级）。
//     驱动侧没有 device 级的 cuDeviceGetLimit 之类 —— 全是 cuCtx* 系列；
//     实测官方 runtime 的读/写都作用在**当前 context**（与 cuCtx* 同语义），
//     所以直通 cuCtxGetLimit / cuCtxSetLimit / … 即与官方逐项一致。
//     ⚠ cuCtxSetLimit(limit, value) 与 cuCtxGetLimit(pvalue, limit)
//       **参数顺序相反**（cuda.h:6752 / 6794）。
//   * cudaGetDeviceFlags / cudaSetDeviceFlags / cudaInitDevice 3 个：
//     **驱动组合**（cuCtxGetFlags / cuCtxSetFlags / cuDevicePrimaryCtxGetState /
//     cuDevicePrimaryCtxSetFlags_v2 / cuDevicePrimaryCtxRetain / cuCtxSetCurrent），
//     校验顺序与副作用足迹按实测复刻（见 .cc 文件头 §三）。
//   * PCI 2 个：**驱动 API 直通**（cuDeviceGetPCIBusId / cuDeviceGetByPCIBusId）。
//     实测官方与驱动在全部边界输入上返回码与 buf 字节**逐项相同** → 直通即一致。
//     ⚠ 官方对这两个的惰性初始化**只有 cuInit**（不 retain、不 setCurrent，
//       实测 active=0 / cur=nil）→ 本实现同样只做 cuInit，**不用**
//       EnsureDriverInitialized()（那会 retain+setCurrent，足迹不同）。
//   * cudaPointerGetAttributes：**强定义 + 内部转发官方**（不直通驱动）。
//     实测本机制（WSL2 + 驱动 617.14）上驱动的 cuPointerGetAttributes 是
//     **桩**：对任何指针（含合法 cuMemAlloc_v2 分配）一律返回 1；而官方
//     runtime 对自家分配返回完整正确的属性 → 官方用的是 **runtime 内部登记表**，
//     不是驱动 API。本项目的 cudaMalloc / cudaMallocHost / cudaMallocManaged /
//     cudaHostRegister 等分配族**全部内部转发官方**（memory_alloc.cc 等），
//     所以登记表就在官方改名副本里 → 本符号转发官方即与官方逐字段一致。
//     理由记录义务见 AGENTS.md §3.4 第 5 条 / §4.5（无法自研的符号）。
//
// ── 驱动 API 全部 dlsym（硬约束）────────────────────────────────────────────
//
// 构建期**绝不**引用 cuCtx* / cuDevice* / cuInit —— 那会给产物新增
// `NEEDED libcuda.so.1` → 违反 ADR-002。运行时 `dlopen("libcuda.so.1")`
// （**库名**，不是绝对路径）+ `dlsym`，进程内只解析一次（与 ipc_p2p.cc 同一套）。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义，**它不区分注释与代码** —— 注释里独占一行的
// 完整签名（且以 `{` 结尾）会被误判成「已实现的强定义」→ 弱符号兜底桩不再
// 生成 → 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 `//` 行注释，且注释里绝不写「独占一行的完整签名 + `{`」。

#ifndef OPENCUDA_LIBCUDART_DEVICE_DEVICE_LIMITS_FLAGS_H_
#define OPENCUDA_LIBCUDART_DEVICE_DEVICE_LIMITS_FLAGS_H_

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己实现的「device limit / cache / flags / PCI」族（11 个本地直通符号）
// 被调用的次数（**只读**观测钩子）。
//
// ⚠ cudaPointerGetAttributes **不计入**：它是「强定义 + 内部转发官方」，
//   不走本地驱动直通路径（计数口径见 .cc）。单元测试用它证明「走的是本地
//   路径」而不是「转发给官方」（与 IpcP2PLocalCallCount 同一思路）。
uint64_t DeviceLimitsFlagsLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_DEVICE_DEVICE_LIMITS_FLAGS_H_
