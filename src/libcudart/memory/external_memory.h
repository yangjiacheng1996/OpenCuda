// OpenCuda · libcudart · memory · 「外部内存 / 外部信号量」这一族（8 个符号）
//
// 任务：T-m7-external-memory-host-query · SA-0052（阶段 2 批次 E4）
//
// ── 本文件负责的 8 个符号 ───────────────────────────────────────────────────
//
//   cudaImportExternalMemory               cudaExternalMemoryGetMappedBuffer
//   cudaExternalMemoryGetMappedMipmappedArray
//   cudaDestroyExternalMemory
//   cudaImportExternalSemaphore            cudaSignalExternalSemaphoresAsync
//   cudaWaitExternalSemaphoresAsync        cudaDestroyExternalSemaphore
//
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（3210/3265/3325/3349/3503/
// 3599/3675/3698 行）；结构体/枚举的真实定义在 `driver_types.h`（runtime 侧）
// 与 `cuda.h`（驱动侧）。**只抄声明与布局，不抄实现**（AGENTS.md §7.2 净室）。
//
// ── 实现方式（逐个符号的理由见 .cc 的头注释与 docs/reports/surface/SA-0052.md）──
//
//   * cudaImportExternalMemory：**显式转发**（官方 runtime）。
//     实测（2026-12-05 · WSL · RTX 4070 Laptop）：驱动 `cuImportExternalMemory`
//     在「裸驱动初始化」下对合法 fd **段错误**（2/2 复现）；官方 runtime 靠其
//     内部完整惰性初始化避开（返回 801）。该内部初始化不公开（净室红线）→
//     自研直通会引入官方没有的崩溃 → 转发是唯一能全机器一致的选择。
//   * 其余 7 个：**自研**（驱动 API 直通，全部 dlsym）。
//     实测全部可观测点上「官方 runtime == 驱动直调」逐项一致（含错误码、
//     出参写入语义、崩溃路径的对称性）。
//
// ⚠ **注释风格的一条硬约束（PM 已实测的坑）** ───────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义，且**不区分注释与代码**。注释里独占一行的完整
// 签名会被误判成已实现 → 弱符号兜底桩不再生成 → 产物缺符号。
// 所以本目录只用 // 行注释，且注释里绝不写「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_MEMORY_EXTERNAL_MEMORY_H_
#define OPENCUDA_LIBCUDART_MEMORY_EXTERNAL_MEMORY_H_

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目**自研**（驱动直通）的「外部内存/信号量」符号被调用的次数（**只读**）。
//
// ⚠ 不含 cudaImportExternalMemory —— 它是**显式转发**（走转发层计数，
//   forwarded=1），不走本地路径。
// ⚠ **单元测试取不到这个钩子**（实测事实，与 test_cudart_device_properties.cc
//   末尾的说明一致）：它是 C++ mangled 名，产物的版本脚本只导出
//   cuda* / __cuda* / opencuda_* → 不导出它；测试二进制也不链接产物。
//   单测证明「本地路径」用的是：① 产物里符号是强定义 T（不是弱桩 W）；
//   ② 官方/我们两侧并排比对同码同出参。钩子保留是为与 ipc_p2p.h 的
//   IpcP2PLocalCallCount 同一模式（将来若有直接链接产物的测试框架可用）。
uint64_t ExternalMemoryLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_MEMORY_EXTERNAL_MEMORY_H_
