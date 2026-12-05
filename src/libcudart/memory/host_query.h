// OpenCuda · libcudart · memory · host 指针查询（2 个符号）
//
// 任务：T-m7-external-memory-host-query · SA-0052（阶段 2 批次 E4）
//
// ── 本文件负责的 2 个符号 ───────────────────────────────────────────────────
//
//   cudaHostGetDevicePointer   cudaHostGetFlags
//
// 官方声明见 CUDA 13.0 的 `cuda_runtime_api.h`（5052/5074 行）。
// 驱动对应物：`cuMemHostGetDevicePointer`（cuda.h:98 #define 到 _v2）与
// `cuMemHostGetFlags`（cuda.h:8986，无版本宏）。
//
// ── 实现方式：自研（驱动直通）──────────────────────────────────────────────
//
// 实测（2026-12-05 · WSL · 五类输入 × 官方 vs 驱动直调，见
// docs/reports/surface/SA-0052.md §五）**唯一**的差异点：
//
//   pHost == NULL 时：官方返回 1 且**不写** *pDevice；
//                     驱动返回 1 且把 *pdptr **写 0**。
//
// → cudaHostGetDevicePointer 加一个「pHost == NULL 先判」的前置检查即可
//   与官方逐字一致；其余全部路径（含失败时官方写 NULL 出参的行为）
//   驱动直调逐项一致 → 纯透传。
//
// cudaHostGetFlags 五类输入 + pFlags NULL 全部逐项一致（失败时两侧都不写
// 出参）→ 纯透传，连前置检查都不需要。
//
// ⚠ **注释风格的一条硬约束（PM 已实测的坑）** ───────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义，且**不区分注释与代码**。注释里独占一行的完整
// 签名会被误判成已实现 → 弱符号兜底桩不再生成 → 产物缺符号。
// 所以本目录只用 // 行注释，且注释里绝不写「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_MEMORY_HOST_QUERY_H_
#define OPENCUDA_LIBCUDART_MEMORY_HOST_QUERY_H_

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自研（驱动直通）的 host 查询符号被调用的次数（**只读**观测钩子）。
//
// ⚠ **单元测试取不到这个钩子**（实测事实，与 test_cudart_device_properties.cc
//   末尾的说明一致）：C++ mangled 名，产物版本脚本不导出；测试二进制不链接
//   产物。单测证明「本地路径」靠：① 符号是强定义 T；② 两侧并排比对同码同
//   出参。钩子保留与 ipc_p2p.h 同一模式。
uint64_t HostQueryLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_MEMORY_HOST_QUERY_H_
