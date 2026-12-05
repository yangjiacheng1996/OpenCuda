// OpenCuda · libcudart · error · 「日志族：cudaLogs*」（5 个符号）
//
// 任务：T-m7-logs-family · SA-0070 · 阶段 2 **收尾批**
// （libcudart 最后 5 个没有记录原因的 W；做完后 stage-2 收尾。）
//
// ── 本文件负责的 5 个符号 ─────────────────────────────────────────────────────
//
//   cudaLogsRegisterCallback    cudaLogsUnregisterCallback    cudaLogsCurrent
//   cudaLogsDumpToFile          cudaLogsDumpToMemory
//
// 官方声明见 CUDA 13.0 的 cuda_runtime_api.h:9378-9461（只抄声明，不抄实现）。
// 5 个原型**不在本文件复写**（避免 tools/forward/gen_forwarders.py 的行扫描把
// 注释里的完整签名误判成「已实现的强定义」—— 见 library_family.h 的说明）。
//
// ── 实现方式：**纯驱动直通**（零转换、零守卫、零兜底 —— 三轮探针钉死）──────
//
// 驱动侧有 5 个同名基名的对应物（cuLogs*，libcuda.so.1 导出表 nm -D 实测全 T，
// 无 _v2 / 版本后缀；cuda.h:25317-25400 原型逐字核对）→ 5 个符号全部直通：
//
//   * 句柄与迭代器两侧**同类型**（cudaLogsCallbackHandle == CUlogsCallbackHandle，
//     同为 struct CUlogsCallbackEntry_st*；cudaLogIterator == CUlogIterator，
//     同为 unsigned int —— driver_types.h:4093-4094 与 cuda.h:25302-25304 逐字
//     核对，static_assert 钉死）→ 零转换直传；
//   * 错误码逐项一致（SA-0070.md §四/§五 **主进程**实测）：成功 0 / 非法参数
//     1 / flags 两侧都不校验（文档说「must be 0」但 flags=1 也回 0）→ 直通
//     天然同码，零守卫；
//   * **unregister 的 stale 句柄：官方与驱动同崩**（sig=11，apt 与 dlopen 两种
//     装载、20/20 复现）→ 官方实现 ≈ 纯直通 → 我们也直通（与 SA-0067 悬空
//     句柄「三方同崩」的结论同形）。崩溃路径按 §9.2.1 第 3 条不进单测/差分。
//
// ⚠ **本批最大的坑（三轮探针的教训，SA-0070.md §五/§八 坑 #1）**：前两轮探针
//   在 **fork 子进程**里测到「官方对 stale 句柄安全回 3、对 NULL 回 3」——
//   第三轮（probe4/5/6，独立**主进程**）推翻：官方对 stale **崩**、对 NULL 回
//   **1**（与驱动一致）。fork 后驱动内部状态不完整（缺线程/锁状态）→ 代码
//   路径改变 → **「假安全」伪影**。驱动内部状态（日志/回调注册表）相关的
//   测量**必须用独立主进程**，fork 子进程的结论一律不可信。
//
// ── 「无日志」行为（实测，SA-0070.md §三）────────────────────────────────────
//
//   * 日志系统**默认开**：不需要任何环境变量，runtime API 出错就会进日志缓冲
//     并触发已注册回调（实测：cudaSetDevice(999) → 回调被调 1 次、level=ERROR、
//     消息非空）；CUDA_LOG_FILE 只控制「打印到哪里」（公开文档 §5.2.5.1），
//     不控制缓冲；
//   * 无日志时：Current 回 0（迭代器 = 缓冲条目计数，从 0 起）；
//     DumpToMemory 回 0 且 *size=0；DumpToFile 回 0 且创建空文件；
//   * 迭代器**自动前进**：从 it 起 Dump 后 it 前进到本次读到的最后一条之后
//     （实测 P5：delta 恰为新增条目数）。
//
// ── 驱动 API 全部 dlsym（硬约束，与 library_family.cc 相同）─────────────────
//
// 构建期**绝不**引用 cuLogs* —— 那会给产物新增 NEEDED libcuda.so.1（ADR-002）。
// 运行时 dlopen("libcuda.so.1") + dlsym，进程内只解析一次；每个入口单独判空。
// 每个驱动直通入口先调 EnsureDriverInitialized（ISSUE-0001 的固定约束；
// 实测 cuInit 之前 cuLogsCurrent/cuLogsRegisterCallback 都回 3 —— SA-0070.md §六）。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）───────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号。所以本文件只用 // 行注释，且注释里绝不写
// 「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_ERROR_LOGS_FAMILY_H_
#define OPENCUDA_LIBCUDART_ERROR_LOGS_FAMILY_H_

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自己的「日志族」实现被调用的次数（**只读**观测钩子）。
//
// 用途：单元测试用它证明「走的是本地路径（驱动直通）」而不是「转发给官方」
// —— 与 library_family.h 的 LibraryFamilyLocalCallCount 同一思路。
//
// ⚠ 计数口径：5 个入口各 +1（一次调用只经过一个入口，无变体叠加）。
uint64_t LogsFamilyLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_ERROR_LOGS_FAMILY_H_
