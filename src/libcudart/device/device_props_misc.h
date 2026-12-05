// OpenCuda · libcudart · device · 零散设备能力（SA-0047 · 阶段 2 批次 E3m）
//
// 任务：T-m7-device-props-misc-and-symbol-lookup · SA-0047
//
// ── 本文件负责的 11 个符号（**9 自研 + 2 显式转发**）──────────────────────────
//
//   【自研 · 驱动直通】9 个：
//     cudaDeviceGetTexture1DLinearMaxWidth   cuDeviceGetTexture1DLinearMaxWidth
//     cudaDeviceGetGraphMemAttribute         cuDeviceGetGraphMemAttribute
//     cudaDeviceSetGraphMemAttribute         cuDeviceSetGraphMemAttribute
//     cudaDeviceGraphMemTrim                 cuDeviceGraphMemTrim
//     cudaDeviceGetHostAtomicCapabilities    cuDeviceGetHostAtomicCapabilities
//     cudaDeviceGetNvSciSyncAttributes       cuDeviceGetNvSciSyncAttributes
//     cudaDeviceFlushGPUDirectRDMAWrites     cuFlushGPUDirectRDMAWrites
//     cudaDeviceRegisterAsyncNotification    cuDeviceRegisterAsyncNotification
//     cudaDeviceUnregisterAsyncNotification  cuDeviceUnregisterAsyncNotification
//
//   【显式转发】2 个：cudaGetSymbolAddress / cudaGetSymbolSize
//     —— 依赖 runtime **内部**的 fat binary 登记表（SA-0050 B 组已判、本批复核），
//        驱动侧**没有**任何等价物。理由写在 .cc 的函数头注释里。
//
// ⚠️ **与任务书 §二.2 的出入（本 Agent 独立复核后修正，PM 需知）**：
//   任务书把上面第 7/8/9 三个（flush / register / unregister）也归进「B 组 ·
//   驱动没有对应 API」。**实测不成立** —— 驱动 `libcuda.so.1` 里这三个符号
//   **都有 `T` 导出**（后两个同名；flush 的名字少一个 "Device"）。
//   证据 + 逐错误码对照见 docs/reports/surface/SA-0047.md §三。
//   → 本批实际是 **9 自研 + 2 转发**，不是任务书写的 6 + 5。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、为什么走「驱动直通」而不是转发（与 SA-0046 同一套判据）
// ════════════════════════════════════════════════════════════════════════════
//
//   * 驱动导出表里有对应符号（`nm -D` 实测，见报告 §三）；
//   * **runtime 与驱动的枚举值逐值相同**（编译期 static_assert 钉死 + 运行期
//     实测同码）：cudaGraphMemAttr 0..3 == CU_GRAPH_MEM_ATTR 0..3；
//     flush 的 target/scope 0/100/200 两侧一致；cudaAtomicOperation 0..12 ==
//     CU_ATOMIC_OPERATION 0..12；
//   * **逐错误码对照 100% 一致**（报告 §四）：graph mem 17/17、NvSci 11/11、
//     atomic 12/13（唯一那格 count=14 由我们自查）、async 5/5、flush 10/10；
//   * 驱动直通**不依赖转发层**（不需要 OPENCUDA_REAL_LIB_DIR / 官方改名副本）
//     → 「框架跑在我们上面」时这些符号**真的经过我们的代码**，而不是又转回官方
//     —— 这正是阶段 2 的意义。
//
// ⚠ 驱动符号**全部 dlsym** —— 构建期绝不链接 libcuda.so.1（那会给产物新增
//   `NEEDED libcuda.so.1` → 违反 ADR-002）。做法与 device_properties.cc /
//   ipc_p2p.cc 相同：运行时 dlopen("libcuda.so.1")（**库名**，不是绝对路径）
//   + dlsym，缓存一次。
//
// ⚠ **每个公开入口都要先调 `EnsureDriverInitialized()`**（ISSUE-0001）：
//   本符号可能是进程的第一个 CUDA 调用，驱动未初始化时驱动 API 会回 3。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、`cudaDeviceGetTexture1DLinearMaxWidth` 为什么要**自己校验 desc**
// ════════════════════════════════════════════════════════════════════════════
//
// runtime 收 `const cudaChannelFormatDesc*`（x/y/z/w 位数 + f 类型），
// 驱动收 `CUarray_format` + `numChannels` 两个参数 → 中间需要一张映射表。
//
// ⚠ **这张表不能只用来「翻译」，还必须复刻 runtime 的校验**：实测驱动**不**
//   校验 desc（它根本没有 desc 概念），且对某些组合给出与 runtime **不同**的码
//   （例：3 通道 → 驱动 1 / runtime 20；全 0 desc → 驱动 0 / runtime 20）。
//   → 我们必须在调驱动之前自己判，判不过直接回 `cudaErrorInvalidChannelDescriptor`。
//
// 实测规则（kind ∈ {Signed, Unsigned, Float} 这三类**有公开文档**的）：
//   ① 非零通道必须构成 (x,y,z,w) 的**前缀**，长度 ∈ {1, 2, 4}（**3 不行**）；
//   ② 存在的通道位数必须**全相等**；
//   ③ 位数 ∈ {8, 16, 32}；Float 只允许 {16, 32}（8 位浮点无意义 → 20）。
//
// ⚠ **kind ≥ 4 的映射表 → 已按 PM 决策 (b) 实现（2026-12-05）**：
//   实测（完整扫描 kind 0..40 × bits 0..64 × 16 种通道掩码）发现 kind 4..30
//   的**每个** kind 恰好只接受**一格**，且**与 kind 名字完全对得上**
//   （X1→1 通道、X2→2、X4→4、BC4→1、BC5→2、BC6H→3、BC7→4、NV12→3）；
//   kind=3（None）与 kind≥31（含 UnsignedNormalized1010102）**一格都不接受**。
//   **PM 决策 (b)：照抄这张实测表**（理由：契约是行为兼容；净室禁的是复制实现
//   而非复制可观测行为；版本锁定；不照抄会在差分里留不一致）。
//   表 = `kNormalizedKindCells`（.cc 里，27 行），完整推导见报告 §八。
//   ⚠️ **更正**：早先报告说这张表「与公开文档矛盾 / 是官方内部表的下标错位」
//   —— **那是错的**（我把 `cudaChannelFormatKind` 的枚举名记错了）。
//   照 driver_types.h 原文重排后**没有错位**，这张表就是官方文档描述的行为本身。

//
// ════════════════════════════════════════════════════════════════════════════
// 三、注释风格的一条硬约束（PM 已实测的坑，与 device_properties.h 同）
// ════════════════════════════════════════════════════════════════════════════
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义，**不区分注释与代码** → 注释里独占一行的完整签名
// 会被误判成「已实现的强定义」。所以本文件只用 // 行注释，且注释里绝不写
// 「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_DEVICE_DEVICE_PROPS_MISC_H_
#define OPENCUDA_LIBCUDART_DEVICE_DEVICE_PROPS_MISC_H_

#include <cstdint>

extern "C" {

// 本批 **9 个自研符号**（驱动直通）被调用的次数（**只读**观测钩子）。
//
// ⚠ cudaGetSymbolAddress / cudaGetSymbolSize **不走**这个钩子 —— 它们是纯转发
//   （OPENCUDA_FORWARD_CUDA 自带 forwarded=true 的打点，混进来会让「本地路径」
//    判据失真；与 SA-0043 的 async_ptsz 钩子同一口径）。
//
// 为什么需要它：驱动直通与转发的返回值/出参完全一样，光看结果无法区分走的是
// 哪条路 → 单测用它证明「走的是本地路径」。
// 命名走 `opencuda_cudart_*` 前缀 → 被 carriers.toml 的 hook_patterns 放行、
// **会被版本脚本导出**（与 SA-0046 的 C++ mangled 钩子不同，那个导出不了）。
uint64_t opencuda_cudart_device_props_misc_local_count();

}  // extern "C"

#endif  // OPENCUDA_LIBCUDART_DEVICE_DEVICE_PROPS_MISC_H_
