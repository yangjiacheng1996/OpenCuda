// OpenCuda · libcudart · device · 设备属性查询（cudaGetDeviceProperties + cudaChooseDevice）
//
// 任务：T-m7-cuda-get-device-properties · SA-0046（阶段 2 批次 E3p）
//
// ── 本文件负责的 2 个符号（**形态不同**）────────────────────────────────────────
//
//   cudaGetDeviceProperties —— 把一台设备的全部能力填进调用方的 cudaDeviceProp
//                              （**自研 · 驱动直通**：cuDeviceGetAttribute 等逐字段拼）
//   cudaChooseDevice        —— 按「期望的 cudaDeviceProp」挑最匹配的设备号
//                              （**显式转发** · PM 决策 (b)：官方打分算法单卡无法反推、
//                              任何自研在多卡上都是猜。详见 .cc 该函数头注释）
//
// 官方声明在 CUDA 13.0 的 cuda_runtime_api.h（cudaGetDeviceProperties 在 1299 行、
// cudaChooseDevice 在 1584 行；只抄声明不抄实现，AGENTS.md §7.2 净室）。本文件
// **不复写**那两条原型 —— 一来头文件已随 toolkit 提供，二来避免
// tools/forward/gen_forwarders.py 的行扫描把「注释里的完整签名」误判成强定义。
//
// ════════════════════════════════════════════════════════════════════════════
// 一、为什么必须「自己拼」（驱动侧没有一站式 API）
// ════════════════════════════════════════════════════════════════════════════
//
// 驱动侧**没有**能直接填 cudaDeviceProp 的 API：
//   * cuDeviceGetProperties 填的是**老结构 CUdevprop**（字段远少于 cudaDeviceProp）
//     且 __CUDA_DEPRECATED → **不能用**（docs/reports/stage2-batches.md §4.1）；
//   * 没有 cuChooseDevice → 而 cudaChooseDevice 的官方「最佳匹配」打分未公开、单卡
//     无法反推 → PM 决策 (b)：**cudaChooseDevice 保持显式转发**（不自研，见 .cc 函数头注释）。
// → 主路径 = **cuDeviceGetAttribute 逐个查** + cuDeviceGetName + cuDeviceGetUuid_v2
//   + cuDeviceTotalMem_v2 + 少量换算（任务书 §二 / §8.1）。
//
// ── 为什么走「驱动直通」而不是复用 runtime 的 cudaDeviceGetAttribute ─────────
//
// 任务书 §四把 cudaDeviceGetAttribute（已是 T）列为可复用前置。本实现**改走驱动
// 直通**（dlsym cuDeviceGetAttribute），理由（已实测复核，见 .cc §二）：
//   * **runtime 属性枚举与驱动属性枚举逐值相同**：cudaDeviceAttr 的 137 个取值，
//     在 CUdevice_attribute 里**每一个都有同值的项**（静态比对 cuda.h + driver_types.h；
//     运行时再核：1..147 逐个 cuDeviceGetAttribute 与 cudaDeviceGetAttribute 取值
//     **147/147 相同**）→ 用驱动号查与用 runtime 号查**结果完全一致**；
//   * **自洽**：驱动直通不依赖转发层 / 官方改名副本是否就位 → 本符号在「框架跑在
//     我们上面」的终局里**真的经过我们的实现**（而不是又转回官方）。
// → 两条路结果相同（已实测），取**自洽**的那条。
//
// ⚠ 驱动 API 全部 dlsym —— 构建期绝不链接 libcuda.so.1（那会给产物新增
//   `NEEDED libcuda.so.1` → 违反 ADR-002）。做法与 ipc_p2p.cc / graph_capture_chain.cc
//   相同：运行时 dlopen("libcuda.so.1")（**库名**，不是绝对路径）+ dlsym，缓存一次。
//
// ════════════════════════════════════════════════════════════════════════════
// 二、cudaDeviceProp 的字段来源（**逐个**，详见 .cc 与 docs/reports/surface/SA-0046.md）
// ════════════════════════════════════════════════════════════════════════════
//
// cudaDeviceProp 在 driver_types.h:2467-2562（CUDA 13.0），sizeof = **1008** 字节。
// 字段来源分四类（每类的完整「字段 → 来源」表在 docs/reports/surface/SA-0046.md）：
//
//   【特殊 API】 name ← cuDeviceGetName · uuid ← cuDeviceGetUuid_v2 ·
//                totalGlobalMem ← cuDeviceTotalMem_v2
//   【直接查属性】 其余 ~85 个标量 / 数组字段 ← cuDeviceGetAttribute（cudaDevAttr 号
//                与 CU_DEVICE_ATTRIBUTE 号逐值相同，见上）
//   【恒定 0】   luid[8] / luidDeviceNodeMask（非 Windows 平台未定义 → 官方填 0）·
//                unifiedFunctionPointers（**无对应属性**，官方本机实测填 0 → 我们留 0，
//                这是**已知限制**：若别的机器官方填非 0，我们会与官方不一致；无属性可查）
//   【不写】     reserved[56]（官方**不写**它 —— 实测：结构体预填 0xAA 后官方调用，
//                偏移 784..1007（= reserved）仍是 0xAA）→ 我们同样**不写**，逐字节对齐
//
// ⚠ 与任务书 §8.2 示例表的两处出入（已按真实头文件修正，任务书要求「必须复核」）：
//   * 任务书举例的 `clockRate`(13) / `memoryClockRate`(36) **字段在 CUDA 13.0 的
//     cudaDeviceProp 里不存在**（属性号存在，但结构体没有对应字段）→ 不填；
//   * 任务书写的 `globalMemoryBusWidth`(37) 在结构体里叫 **`memoryBusWidth`**（同属性 37）。
//
// ════════════════════════════════════════════════════════════════════════════
// 三、注释风格的一条硬约束（PM 已实测的坑）
// ════════════════════════════════════════════════════════════════════════════
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描 src/libcudart/
// 下的强定义。它**不区分注释与代码** —— 块注释里独占一行的完整签名会被误判成
// 「已实现的强定义」→ 弱符号兜底桩不再生成 / 或重复生成 → 产物缺符号或冲突。
// 所以本文件只用 // 行注释，且注释里绝不写「独占一行的完整签名」。

#ifndef OPENCUDA_LIBCUDART_DEVICE_DEVICE_PROPERTIES_H_
#define OPENCUDA_LIBCUDART_DEVICE_DEVICE_PROPERTIES_H_

#include <cstdint>

namespace opencuda {
namespace cudart {

// 本项目自研的 **cudaGetDeviceProperties**（驱动直通）被调用的次数（**只读**观测钩子）。
//
// ⚠ cudaChooseDevice **不走**这个钩子 —— 它按 PM 决策 (b) 保持显式转发
//   （OPENCUDA_FORWARD_CUDA 自带「转发」打点，coverage 记 forwarded=true）。
//
// 用途：单元测试可用它证明「走的是本地路径（驱动直通）」而不是「转发给官方」——
// 两条路径的返回值与出参完全一样，光看结果无法区分（与 ipc_p2p.cc 的
// IpcP2PLocalCallCount 同一思路）。⚠ 但该钩子是 C++ mangled 名，产物版本脚本
// （只导出 cuda* / __cuda* / opencuda_*）**不导出**它 → 实际单测 dlsym 不到
// （与 ipc_p2p 的钩子同病）。本地路径改由「符号绑定是 T + OwnerPathOf 两侧来自
// 不同文件」证明（见 test_cudart_device_properties.cc）。
uint64_t DevicePropertiesLocalCallCount();

}  // namespace cudart
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_DEVICE_DEVICE_PROPERTIES_H_
