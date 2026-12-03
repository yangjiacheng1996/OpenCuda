// OpenCuda · libcudart · runtime · 旧版纹理 API 的通道描述符构造（原生实现）
//
// 任务：T-m3-runtime-missing-8 · SA-0030
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   cudaCreateChannelDesc —— 构造 struct cudaChannelFormatDesc（**按值返回**）
//
// ── 官方声明（cuda_runtime_api.h:8888） ─────────────────────────────────────
//
//   extern __host__ struct cudaChannelFormatDesc CUDARTAPI
//       cudaCreateChannelDesc(int x, int y, int z, int w, enum cudaChannelFormatKind f);
//
// ⚠️ 注意两点：
//   1. **返回类型是结构体**（不是 cudaError_t）→ 转发层的 trampoline 模板
//      **不能**用它（结构体按值返回没法安全地转发）→ 这正是这个符号
//      「官方有、我们连兜底都没有」的原因之一；
//   2. 结构体是 **20 字节**（5 个 int）→ SysV x86-64 下按值返回走**内存**
//      （隐藏返回指针），不是走 rax。
//
// ── 结构体布局（driver_types.h:1169） ───────────────────────────────────────
//
//   struct cudaChannelFormatDesc {
//     int x;
//     int y;
//     int z;
//     int w;
//     enum cudaChannelFormatKind f;   // 在 C++ 里就是 cudaChannelFormatKind
//   };
//
// `enum cudaChannelFormatKind` 的取值（driver_types.h:1129-1163，节选）：
//   0 cudaChannelFormatKindSigned · 1 Unsigned · 2 Float · 3 None · 4 NV12 ·
//   5..16 各种 Normalized · 17..30 各种 BlockCompressed · 31 UnsignedNormalized1010102
//
// ── 官方实测行为（2026-12-03，官方 libcudart.so.13，CUDA 13.0） ─────────────
//
// **纯参数透传**：5 个字段逐一等于对应的入参，**不做任何校验、不做任何转换**：
//
//   cudaCreateChannelDesc(8, 8, 0, 0, 0)   → x=8  y=8  z=0  w=0  f=0
//   cudaCreateChannelDesc(0, 0, 0, 0, 0)   → x=0  y=0  z=0  w=0  f=0
//   cudaCreateChannelDesc(31,16,8,4,31)    → x=31 y=16 z=8  w=4  f=31
//   cudaCreateChannelDesc(-1,-2,-3,-4,1)   → x=-1 y=-2 z=-3 w=-4 f=1
//
// → 非法取值（负数、超范围的 f）**照单全收**，不报错。
//   这正是「纯结构体填充」这个符号的本质：**它不与 GPU 交互、不查设备、
//   不分配内存、没有任何副作用**（实测：调用前后运行时不产生任何状态变化）。
//
// ── 为什么可以原生实现 ──────────────────────────────────────────────────────
//
// 这是本批 8 个符号里**唯一一个**可以安全自研的：
//   * 行为完全由公开头文件的声明决定（5 个 int 填 5 个字段）；
//   * 没有任何隐藏状态、没有错误码、没有副作用；
//   * ABI 只依赖结构体布局 —— 而布局就写在公开头文件里，
//     并且我们**直接用官方头文件里的那个类型**（不自己重定义结构体），
//     所以布局必然一致（static_assert 只是把这条纪律显式化）。
//
// ⚠️ **注释风格的一条硬约束（PM 已实测的坑）**────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 // 行注释，且注释里绝不写「独占一行的完整签名」。

#include <cuda_runtime_api.h>

#include <cstddef>

#include "opencuda/opencuda_forward_template.h"

// 结构体布局的显式断言（§8.2「必要时 static_assert(sizeof(...))」）。
//
// ⚠️ 为什么这里能断言成功：类型本身来自**官方公开头文件**（driver_types.h），
//    我们没有重定义它 → 布局必然与官方一致。
static_assert(sizeof(cudaChannelFormatDesc) == 20,
              "cudaChannelFormatDesc 必须是 20 字节（5 个 int）；官方实测 sizeof=20");
static_assert(offsetof(cudaChannelFormatDesc, x) == 0, "x 必须在偏移 0");
static_assert(offsetof(cudaChannelFormatDesc, y) == 4, "y 必须在偏移 4");
static_assert(offsetof(cudaChannelFormatDesc, z) == 8, "z 必须在偏移 8");
static_assert(offsetof(cudaChannelFormatDesc, w) == 12, "w 必须在偏移 12");
static_assert(offsetof(cudaChannelFormatDesc, f) == 16, "f 必须在偏移 16");

// 构造通道描述符：5 个字段逐一透传，无副作用。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" struct cudaChannelFormatDesc cudaCreateChannelDesc(int x, int y, int z, int w, cudaChannelFormatKind f) {
  // 本地实现路径要手动打点（转发层即探针，AGENTS.md §6.2）。
  OPENCUDA_RECORD_LOCAL(cudaCreateChannelDesc);
  struct cudaChannelFormatDesc desc;
  desc.x = x;
  desc.y = y;
  desc.z = z;
  desc.w = w;
  desc.f = f;
  return desc;
}
