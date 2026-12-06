// OpenCuda · 转发层 · 名称级转发桩的运行时支撑（SA-0083）
//
// ── 为什么需要「名称级」桩 ──────────────────────────────────────────────────
//
// `docs/callgraph/full_surface.csv`（SSOT-2）里有 148 个 `binding=missing`
// 符号：官方库导出它们，但**没有任何 typed 公开声明**（SA-0080 调研结论：
// 官方文档 / 公开头文件 / 调用方源码三层穷尽，A 类 = 0）。typed 桩生成器
// 为它们产不出桩（没有声明可抄）→ 我们的产物导出面有缺口 → 带**版本化引用**
// 的消费者（实测：pip 的 libcusolver.so.12 引用
// `cublasSetEnvironmentMode@libcublas.so.13`）对着我们的替换库会
// **加载期失败**（undefined symbol）。
//
// 机制（先例：TF XLA `stub.bzl`/`cublasLt_stub.cc` 的汇编蹦床 + dlsym 按名
// 转发；cuda-for-intel `stubs.rs` 的生成式桩 —— 见 SA-0080 §1.3/§5.3）：
// **只按名称转发**。dlsym 按名解析官方改名副本；蹦床按名导出、按名跳转。
//
// ⚠️ 净室红线（AGENTS.md §7.2）：本机制**只用符号名称**（名称来源 =
// 官方导出表 = 项目自有 SSOT `full_surface.csv`），**绝不猜测参数/返回类型**
// —— 所以桩没有 C 签名，蹦床也不碰任何参数寄存器：x86_64 SysV 下
// rdi/rsi/rdx/rcx/r8/r9 + xmm0-7 + 栈参数**原样透传**，返回值原样透传。
// 这是「无签名也能安全转发」的唯一 ABI 干净做法（TF 同构）。
//
// ── 分工 ────────────────────────────────────────────────────────────────────
//
//   * `tools/forward/gen_forwarders.py`（名单驱动，读 full_surface.csv 的
//     missing 行）在每个产物的生成 .cc 里产出：
//       - 每符号一个指针槽 `extern "C" void* opencuda_ns_slot_<sym>`；
//       - 每符号一个蹦床（本文件的宏）；
//       - 一个加载期构造器，调本文件的 `NameStubResolveAll`  eagerly 解析。
//   * 本头文件提供：回退值约定（`NameStubFallbackForLibrary`）、
//     条目表（`NameStubEntry`）、批量解析（`NameStubResolveAll`）、
//     蹦床宏（`OPENCUDA_NAMESTUB_TRAMPOLINE_X86_64`）。
//
// ── 解析时机：eager（产物加载期一次）───────────────────────────────────────
//
// typed 桩是**懒**解析（首次调用时 dlsym）；名称级桩刻意选**eager**：
// 蹦床路径上不做任何调用（零寄存器保存/恢复 = ABI 绝对干净），代价是
// 解析发生在加载期。解析失败（改名区没准备 / 官方库缺符号）→ 槽保持空 →
// 桩返回回退值（见下）并留日志（`ResolveSymbolInLibrary` 内部已打）。
// **已知限制**：加载期解析失败后不重试（部署错误应在构建/集成阶段暴露，
// 不是运行期自愈的场景；typed 桩同样不会在缺库时变出实现）。
//
// ── 计数（覆盖率探针）──────────────────────────────────────────────────────
//
// 蹦床**不打点**（RecordCall 需要一次函数调用 → 会破坏「零寄存器改动」）。
// 名称级桩的调用次数不进 coverage.csv 的 calls —— 这批符号本来就没有调用图
// 记录（missing = 从未被实测调用图采到），口径一致。

#ifndef OPENCUDA_FORWARD_NAMESTUB_H_
#define OPENCUDA_FORWARD_NAMESTUB_H_

#include <cstddef>
#include <cstring>

#include "opencuda/opencuda_forward.h"

namespace opencuda {
namespace forward {

// ── 回退值约定（SA-0083 验证 3）────────────────────────────────────────────
//
// 真库缺符号 / 尚未解析时，桩返回什么。**按库约定**，绝不返回 0：
//
//   cublas / cublasLt → CUBLAS_STATUS_INTERNAL_ERROR = 1
//                       （TF cublasLt_stub.cc 解析失败时的回退值，先例）
//   cudnn             → CUDNN_STATUS_NOT_INITIALIZED = 1
//                       （cuDNN 惯例：库没就绪时报「未初始化」而非伪造成功）
//   libcudart         → cudaErrorSymbolNotFound = 500
//                       （与 typed 桩的 ForwardFailure 一致，见
//                        forward_dispatch.h —— 同一语义同一码）
//   未知库            → 1（保守非零；理论上不可达：生成器只为已知库产桩）
//
// ⚠️ 这份表与 gen_forwarders.py 的 `_NAMESTUB_FALLBACK` **必须保持同步**
// （生成器把数值直接烧进蹦床的 `mov $imm, %eax`，那里是展开点）。
inline long NameStubFallbackForLibrary(const char* library) {
  if (library == nullptr) {
    return 1;
  }
  if (std::strcmp(library, "cublas") == 0 || std::strcmp(library, "cublasLt") == 0 ||
      std::strcmp(library, "cudnn") == 0) {
    return 1;  // CUBLAS_STATUS_INTERNAL_ERROR / CUDNN_STATUS_NOT_INITIALIZED
  }
  if (std::strcmp(library, "libcudart") == 0) {
    return 500;  // cudaErrorSymbolNotFound
  }
  return 1;  // 未知库：保守非零（不伪造成功）
}

// 一个名称级桩的解析条目：去哪个库（库标识）、按什么名字（symbol）、
// 填进哪个指针槽（蹦床从这里读）。
struct NameStubEntry {
  const char* library;  // 库标识（"cublas"），不是 soname
  const char* symbol;   // 符号名（唯一允许使用的信息 —— 净室）
  void** slot;          // 指针槽（extern "C" void* 变量）
};

// 批量解析（产物加载期的构造器调用；单元测试在造好环境后手动调用）。
//
// 解析走**既有**转发层（ResolveSymbolInLibrary → 改名副本 + 归属自检 +
// 缓存），不新增任何 dlopen 路径 —— 「不改现有转发语义」（任务书 §二.2）。
// 失败语义：槽保持 nullptr（蹦床随后返回回退值）；失败原因已由
// ResolveSymbolInLibrary / ForwardLibrary 打日志，这里不重复打。
inline void NameStubResolveAll(const NameStubEntry* entries, std::size_t count) {
  if (entries == nullptr) {
    return;
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (entries[i].slot == nullptr || entries[i].symbol == nullptr ||
        entries[i].library == nullptr) {
      continue;
    }
    *entries[i].slot = ResolveSymbolInLibrary(entries[i].library, entries[i].symbol);
  }
}

}  // namespace forward
}  // namespace opencuda

// ── 蹦床宏（x86_64 SysV）───────────────────────────────────────────────────
//
// 每个名称级桩 = 一次宏调用，展开成「**槽声明 + 指针槽定义 + 蹦床**」，
// 完全自包含（C++ 侧不需要另外写任何东西）：
//
//     extern "C" { extern void* <slot>; }   ; 槽的纯声明（extern 关键字
//                                            ;   缺了它 GCC 会发暂定定义，
//                                            ;   与下面的 asm 定义撞名）
//     .data
//     <slot>:  .quad 0            ; 指针槽，初始为空（= 未解析）
//     .text
//     <sym>:
//       lea    <slot>(%rip), %rax   ; 取指针槽地址
//       mov    (%rax), %rax         ; 加载已解析的真函数指针
//       test   %rax, %rax           ; 解析成功了吗？
//       je     <miss>               ; 没有 → 回退路径
//       jmp    *%rax                ; 有 → **尾跳**（寄存器/栈一个都不碰）
//     <miss>:
//       mov    $<fallback>, %eax    ; 回退值（按库约定，见上方函数）
//       ret
//
// ABI 要点：
//   * 整条路径**没有 call / push / pop** → rsp 与全部参数寄存器
//     （rdi..r9 / xmm0-7 / 栈参数）原样穿过 → 对真函数而言，调用方
//     与真函数之间的 ABI 约定**零介入**；
//   * 尾跳（jmp *%rax）而非 call → 真函数的返回值/栈帧布局与直调一致；
//   * 回退路径只写 %eax（状态码类 API 的返回值宽度），**绝不伪造 0**；
//   * 符号名经 #sym / #slot **字符串化**进入汇编 → 预处理器宏（如
//     cublas_v2.h 的 V1→V2 兼容宏）**不可能**改写桩的导出名（SA-0077 的
//     宏碰撞问题对名称级桩天然免疫）。
//
// **弱符号（.weak）**：名称级桩与 typed 桩同属「自动生成 + 只转发」→
// 弱定义（PM 拍板 2026-12-06，W 归类）：① full_surface.csv 的 W =
// 「自动生成桩转发官方」是诚实标签（T 保持「手写强定义」的含金量）；
// ② 与 typed 弱桩契约一致 —— 未来若出现强实现，链接期自动覆盖；
// ③ 「永久只转发」先例（__cudaRegisterHostVar 等）同为 W + notes。
// ⚠️ 版本化引用（sym@节点）× 弱定义的绑定组合已实测闭环（SA-0083 报告
// §7：pip libcusolver 的 cublasSetEnvironmentMode@libcublas.so.13 对着
// 我们的弱定义 dlopen 成功且解析到本产物）。若未来平台/链接器行为变化
// 导致解析失败 → 回退强定义（去掉 .weak 一行）—— 暗雷优先于归类纯洁性。
//
// ⚠️ 仅实现 x86_64（本项目唯一构建目标：WSL2 Ubuntu x86_64，AGENTS.md
// §8.2）。其它架构下**响亮失败**（#error），不静默降级 —— 缺蹦床的产物
// 会在链接期才暴露，越晚越贵。
#if defined(__x86_64__) && !defined(__ILP32__)

#define OPENCUDA_NAMESTUB_TRAMPOLINE_X86_64(sym, slot, fallback)               \
  extern "C" { extern void* slot; }                                            \
  __asm__(                                                                     \
      ".data\n"                                                                \
      ".local " #slot "\n"                                                    \
      #slot ":\n"                                                             \
      "  .quad 0\n"                                                           \
      ".text\n"                                                               \
      ".globl " #sym "\n"                                                     \
      "  .weak " #sym "\n"                                                    \
      ".type " #sym ", @function\n"                                           \
      #sym ":\n"                                                              \
      "  lea " #slot "(%rip), %rax\n"                                         \
      "  mov (%rax), %rax\n"                                                  \
      "  test %rax, %rax\n"                                                   \
      "  je  .LocNameStubMiss_" #sym "\n"                                     \
      "  jmp *%rax\n"                                                         \
      ".LocNameStubMiss_" #sym ":\n"                                          \
      "  mov $" #fallback ", %eax\n"                                          \
      "  ret\n"                                                               \
      ".size " #sym ", .-" #sym "\n")

#else  // 非 x86_64：响亮失败（见上方注释）

#error "OpenCuda 名称级转发桩：蹦床目前只实现 x86_64（SA-0083）。其它架构需要单独的蹦床实现 —— 不允许静默降级（缺蹦床 = 缺导出符号 = 消费者加载期失败）。"

#endif  // __x86_64__

#endif  // OPENCUDA_FORWARD_NAMESTUB_H_