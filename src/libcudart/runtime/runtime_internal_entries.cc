// OpenCuda · libcudart · runtime · runtime 的**内部入口**（3 个 __cuda*）
//
// 任务：T-m3-runtime-missing-8 · SA-0030
//
// ── 本文件负责的符号 ────────────────────────────────────────────────────────
//
//   __cudaGetProcAddress        —— runtime 的符号查询入口
//   __cudaRegisterHostVar       —— runtime 内部：把托管内存里的 host 变量登记进表
//   __cudaRegisterUnifiedTable  —— runtime 内部：登记统一内存表
//
// ── 为什么它们是 `missing`（官方有、我们连兜底都没有） ────────────────────────
//
// **这三个符号在 CUDA 13.0 的公开头文件里 0 处声明**（PM 实测：toolkit 的
// include/ 与 pip 的 nvidia/cu13/include/ 全文搜索都没有）。
// 而转发兜底桩的生成器（tools/forward/gen_forwarders.py）**只能从公开头文件
// 解析签名** —— 解析不出来 → 既没有桩、也没有强定义 → `binding=missing`
// → 动态链接期就失败 → 任何用到它们的程序起不来。
//
// ── 关键事实（2026-12-03 实测，官方 libcudart.so.13，CUDA 13.0） ───────────
//
// 1. **CUDA 13.0 的整条栈里没有任何东西调用它们**：
//      * 全部官方 CUDA-X 库（libcublas / libcublasLt / libcusparse / libcurand /
//        libcusolver / libnpp*）的 `nm -D --undefined-only` 里**没有**这三个符号；
//      * 用 nvcc 真实编译的公开示例（cudaMallocManaged + __device__ 变量 +
//        cudaMemAdvise + kernel 启动，`-cudart shared`）的 UND 列表里
//        **也没有**这三个符号（只有 `__cudaRegisterVar` / `__cudaRegisterFunction` /
//        `__cudaLaunchKernel` 等那一族）。
//      * CUPTI 的回调表（cupti_runtime_cbid.h）里它们有 CBID（498 / 507 / 508），
//        说明 CUPTI **能**追踪它们 —— 但 CUPTI 是按**名字** dlsym 拿地址的，
//        不需要公开声明。
//    → 结论：它们是 runtime 的**历史内部入口**，CUDA 13.0 里无人调用。
//
// 2. **`__cudaGetProcAddress` 是官方的「空桩」**：它的 ELF 符号表条目显示
//    `st_size = 3` 字节 —— 一个 3 字节的函数只能是「把 eax 清零然后返回」
//    （`xor eax,eax; ret`），**不可能**写任何出参、不可能做任何计算。
//    行为验证（对官方改名副本直接调用，5 组不同参数形态）证实：
//      返回值**恒为 0**；出参指针**从未被写过**（哨兵值保持不变）。
//    → 原生实现「返回 cudaSuccess(0)、什么都不做」与官方**逐位一致**。
//
// 3. **`__cudaRegisterHostVar` / `__cudaRegisterUnifiedTable` 会解引用参数**：
//    用伪造的参数直接调用官方 → **SIGSEGV**（实测 1~8 个参数全部段错误）；
//    只有「全 NULL」的参数才安全返回。
//    → 说明**不能**用「猜出来的签名」去转发：签名一旦猜错，传过去的指针就是错的，
//      官方会往错误的地址写 → **破坏调用方的内存**（比 missing 更糟）。
//
// ── 因此这两个的转发方式：按「最多 12 个整数/指针参数」原样转发 ─────────────
//
// 我们**不知道**官方的参数个数与类型（公开头文件里没有声明）。
// 但 C/C++ 调用约定有一条硬事实：**被调方只读自己声明的那几个参数**，
// 多传的参数一定被忽略 → **多传无害，少传才危险**（被调方会读到未定义的
// 寄存器/栈槽）。
//
// 于是我们：
//   * 用**变参**（variadic）接收调用方的实参：第 1 个是具名参数（rdi），
//     后面 11 个用 va_arg 取 —— va_arg 在 SysV x86-64 下会依次取
//     rsi/rdx/rcx/r8/r9，再取调用方压栈的那几个（溢出区）；
//   * 再用**一个显式的 12 参数函数指针类型**转发给官方 —— 于是第 7 个及
//     以后的参数由我们**重新压栈**传给官方，位置与官方期望的完全一致。
//
// 12 这个上限的来由：同族的公开声明（crt/host_runtime.h 里的
// `__cudaRegisterVar` / `__cudaRegisterManagedVar` / `__cudaRegisterFunction`）
// 都是 **8 个参数**；12 留了 4 个的余量。官方若实际参数少于 8，多传的
// 由它自己忽略 → 无副作用。
//
// ⚠️ **这套转发【不覆盖】的情形（已知限制，写在这里以便将来复查）**：
//   * 官方参数**多于 12** 个 → 第 13 个及以后的参数我们传不过去；
//   * 官方参数里有 **浮点/向量**类型（在 xmm 寄存器里）→ 我们只转发整数寄存器。
//   两者都不可能发生于「登记一个 host 变量 / 一张统一内存表」这种接口，
//   但我们**不猜**：真出现时，正确做法是拿到公开声明后改回逐字对齐的原型。
//
// ⚠️ **注释风格的一条硬约束（PM 已实测的坑）**────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。它**不区分注释与代码** —— 注释里独占一行的
// 完整签名会被误判成「已实现的强定义」→ 弱符号兜底桩不再生成 →
// 产物里直接缺这个符号 → 框架链接期起不来。
// 所以本文件只用 // 行注释，且注释里绝不写「独占一行的完整签名」。

#include <cstdarg>
#include <mutex>

#include <cuda_runtime_api.h>

#include "opencuda/opencuda_forward_template.h"

namespace {

// 内部记账接口的转发类型：最多 12 个整数/指针参数。
//
// ⚠️ 这个类型**故意不写成官方的真实签名**（我们不知道）。
//    它只表达「最多 12 个整数/指针参数」这一个事实 —— 见上面的论证：
//    多传无害、少传危险。
using OpenCudaRuntimeInternalEntryFn = void (*)(
    unsigned long, unsigned long, unsigned long, unsigned long, unsigned long, unsigned long,
    unsigned long, unsigned long, unsigned long, unsigned long, unsigned long, unsigned long);

// 转发时最多收集的参数个数。
constexpr int kMaxForwardedArgs = 12;

// 观测钩子的计数（只读计数，不改行为；任务书 §4.4）。
//
// 用 mutex 保护（与 src/libcudart/cudnn/ 的观测钩子同一套做法）——
// 转发可能发生在任意线程上。
struct ForwardStats {
  std::mutex mutex;
  unsigned long long count = 0;
};

ForwardStats& ForwardStatsRef() {
  static ForwardStats* stats = new ForwardStats();
  return *stats;
}

// 把收集到的参数原样转发给官方的同名内部入口。
//
// 走转发层（ForwardCallInLibrary → dlopen 改名副本 + dlsym + 归属自检），
// **不能**直接调 `::__cudaRegisterHostVar` —— 那会落到我们自己的强符号上
// → 无限递归 → 栈溢出（AGENTS.md §5.3）。
void ForwardRuntimeInternalEntry(const char* symbol, unsigned long* args) {
  {
    ForwardStats& stats = ForwardStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.count;
  }
  ::opencuda::forward::ForwardCallInLibrary<OpenCudaRuntimeInternalEntryFn>(
      "libcudart", symbol,
      args[0], args[1], args[2], args[3], args[4], args[5],
      args[6], args[7], args[8], args[9], args[10], args[11]);
}

}  // namespace

// ── __cudaGetProcAddress ─────────────────────────────────────────────────────
//
// 官方实现是 3 字节的「清零并返回」空桩（见上面的实测记录），
// 恒返回 0 且不写任何出参 → 原生实现与之**逐位一致**。
//
// ⚠️ 声明成无参（void）：官方**忽略全部实参**，因此参数表不影响 ABI；
//    我们不声明一个「猜出来的」参数表。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudaError_t __cudaGetProcAddress(void) {
  OPENCUDA_RECORD_LOCAL(__cudaGetProcAddress);
  return cudaSuccess;
}

// ── __cudaRegisterHostVar ───────────────────────────────────────────────────
//
// runtime **内部记账**接口：把托管内存里的 host 变量登记进 runtime 的表。
// 我们**不复刻**这张表（复刻不了 = 静默改变行为，比转发更糟）→ 内部转发官方。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" void __cudaRegisterHostVar(unsigned long a0, ...) {
  // 收集调用方的实参：第 1 个是具名参数（rdi），其余用 va_arg 取。
  // SysV x86-64 下 va_arg 的顺序与实参的传递顺序一致：
  //   rsi / rdx / rcx / r8 / r9，再往后取**调用方压栈**的那几个（溢出区）。
  unsigned long args[kMaxForwardedArgs];
  args[0] = a0;
  va_list ap;
  va_start(ap, a0);
  for (int i = 1; i < kMaxForwardedArgs; ++i) {
    args[i] = va_arg(ap, unsigned long);
  }
  va_end(ap);
  ForwardRuntimeInternalEntry("__cudaRegisterHostVar", args);
}

// ── __cudaRegisterUnifiedTable ──────────────────────────────────────────────
//
// runtime **内部记账**接口：登记统一内存表。同上，内部转发官方。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" void __cudaRegisterUnifiedTable(unsigned long a0, ...) {
  unsigned long args[kMaxForwardedArgs];
  args[0] = a0;
  va_list ap;
  va_start(ap, a0);
  for (int i = 1; i < kMaxForwardedArgs; ++i) {
    args[i] = va_arg(ap, unsigned long);
  }
  va_end(ap);
  ForwardRuntimeInternalEntry("__cudaRegisterUnifiedTable", args);
}

// ── 观测钩子（只读计数，不改行为；任务书 §4.4） ─────────────────────────────
//
// 单元测试用它证明「内部转发**确实发生过**」（而不是退化成了空实现）。
extern "C" unsigned long long opencuda_cudart_runtime_forward_count(void) {
  ForwardStats& stats = ForwardStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.count;
}
