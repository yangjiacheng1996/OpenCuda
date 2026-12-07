// OpenCuda · 实现型 Agent 的代码模板
//
// ════════════════════════════════════════════════════════════════════════════
//  给后续 5 个 Agent（device / memory / stream+event / launch / module）的说明
// ════════════════════════════════════════════════════════════════════════════
//
// 你要实现的 CUDA API 函数**必须**满足这个模板的全部要求。
// 模板已经把「容易出错的地方」固化下来了 —— 你只需要填三处空。
//
// ── 三步走 ────────────────────────────────────────────────────────────────────
//
// 【第 1 步】在你的文件里 include 这个模板：
//
//     #include "opencuda/opencuda_forward_template.h"
//
// 【第 2 步】实现你的符号。骨架（以 cudaGetDevice 为例，实际用你负责的符号）：
//
//     // src/libcudart/device/device_get.cc
//     #include <cuda_runtime_api.h>
//     #include "opencuda/opencuda_forward_template.h"
//
//     extern "C" cudaError_t cudaGetDevice(int* device) {
//       return OPENCUDA_FORWARD_CUDA(cudaGetDevice, device);
//       // ↑ 这一行就是「转发哪个符号 + 参数原样透传 + 返回值原样透传」
//     }
//
// 【第 3 步】写单元测试（见本文件末尾的「单元测试模板」）。
//
// ── 为什么这样就够了 ─────────────────────────────────────────────────────────
//
// OPENCUDA_FORWARD_CUDA 宏背后的链条：
//
//   1. 用 decltype(&::cudaGetDevice) 取得**官方头文件里那个声明**的类型
//      → 函数指针类型与官方实现**逐字节一致**（ABI 零变更，§5.3）；
//   2. 通过转发层解析该符号（绝对路径 dlopen 改名副本 + dlsym 缓存，§5.3）；
//   3. 反查符号归属，确认拿到的是**官方那份**而不是我们自己（防自转自）；
//   4. 打点计数（转发层即覆盖率探针，§6.2）；
//   5. 调用它，**原样透传**返回值与错误码。
//
// 你自己实现的分支（比如 cudaGetDevice 的本地快路径）直接写普通 C++ 代码，
// 在**兜底**的位置调 OPENCUDA_FORWARD_CUDA。
//
// ── §8.2 要求的实现体风格 ─────────────────────────────────────────────────────
//
// AGENTS.md §8.2：「每个公开函数采用同一模板 —— 参数校验 → 状态检查 →
// 分派（本地实现 / 转发）→ 错误映射 → 计数上报」。
// 本模板按这个顺序组织，五个阶段用注释标出：
//
//     extern "C" cudaError_t cudaGetDevice(int* device) {
//       // ① 参数校验
//       if (device == nullptr) {
//         return cudaErrorInvalidValue;
//       }
//       // ② 状态检查（本符号无状态要求时省略）
//       // ③ 分派：本地实现 or 转发
//       return OPENCUDA_FORWARD_CUDA(cudaGetDevice, device);
//       // ④ 错误映射：转发路径下**不需要**——官方错误码原样透传（§5.3）
//       // ⑤ 计数上报：转发路径下**自动完成**；本地实现路径需手动 RecordCall
//     }
//
// 「④ 错误映射」为什么在转发路径下不需要：
// §5.3「明确的错误语义：转发调用失败时，必须透传官方错误码，不要伪造成功」。
// 我们**改写**官方错误码才是违约 —— 框架（PyTorch）按 cudaError_t 的具体值分支，
// 改写会让它走错恢复路径。
//
// ── 本地实现路径要手动计数 ───────────────────────────────────────────────────
//
// 如果你的符号有一部分逻辑是本地实现的，那部分**不会**经过转发层，
// 所以要自己打点：
//
//     opencuda::forward::RecordCall("libcudart", "cudaGetDevice", /*forwarded=*/false);
//
// 计数口径见 §6.2「转发层即探针」：coverage.csv 的 calls 列来自这里。
//
// ── 命名与目录约定（§8.2）────────────────────────────────────────────────────
//
//   * 文件名：src/libcudart/<子系统>/<主题>_<动作>.cc
//     例：src/libcudart/device/device_get.cc、src/libcudart/memory/memory_alloc.cc
//   * 函数名：与官方**完全一致**（cudaGetDevice），C 链接（extern "C"）
//   * 内部实现：snake_case；宏：OPENCUDA_ 前缀
//   * 你的白名单：只改 src/libcudart/<你的子系统>/ 与 tests/unit/
//     （不要改 CMakeLists.txt —— 里面的 GLOB 会自动收你的文件）

#ifndef OPENCUDA_FORWARD_TEMPLATE_H_
#define OPENCUDA_FORWARD_TEMPLATE_H_

#include <cuda_runtime_api.h>

#include "forward/forward_dispatch.h"
#include "opencuda/opencuda_forward.h"

// ── 主模板：转发一个 CUDA Runtime API 符号 ───────────────────────────────────
//
// 用法：
//
//     extern "C" cudaError_t cudaGetDevice(int* device) {
//       return OPENCUDA_FORWARD_CUDA(cudaGetDevice, device);
//     }
//
// 展开后大致是（SA-0099 · O1 后：解析结果缓存进展开点私有的 static）：
//
//     return [&]() {
//       static auto oc_real =
//           opencuda::forward::ResolveAs<decltype(&::cudaGetDevice)>(
//               "cudaGetDevice", "libcudart");
//       return opencuda::forward::ForwardCall("libcudart", "cudaGetDevice",
//                                             oc_real, device);
//     }();
//
// 为什么用宏而不是让 Agent 直接写上面三行：
//   * 宏保证「符号名字符串」与「实际转发的函数」**不会写错**（一个写错就是
//     静默转发的假象 —— 名字对不上会解析失败，而失败是静默的）；
//   * 宏让 5 个 Agent 的代码长得一模一样 → review 时一眼能看出差异只在业务逻辑。
//
// 宏的第一个参数是**裸符号名**（不带引号）：宏内部用 `#sym` 把它变成字符串，
// 同时用 `&::sym` 取得类型 —— 两处引用同一个名字，不可能不一致。
//
// 返回值：官方错误码原样透传。转发失败（库没准备好 / 符号不存在）时返回
// cudaErrorSymbolNotFound(500)，**绝不**返回 cudaSuccess。
//
// ── SA-0099 · O1：指针缓存（magic static）──────────────────────────────────
//
// 旧展开是 `ForwardCudart<...>(#sym, args...)` —— **每次调用**都走完整
// Resolve 链（库标识 strcmp 循环 + GetLibrary 锁+map + Resolve 锁+map），
// SA-0098 §4.4 实测 0.40–1.09µs/次 × 数十万次/prompt = 回退主体。
// 新展开把解析结果缓存进**立即调用 lambda 的函数级 static**：
//
//   * 每个宏展开点 = 唯一的闭包类型 = 唯一一份 static —— 同名宏在多处
//     展开也互不串用（缓存按**展开点**隔离，不按类型 —— 不同符号可以
//     共享同一 Fn 类型，如 _ptsz/_ptds 变体，按类型缓存会串指针）；
//   * magic static 的线程安全初始化由编译器保证（torch 多线程会调）；
//   * 解析失败（nullptr）同样被缓存 —— 与转发层符号缓存的**负缓存**语义
//     一致（forward_library.cc：找不到的符号记 nullptr，不再重复 dlsym），
//     后续调用照旧拿到 ForwardFailure 错误码，行为不变；
//   * 指针稳定性：改名副本库加载一次、进程内不 dlclose → 解析结果终身有效。
//
// 为什么用立即调用 lambda（IIFE）而不是普通 static：宏展开在**表达式**位置
// （`return MACRO(...)`），表达式里不能声明 static —— IIFE 把 static 藏进
// lambda 体，调用点语法不变。`[&]` 捕获实参里引用的局部变量（IIFE 立即
// 执行，引用捕获安全）。
#define OPENCUDA_FORWARD_CUDA(sym, ...)                                         \
  [&]() {                                                                       \
    static auto oc_real =                                                       \
        ::opencuda::forward::ResolveAs<decltype(&::sym)>(#sym, "libcudart");    \
    return ::opencuda::forward::ForwardCall("libcudart", #sym, oc_real,         \
                                            __VA_ARGS__);                       \
  }()

// ── 变体：**无参**函数 ───────────────────────────────────────────────────────
//
//     extern "C" cudaError_t cudaDeviceSynchronize(void) {
//       return OPENCUDA_FORWARD_CUDA_NOARG(cudaDeviceSynchronize);
//     }
//
// ⚠️ **为什么需要单独的宏**：`OPENCUDA_FORWARD_CUDA` 展开成
//    `ForwardCudart<...>(#sym, __VA_ARGS__)`，而 `__VA_ARGS__` 为空时
//    会产生**尾逗号** → `expected primary-expression before ')' token`
//    （device 组实测踩到）。
//
// 放在这里而不是让每个 Agent 在自己的文件里定义 —— 那会造成**同名宏重复定义**
//（device 组曾在两个文件里各写一份），且下一个实现无参符号的 Agent 还要再踩一次。
//
// SA-0099 · O1：与 OPENCUDA_FORWARD_CUDA 同款指针缓存（见那里的说明），
// 只是没有 `__VA_ARGS__`（无参 → 无尾逗号问题）。
#define OPENCUDA_FORWARD_CUDA_NOARG(sym)                                        \
  [&]() {                                                                       \
    static auto oc_real =                                                       \
        ::opencuda::forward::ResolveAs<decltype(&::sym)>(#sym, "libcudart");    \
    return ::opencuda::forward::ForwardCall("libcudart", #sym, oc_real);        \
  }()

// ── 变体：转发到非 libcudart 的库（cuBLAS / cuDNN 等，M2/M3 用）───────────────
//
//     extern "C" cublasStatus_t cublasSgemm(...) {
//       return OPENCUDA_FORWARD_LIBRARY("cublas", cublasSgemm, ...);
//     }
//
// SA-0099 · O1：与 OPENCUDA_FORWARD_CUDA 同款指针缓存（magic static 按展开点
// 隔离；`library` 是字符串字面量实参，同一展开点恒定 → 缓存安全）。
#define OPENCUDA_FORWARD_LIBRARY(library, sym, ...)                            \
  [&]() {                                                                       \
    static auto oc_real =                                                       \
        ::opencuda::forward::ResolveAs<decltype(&::sym)>(#sym, library);        \
    return ::opencuda::forward::ForwardCall(library, #sym, oc_real,             \
                                            __VA_ARGS__);                       \
  }()

// ── 变体：需要自己拿函数指针时（要在多个地方复用同一实现）─────────────────────
//
//     using cudaGetDevice_t = decltype(&::cudaGetDevice);
//     cudaGetDevice_t real = OPENCUDA_RESOLVE_CUDA(cudaGetDevice);
//
// ⚠️ 这个宏**不缓存**（SA-0099 · O1 只覆盖 FORWARD 三个宏）：它把裸指针交给
// 调用方复用 —— 调用方自己决定缓存策略（存成员 / static）。需要「转发 + 缓存」
// 一体时用 OPENCUDA_FORWARD_CUDA*。
#define OPENCUDA_RESOLVE_CUDA(sym)                                             \
  ::opencuda::forward::ResolveAs<decltype(&::sym)>(#sym, "libcudart")

// ── 本地实现路径的打点 ───────────────────────────────────────────────────────
//
// 计数口径见 AGENTS.md §6.2「转发层即探针」。
// SA-0099 · O2：`#sym` 是字符串字面量 → 绑定 RecordCall 的 `const char*`
// 快路径重载（零 string 构造），语义不变。
#define OPENCUDA_RECORD_LOCAL(sym)                                              \
  ::opencuda::forward::RecordCall("libcudart", #sym, /*forwarded=*/false)

#endif  // OPENCUDA_FORWARD_TEMPLATE_H_
