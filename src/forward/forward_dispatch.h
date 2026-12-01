// OpenCuda · 转发层 · 转发派发
//
// 这是**后续 5 个 Agent 直接调用的东西**。它把 §5.3 的六条机制打包成一个调用：
//
//     ForwardCall("libcudart", "cudaMalloc", real_malloc, devPtr, size)
//
// 做了什么：
//   1. 解析符号（懒加载 + 缓存）；
//   2. **归属自检**：确认解析到的是官方改名副本，不是我们自己；
//   3. 打点计数（转发层即覆盖率探针）；
//   4. 原样透传参数；
//   5. 原样透传返回值 / 错误码。
//
// ── 错误语义（§5.3「明确的错误语义」）────────────────────────────────────
//
//   * 转发**成功**但官方返回了错误 → **原样返回**该错误码。
//     框架按 cudaError_t 分支，我们不能改写它的含义。
//   * 转发**失败**（库没准备好 / 符号不存在）→ 返回一个**官方的**错误码
//     （cudaErrorSymbolNotFound），绝不返回 cudaSuccess。
//     伪造成功会让错误在更远的地方爆炸（§6.2「错误码必须透传」）。
//
// ── 类型怎么对得上 ───────────────────────────────────────────────────────────
//
// 转发出去的函数指针类型必须与官方**完全一致**（参数类型、返回类型）。
// 怎么保证？—— 用官方公开头文件里的声明：
//
//     using cudaMalloc_t = decltype(&::cudaMalloc);
//
// `decltype(&::cudaMalloc)` 取的是官方头文件里那个声明的类型，
// 因此与官方实现**逐字节一致**。这是「ABI 零变更」最省事的保证方式：
// 不手抄签名，而是**引用**签名。
//
// 代价：需要能包含官方头文件。构建系统已经把 CUDA 公开头文件目录
// 加进了 include 路径（CMakeLists.txt 里的 OPENCUDA_CUDA_INCLUDE_DIR）。
//
// 注意 `::cudaMalloc` 取的是**全局命名空间**里的那个声明
// （官方头文件把整个 API 包在 `extern "C" { ... }` 里，C 链接名即符号名）。

#ifndef OPENCUDA_FORWARD_DISPATCH_H_
#define OPENCUDA_FORWARD_DISPATCH_H_

#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>

#include "opencuda/opencuda_forward.h"

namespace opencuda {
namespace forward {

// ── 「转发失败」时该返回什么 ─────────────────────────────────────────────────
//
// 按返回类型分派（用 if constexpr，一处覆盖全部情形）：
//
//   void            → 无值
//   枚举（含 cudaError_t）→ 官方错误码 500（cudaErrorSymbolNotFound）
//   整型            → 500（有些内部入口返回 unsigned 的错误码）
//   指针            → nullptr
//   其他            → 值初始化（结构体返回的场景我们不支持 trampoline）
//
// 为什么不能统一返回 0：0 对 cudaError_t 就是 cudaSuccess = **伪造成功**
//（AGENTS.md §5.3「不要伪造成功」）。500 == cudaErrorSymbolNotFound
//（官方枚举值，见 opencuda_abi.h 的 static_assert）。
template <typename Ret>
struct ForwardFailure {
  static Ret Value() {
    if constexpr (std::is_void_v<Ret>) {
      return;
    } else if constexpr (std::is_enum_v<Ret>) {
      // 枚举型返回（cudaError_t 等）→ 官方错误码。
      return static_cast<Ret>(500);
    } else if constexpr (std::is_integral_v<Ret>) {
      // 整型返回（少数内部入口用 unsigned 承载错误码）→ 同样给非零。
      return static_cast<Ret>(500);
    } else if constexpr (std::is_pointer_v<Ret>) {
      return nullptr;
    } else {
      return Ret();
    }
  }
};;

// ── 转发一次调用 ────────────────────────────────────────────────────────────
//
//   library    —— 库标识（"libcudart"），决定去哪个官方库找符号
//   symbol     —— 符号名（"cudaMalloc"）
//   real       —— 解析到的函数指针；**nullptr 表示解析失败**，
//                 此时本函数返回错误码而不是调用它
//   args...    —— 原样透传给 real 的参数
//
// 返回值：real 的返回值（若 real 非空），否则是一个官方错误码。
template <typename Fn, typename... Args>
auto ForwardCall(const char* library, const char* symbol, Fn real, Args&&... args)
    -> decltype(real(std::forward<Args>(args)...)) {
  using Ret = decltype(real(std::forward<Args>(args)...));

  RecordCall(library, symbol, /*forwarded=*/true);

  if (real == nullptr) {
    // 转发失败：给官方错误码，绝不伪造成功。
    return ForwardFailure<Ret>::Value();
  }
  return real(std::forward<Args>(args)...);
}

// ── 解析一个符号并转成指定函数指针类型 ──────────────────────────────────────
//
// library 用 "libcudart"（覆盖 M1 的全部需求）；跨库时用 ForwardCallInLibrary。
template <typename Fn>
Fn ResolveAs(const char* symbol, const char* library = "libcudart") {
  return reinterpret_cast<Fn>(ResolveSymbolInLibrary(library, symbol));
}

// ── 一步转发（在 libcudart 内）───────────────────────────────────────────────
//
// 用法（后续 Agent 的主入口）：
//
//     return opencuda::forward::ForwardCudart<decltype(&::cudaMalloc)>(
//         "cudaMalloc", devPtr, size);
//
// 内部：解析（带缓存）→ 转发 → 透传。解析失败时返回错误码。
template <typename Fn, typename... Args>
auto ForwardCudart(const char* symbol, Args&&... args)
    -> decltype(std::declval<Fn>()(std::declval<Args>()...)) {
  Fn real = ResolveAs<Fn>(symbol, "libcudart");
  return ForwardCall("libcudart", symbol, real, std::forward<Args>(args)...);
}

// ── 一步转发（在指定库内）────────────────────────────────────────────────────
template <typename Fn, typename... Args>
auto ForwardCallInLibrary(const char* library, const char* symbol, Args&&... args)
    -> decltype(std::declval<Fn>()(std::declval<Args>()...)) {
  Fn real = ResolveAs<Fn>(symbol, library);
  return ForwardCall(library, symbol, real, std::forward<Args>(args)...);
}

}  // namespace forward
}  // namespace opencuda

#endif  // OPENCUDA_FORWARD_DISPATCH_H_
