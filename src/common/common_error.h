// OpenCuda · 公共设施 · 错误码映射
//
// 为什么需要它（AGENTS.md §5.3「明确的错误语义」）：
//   转发层在**转发不到**官方实现时，必须给调用方一个**官方错误码**，
//   绝不能伪造成功。框架（PyTorch）按 `cudaError_t` 的具体值分支，
//   所以我们只能用官方枚举里已有的值 —— 不能自造数字。
//
// 边界（AGENTS.md §1.3 R1）：本文件**不实现任何 CUDA API 函数**。
//   它只是「CUDA 错误码 ↔ 可读名字」的内部映射表，
//   供日志与单元测试使用。真正的 `cudaGetErrorString` 是官方 API，
//   属于后续 Agent 的活（或者干脆转发）。

#ifndef OPENCUDA_COMMON_ERROR_H_
#define OPENCUDA_COMMON_ERROR_H_

#include <cstdint>
#include <string>

namespace opencuda {
namespace common {

// 把 CUDA 错误码翻译成官方枚举名（如 "cudaErrorInvalidDevice"）。
//
// 注意：这是**我们自己**的映射表，只用于日志/测试断言。
// 它刻意不叫 cudaGetErrorString —— 那是官方 API 符号名，
// 在本项目里由转发层转发，不在这里定义（避免符号冲突）。
//
// 未知的错误码返回 "cudaError(<数值>)"。
std::string CudaErrorName(int cuda_error);

// 「成功」的判定：等价于 `rc == cudaSuccess`。
inline bool IsCudaSuccess(int cuda_error) { return cuda_error == 0; }

// 转发层无法完成转发时使用的错误码。
//
// 语义选择（与 opencuda_abi.h 中的 static_assert 一致）：
//   * 符号不存在 → cudaErrorSymbolNotFound(500)：语义最贴近「找不到」。
//   * 库加载不了 → cudaErrorInitializationError(3)：语义是「初始化失败」。
//
// 选它们而不是 cudaErrorUnknown(999)，是因为框架对 Unknown 通常没有专门分支，
// 而 Unknown 会掩盖「是转发层坏了」这个事实。
constexpr int kErrorSymbolNotFound = 500;   // == cudaErrorSymbolNotFound
constexpr int kErrorInitialization = 3;     // == cudaErrorInitializationError

}  // namespace common
}  // namespace opencuda

#endif  // OPENCUDA_COMMON_ERROR_H_
