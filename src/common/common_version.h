// OpenCuda · 公共设施 · 版本信息
//
// 版本串会出现在：产物元信息、覆盖率报告、周报、以及现场排查时的
// 「这个 .so 是哪一版」的第一手证据。放在一个地方生成，避免漂移。

#ifndef OPENCUDA_COMMON_VERSION_H_
#define OPENCUDA_COMMON_VERSION_H_

#include <string>

namespace opencuda {
namespace common {

// 形如 "0.1.0 (cuda 13.0, branch 13_0)"。
std::string VersionString();

// 只返回 "0.1.0"（不含 CUDA 基线与分支）。
std::string ShortVersionString();

// 本项目锁定的 CUDA 兼容基线（"13.0"）。
const char* CudaBaseline();

}  // namespace common
}  // namespace opencuda

#endif  // OPENCUDA_COMMON_VERSION_H_
