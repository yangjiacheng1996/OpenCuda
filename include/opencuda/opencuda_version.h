// OpenCuda · 版本信息
//
// 为什么单独一个头文件：版本号会被写进产物（CMake、覆盖率报告、周报），
// 必须有**唯一**的定义点，避免多处各写一份然后漂移。
//
// 命名约定（AGENTS.md §8.2）：宏用 `OPENCUDA_` 前缀；函数与类型用 PascalCase。

#ifndef OPENCUDA_VERSION_H_
#define OPENCUDA_VERSION_H_

// 语义化版本。MAJOR 变更 = ABI 不兼容；MINOR 变更 = 新增能力；PATCH = 修复。
#define OPENCUDA_VERSION_MAJOR 0
#define OPENCUDA_VERSION_MINOR 1
#define OPENCUDA_VERSION_PATCH 0

#define OPENCUDA_VERSION_STRING "0.1.0"

// 当前分支对应的 CUDA 兼容基线（与 docs/versions/manifest.lock 一致）。
// 转发层的 ABI 假设全部锚在这个数字上：soname 后缀、错误码数值、结构体布局。
#define OPENCUDA_CUDA_BASELINE "13.0"

namespace opencuda {

// 返回形如 "0.1.0 (cuda 13.0)" 的版本串。
// 供覆盖率报告 / 周报 / `ldd` 现场排查使用。
const char* VersionString();

}  // namespace opencuda

#endif  // OPENCUDA_VERSION_H_
