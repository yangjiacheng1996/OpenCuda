// OpenCuda · 单元测试 · 公共设施
//
// 覆盖 src/common/ 的行为：日志级别解析、错误码映射、路径拼接、版本信息。
//
// 这些是「转发层的地基」：转发层的每个失败分支都会用到它们，
// 单元测试先保证它们的行为是确定的。

#include <cstdlib>
#include <string>

#include "common/common_error.h"
#include "common/common_log.h"
#include "common/common_path.h"
#include "common/common_version.h"
#include "opencuda/opencuda_abi.h"
#include "opencuda/opencuda_version.h"
#include "test_framework.h"

using opencuda::common::BaseName;
using opencuda::common::CudaErrorName;
using opencuda::common::DirName;
using opencuda::common::FileExists;
using opencuda::common::JoinPath;
using opencuda::common::ParseLogLevel;
using opencuda::common::ReadFile;

// ── 日志级别解析 ──────────────────────────────────────────────────────────────
TEST(Common, ParsesLogLevels) {
  EXPECT_EQ(static_cast<int>(ParseLogLevel("error")),
            static_cast<int>(opencuda::common::LogLevel::kError));
  EXPECT_EQ(static_cast<int>(ParseLogLevel("ERROR")),
            static_cast<int>(opencuda::common::LogLevel::kError));
  EXPECT_EQ(static_cast<int>(ParseLogLevel("warn")),
            static_cast<int>(opencuda::common::LogLevel::kWarn));
  EXPECT_EQ(static_cast<int>(ParseLogLevel("warning")),
            static_cast<int>(opencuda::common::LogLevel::kWarn));
  EXPECT_EQ(static_cast<int>(ParseLogLevel("info")),
            static_cast<int>(opencuda::common::LogLevel::kInfo));
  EXPECT_EQ(static_cast<int>(ParseLogLevel("debug")),
            static_cast<int>(opencuda::common::LogLevel::kDebug));
  // 非法值回落到 info（不因配置笔误而静默 —— parse 层保持确定性）。
  EXPECT_EQ(static_cast<int>(ParseLogLevel("nonsense")),
            static_cast<int>(opencuda::common::LogLevel::kInfo));
}

// ── 错误码映射 ────────────────────────────────────────────────────────────────
//
// 映射表里的数值必须与官方枚举**一致** —— 这些值会被框架用来分支。
// opencuda_abi.h 的 static_assert 已经钉死了同一批数值，
// 这里是「映射表没写错名字」的第二道检查。
TEST(Common, MapsCudaErrorNames) {
  EXPECT_STR_EQ(CudaErrorName(0), "cudaSuccess");
  EXPECT_STR_EQ(CudaErrorName(101), "cudaErrorInvalidDevice");
  EXPECT_STR_EQ(CudaErrorName(500), "cudaErrorSymbolNotFound");
  EXPECT_STR_EQ(CudaErrorName(999), "cudaErrorUnknown");

  // 未知码：保留数值，信息不丢。
  EXPECT_STR_EQ(CudaErrorName(123456), "cudaError(123456)");

  // 转发层用的两个码必须与官方枚举一致。
  EXPECT_EQ(opencuda::common::kErrorSymbolNotFound, 500);
  EXPECT_EQ(opencuda::common::kErrorInitialization, 3);
}

// ── 路径工具 ──────────────────────────────────────────────────────────────────
TEST(Common, JoinsPaths) {
  EXPECT_STR_EQ(JoinPath("/opt/opencuda/cuda-real", "libcudart.so.13.real"),
                "/opt/opencuda/cuda-real/libcudart.so.13.real");
  // 末尾已有 '/' 时不重复加。
  EXPECT_STR_EQ(JoinPath("/opt/opencuda/", "x.real"), "/opt/opencuda/x.real");
  // 空目录 / 空文件名不产生多余的 '/'.
  EXPECT_STR_EQ(JoinPath("", "x.real"), "x.real");
  EXPECT_STR_EQ(JoinPath("/opt", ""), "/opt");
}

TEST(Common, SplitsPaths) {
  EXPECT_STR_EQ(DirName("/opt/opencuda/cuda-real/libcudart.so.13.real"),
                "/opt/opencuda/cuda-real");
  EXPECT_STR_EQ(BaseName("/opt/opencuda/cuda-real/libcudart.so.13.real"),
                "libcudart.so.13.real");
  // 根目录的边界情况。
  EXPECT_STR_EQ(DirName("/x"), "/");
  EXPECT_STR_EQ(BaseName("/x"), "x");
}

TEST(Common, DetectsFiles) {
  // 目录不是文件。
  EXPECT_FALSE(FileExists("/tmp"));
  // 不存在的路径。
  EXPECT_FALSE(FileExists("/this/path/does/not/exist/opencuda"));
  // 存在的普通文件。
  EXPECT_TRUE(FileExists("/etc/hostname") || FileExists("/proc/self/cmdline"));
}

// ── 版本信息 ──────────────────────────────────────────────────────────────────
TEST(Common, ReportsVersion) {
  const std::string version = opencuda::common::VersionString();
  EXPECT_TRUE(version.find(OPENCUDA_VERSION_STRING) != std::string::npos);
  EXPECT_TRUE(version.find(OPENCUDA_CUDA_BASELINE) != std::string::npos);

  EXPECT_STR_EQ(opencuda::common::ShortVersionString(), OPENCUDA_VERSION_STRING);
  EXPECT_STR_EQ(opencuda::common::CudaBaseline(), OPENCUDA_CUDA_BASELINE);
}

// ── ABI 锚点 ──────────────────────────────────────────────────────────────────
//
// opencuda_abi.h 里的 static_assert 在**编译期**就生效了。
// 这个测试补上「运行期可见」的那部分：确认我们用的错误码数值
// 与官方头文件里的枚举**当前**一致（若 CUDA 升版导致枚举变了，
// 这里会立刻暴露，而不是等到框架里出现诡异行为）。
TEST(Common, ErrorCodeValuesMatchOfficialHeaders) {
  EXPECT_EQ(opencuda::abi::kErrorMissingSymbol,
            static_cast<int>(cudaErrorSymbolNotFound));
  EXPECT_EQ(opencuda::abi::kErrorLibraryUnavailable,
            static_cast<int>(cudaErrorInitializationError));
  EXPECT_EQ(static_cast<int>(cudaSuccess), 0);
}
