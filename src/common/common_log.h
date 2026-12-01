// OpenCuda · 公共设施 · 日志
//
// 为什么需要它：转发层的失败（库没准备好、符号找不到）必须**看得见**，
// 否则就是一次「静默退化」—— 框架报一个空错误串，排查成本极高。
// AGENTS.md §1.9：「不隐藏失败」。
//
// 设计取舍：
//   * 只写 stderr，不写 stdout（stdout 属于调用方，我们不污染它）。
//   * 默认级别 Info；用环境变量 OPENCUDA_LOG_LEVEL 调整（error/warn/info/debug）。
//   * 不引入任何日志库（§7.3：不引入重量级第三方依赖）。

#ifndef OPENCUDA_COMMON_LOG_H_
#define OPENCUDA_COMMON_LOG_H_

#include <string>

namespace opencuda {
namespace common {

enum class LogLevel : int {
  kError = 0,
  kWarn = 1,
  kInfo = 2,
  kDebug = 3,
};

// 读环境变量 OPENCUDA_LOG_LEVEL；未设置或非法时返回 kInfo。
LogLevel CurrentLogLevel();

// 把级别名（"error"/"warn"/"info"/"debug"，大小写不敏感）转成 LogLevel。
// 非法名字返回 kInfo（并保持「不因配置笔误而静默」的原则 ——
// 解析在 SetLogLevel 里会附带一条 warn 日志）。
LogLevel ParseLogLevel(const std::string& name);

// 设置全局日志级别（进程内唯一）。单元测试用它来静音预期内的错误日志。
void SetLogLevel(LogLevel level);

void LogError(const std::string& message);
void LogWarn(const std::string& message);
void LogInfo(const std::string& message);
void LogDebug(const std::string& message);

}  // namespace common
}  // namespace opencuda

#endif  // OPENCUDA_COMMON_LOG_H_
