#include "common/common_log.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace opencuda {
namespace common {
namespace {

// 全局级别：用一个原子量，读多写少（读路径极热）。
std::atomic<int> g_level{static_cast<int>(LogLevel::kInfo)};

// 日志锁：避免多线程输出交错成乱码。
std::mutex& LogMutex() {
  static std::mutex* m = new std::mutex();
  return *m;
}

const char* LevelTag(LogLevel level) {
  switch (level) {
    case LogLevel::kError:
      return "ERROR";
    case LogLevel::kWarn:
      return "WARN ";
    case LogLevel::kInfo:
      return "INFO ";
    case LogLevel::kDebug:
      return "DEBUG";
  }
  return "?????";
}

void Write(LogLevel level, const std::string& message) {
  if (static_cast<int>(level) > g_level.load(std::memory_order_relaxed)) {
    return;
  }
  std::lock_guard<std::mutex> guard(LogMutex());
  std::fprintf(stderr, "[opencuda][%s] %s\n", LevelTag(level), message.c_str());
  std::fflush(stderr);
}

std::string ToLower(const std::string& in) {
  std::string out = in;
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return out;
}

}  // namespace

LogLevel ParseLogLevel(const std::string& name) {
  const std::string lower = ToLower(name);
  if (lower == "error") return LogLevel::kError;
  if (lower == "warn" || lower == "warning") return LogLevel::kWarn;
  if (lower == "info") return LogLevel::kInfo;
  if (lower == "debug") return LogLevel::kDebug;
  return LogLevel::kInfo;
}

LogLevel CurrentLogLevel() {
  // 环境变量优先：每次都读，代价可忽略（只在日志路径上）。
  const char* env = std::getenv("OPENCUDA_LOG_LEVEL");
  if (env != nullptr && *env != '\0') {
    return ParseLogLevel(std::string(env));
  }
  return static_cast<LogLevel>(g_level.load(std::memory_order_relaxed));
}

void SetLogLevel(LogLevel level) {
  g_level.store(static_cast<int>(level), std::memory_order_relaxed);
}

void LogError(const std::string& message) { Write(LogLevel::kError, message); }
void LogWarn(const std::string& message) { Write(LogLevel::kWarn, message); }
void LogInfo(const std::string& message) { Write(LogLevel::kInfo, message); }
void LogDebug(const std::string& message) { Write(LogLevel::kDebug, message); }

}  // namespace common
}  // namespace opencuda
