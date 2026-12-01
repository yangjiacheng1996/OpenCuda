// OpenCuda · 单元测试 · 主程序
//
// 用法：opencuda_unit_tests [过滤子串]
//
// 退出码：0 = 全部通过；1 = 有失败。
//
// 为什么要有过滤参数：PM 排期跑测试时常常只想跑某一个子系统
// （AGENTS.md §1.8 的测试是**串行**的，能少跑就少跑）。

#include <cstdio>
#include <cstring>
#include <string>

#include "test_framework.h"

namespace opencuda {
namespace test {

int RunAll() {
  const char* filter = (std::getenv("OPENCUDA_TEST_FILTER") != nullptr)
                           ? std::getenv("OPENCUDA_TEST_FILTER")
                           : "";
  if (filter == nullptr) {
    filter = "";
  }

  int passed = 0;
  int failed = 0;
  int skipped = 0;

  for (const TestCase& test : Registry()) {
    const std::string full = std::string(test.suite) + "." + test.name;
    if (filter[0] != '\0' && full.find(filter) == std::string::npos) {
      continue;
    }

    std::fprintf(stderr, "[ RUN      ] %s\n", full.c_str());
    CurrentFailures() = 0;
    CurrentSkipped() = false;
    test.body();

    if (CurrentFailures() > 0) {
      ++failed;
      std::fprintf(stderr, "[   FAILED ] %s (%d 项断言失败)\n", full.c_str(), CurrentFailures());
    } else if (CurrentSkipped()) {
      ++skipped;
      std::fprintf(stderr, "[  SKIPPED ] %s\n", full.c_str());
    } else {
      ++passed;
      std::fprintf(stderr, "[       OK ] %s\n", full.c_str());
    }
  }

  std::fprintf(stderr, "\n=== OpenCuda 单元测试：通过 %d，失败 %d，跳过 %d ===\n", passed, failed,
               skipped);
  return failed;
}

}  // namespace test
}  // namespace opencuda

int main(int argc, char** argv) {
  if (argc > 1) {
    ::setenv("OPENCUDA_TEST_FILTER", argv[1], 1);
  }
  return ::opencuda::test::RunAll() == 0 ? 0 : 1;
}
