// OpenCuda · 单元测试 · 极简测试框架
//
// 为什么不引入 gtest：容器里 `libgtest-dev` 是「可选包」（见 docker/README.md §8），
// 缺失时只 WARN 不失败 → 依赖它会让 CI 在不同机器上表现不一致。
// 一个几十行的断言宏足够覆盖本项目需要的粒度。
//
// 用法：
//
//     TEST(ForwardLibrary, LoadsRenamedCopy) {
//       EXPECT_TRUE(...);
//       ASSERT_EQ(a, b);
//     }
//
// 语义：
//   * EXPECT_* 失败 → 记录并**继续**执行当前测试；
//   * ASSERT_* 失败 → 记录并**中止**当前测试（后续代码不再执行）。
//     区别很重要：ASSERT 用于「继续下去会崩」的前置条件。

#ifndef OPENCUDA_TESTS_UNIT_TEST_H_
#define OPENCUDA_TESTS_UNIT_H_

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace opencuda {
namespace test {

// 单个测试用例的记录。
struct TestCase {
  const char* suite;
  const char* name;
  void (*body)();
};

// 用例注册表（函数内 static，避免静态初始化顺序问题）。
inline std::vector<TestCase>& Registry() {
  static std::vector<TestCase>* registry = new std::vector<TestCase>();
  return *registry;
}

// 当前测试的失败计数。
inline int& CurrentFailures() {
  static int failures = 0;
  return failures;
}

inline bool& CurrentSkipped() {
  static bool skipped = false;
  return skipped;
}

// 注册一个用例。
struct Registrar {
  Registrar(const char* suite, const char* name, void (*body)()) {
    Registry().push_back(TestCase{suite, name, body});
  }
};

// 记录一次失败。
inline void ReportFailure(const char* file, int line, const std::string& message) {
  ++CurrentFailures();
  std::fprintf(stderr, "    FAIL %s:%d: %s\n", file, line, message.c_str());
}

// 标记当前测试被跳过。
inline void MarkSkipped(const std::string& reason) {
  CurrentSkipped() = true;
  std::fprintf(stderr, "    SKIP %s\n", reason.c_str());
}

// 值 → 字符串（用于失败消息）。
template <typename T>
std::string Describe(const T& value) {
  return std::to_string(value);
}

inline std::string Describe(const std::string& value) { return "\"" + value + "\""; }
inline std::string Describe(const char* value) {
  return value == nullptr ? std::string("(null)") : ("\"" + std::string(value) + "\"");
}
inline std::string Describe(bool value) { return value ? "true" : "false"; }

// 运行全部用例。返回失败用例数。
int RunAll();

}  // namespace test
}  // namespace opencuda

// ── 宏 ────────────────────────────────────────────────────────────────────────

#define TEST(suite, name)                                                       \
  static void suite##_##name##_Body();                                          \
  static ::opencuda::test::Registrar suite##_##name##_Registrar(                \
      #suite, #name, &suite##_##name##_Body);                                  \
  static void suite##_##name##_Body()

#define EXPECT_TRUE(expr)                                                       \
  do {                                                                          \
    if (!(expr)) {                                                              \
      ::opencuda::test::ReportFailure(__FILE__, __LINE__,                      \
                                       std::string("EXPECT_TRUE(") + #expr + ")"); \
    }                                                                           \
  } while (0)

#define EXPECT_FALSE(expr)                                                      \
  do {                                                                          \
    if ((expr)) {                                                               \
      ::opencuda::test::ReportFailure(__FILE__, __LINE__,                      \
                                       std::string("EXPECT_FALSE(") + #expr + ")"); \
    }                                                                           \
  } while (0)

#define EXPECT_EQ(a, b)                                                         \
  do {                                                                          \
    const auto& oc_a = (a);                                                     \
    const auto& oc_b = (b);                                                     \
    if (!(oc_a == oc_b)) {                                                      \
      ::opencuda::test::ReportFailure(                                          \
          __FILE__, __LINE__,                                                   \
          std::string("EXPECT_EQ(") + #a + ", " + #b + ") -> " +                \
              ::opencuda::test::Describe(oc_a) + " vs " +                       \
              ::opencuda::test::Describe(oc_b));                                \
    }                                                                           \
  } while (0)

#define EXPECT_NE(a, b)                                                         \
  do {                                                                          \
    const auto& oc_a = (a);                                                     \
    const auto& oc_b = (b);                                                     \
    if ((oc_a == oc_b)) {                                                       \
      ::opencuda::test::ReportFailure(                                          \
          __FILE__, __LINE__,                                                   \
          std::string("EXPECT_NE(") + #a + ", " + #b + ") -> 两者都是 " +       \
              ::opencuda::test::Describe(oc_a));                                \
    }                                                                           \
  } while (0)

#define EXPECT_STR_EQ(a, b)                                                     \
  do {                                                                          \
    const std::string oc_a = (a);                                               \
    const std::string oc_b = (b);                                               \
    if (oc_a != oc_b) {                                                         \
      ::opencuda::test::ReportFailure(                                          \
          __FILE__, __LINE__,                                                   \
          std::string("EXPECT_STR_EQ(") + #a + ", " + #b + ") -> " + oc_a +     \
              " vs " + oc_b);                                                   \
    }                                                                           \
  } while (0)

#define EXPECT_STR_NE(a, b)                                                     \
  do {                                                                          \
    const std::string oc_a = (a);                                               \
    const std::string oc_b = (b);                                               \
    if (oc_a == oc_b) {                                                         \
      ::opencuda::test::ReportFailure(                                          \
          __FILE__, __LINE__,                                                   \
          std::string("EXPECT_STR_NE(") + #a + ", " + #b + ") -> 两者都是 " +   \
              oc_a);                                                            \
    }                                                                           \
  } while (0)

#define ASSERT_TRUE(expr)                                                       \
  do {                                                                          \
    if (!(expr)) {                                                              \
      ::opencuda::test::ReportFailure(__FILE__, __LINE__,                      \
                                       std::string("ASSERT_TRUE(") + #expr + ")"); \
      return;                                                                   \
    }                                                                           \
  } while (0)

#define ASSERT_EQ(a, b)                                                         \
  do {                                                                          \
    const auto& oc_a = (a);                                                     \
    const auto& oc_b = (b);                                                     \
    if (!(oc_a == oc_b)) {                                                      \
      ::opencuda::test::ReportFailure(                                          \
          __FILE__, __LINE__,                                                   \
          std::string("ASSERT_EQ(") + #a + ", " + #b + ") -> " +                \
              ::opencuda::test::Describe(oc_a) + " vs " +                       \
              ::opencuda::test::Describe(oc_b));                                \
      return;                                                                   \
    }                                                                           \
  } while (0)

// 跳过当前测试（前置条件不满足时用）。
#define SKIP_TEST(reason)                                                       \
  do {                                                                          \
    ::opencuda::test::MarkSkipped(reason);                                      \
    return;                                                                     \
  } while (0)

#endif  // OPENCUDA_TESTS_UNIT_TEST_H_
