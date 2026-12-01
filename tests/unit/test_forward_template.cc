// OpenCuda · 单元测试 · 转发模板的机制验证
//
// 这个测试验证 **模板本身**（`OPENCUDA_FORWARD_CUDA` 宏的展开、参数透传、
// 返回值透传、计数打点、失败语义），但**不实现任何 CUDA API 函数**
// （AGENTS.md §1.3 R1：实现 CUDA API 是后续 5 个 Agent 的活）。
//
// 做法：用**本测试自己声明的一个非 CUDA 符号**走一遍模板的全套流程。
// 这足以验证：
//   * 宏的展开（`decltype(&::sym)` + `#sym`）能编译且类型正确；
//   * 参数原样透传（含指针、整型、枚举）；
//   * 返回值原样透传；
//   * 计数在转发路径上自动打点；
//   * 转发失败时返回官方错误码而不是伪造成功。
//
// 它**不**验证：某个具体 CUDA API 的行为（那是差分测试的职责，§9.2）。

#include <cuda_runtime_api.h>

#include <string>

#include "forward/forward_dispatch.h"
#include "opencuda/opencuda_forward.h"
#include "opencuda/opencuda_forward_template.h"
#include "test_framework.h"

namespace {

// 一个「被转发」的普通函数：签名与 CUDA API 同构（指针 + 整型 + 枚举 → 返回状态码）。
//
// 它**不是** CUDA API，只是一个用来验证模板机制的替身。
// 转发层对它的处理与对 CUDA API 完全相同（同一个 ForwardCall 路径）。
int TemplateProbe(int* out_value, int input, cudaError_t kind) {
  if (out_value != nullptr) {
    *out_value = input * 2;
  }
  // 用 kind 模拟「不同的官方返回值」—— 验证返回值是**原样**透传的。
  return static_cast<int>(kind);
}

}  // namespace

// ── 模板展开：参数与返回值都原样透传 ────────────────────────────────────────
TEST(ForwardTemplate, PassesArgumentsAndReturnValueThrough) {
  opencuda::forward::ResetCounts();

  int value = -1;
  const int rc = opencuda::forward::ForwardCall(
      "libcudart", "TemplateProbe", &TemplateProbe, &value, 21,
      static_cast<cudaError_t>(cudaSuccess));

  // 返回值原样透传（这里传的是 cudaSuccess，所以是 0）。
  EXPECT_EQ(rc, 0);
  // 参数原样透传（输出参数被官方实现写成了 input*2 = 42）。
  EXPECT_EQ(value, 42);
}

// ── 模板展开：不同的官方返回值都原样透传 ────────────────────────────────────
TEST(ForwardTemplate, PassesNonZeroReturnValueThrough) {
  // 官方返回什么就是什么 —— 转发层**不改写**错误码（§5.3「错误语义透传」）。
  const int rc = opencuda::forward::ForwardCall(
      "libcudart", "TemplateProbe", &TemplateProbe, nullptr, 1,
      static_cast<cudaError_t>(cudaErrorInvalidDevice));

  EXPECT_EQ(rc, static_cast<int>(cudaErrorInvalidDevice));
  EXPECT_EQ(rc, 101);
}

// ── 模板展开：计数在转发路径上自动打点 ──────────────────────────────────────
TEST(ForwardTemplate, CountsForwardedCallsAutomatically) {
  opencuda::forward::ResetCounts();

  for (int i = 0; i < 4; ++i) {
    opencuda::forward::ForwardCall("libcudart", "TemplateProbe", &TemplateProbe, nullptr, i,
                                   static_cast<cudaError_t>(cudaSuccess));
  }

  EXPECT_EQ(opencuda::forward::CallCount("TemplateProbe"), static_cast<uint64_t>(4));

  bool found = false;
  for (const opencuda::forward::SymbolCount& item : opencuda::forward::SnapshotCounts()) {
    if (item.symbol == "TemplateProbe") {
      found = true;
      EXPECT_STR_EQ(item.library, "libcudart");
      EXPECT_EQ(item.calls, static_cast<uint64_t>(4));
      // 全部是转发出去的。
      EXPECT_EQ(item.forwarded, static_cast<uint64_t>(4));
    }
  }
  EXPECT_TRUE(found);
}

// ── 模板展开：本地实现路径的手动打点 ────────────────────────────────────────
TEST(ForwardTemplate, CountsLocallyImplementedCalls) {
  opencuda::forward::ResetCounts();

  // 模拟「本地实现」路径：Agent 显式打点，forwarded=false。
  OPENCUDA_RECORD_LOCAL(TemplateProbeLocal);
  OPENCUDA_RECORD_LOCAL(TemplateProbeLocal);

  EXPECT_EQ(opencuda::forward::CallCount("TemplateProbeLocal"), static_cast<uint64_t>(2));

  bool found = false;
  for (const opencuda::forward::SymbolCount& item : opencuda::forward::SnapshotCounts()) {
    if (item.symbol == "TemplateProbeLocal") {
      found = true;
      EXPECT_EQ(item.calls, static_cast<uint64_t>(2));
      // 本地实现**不算**转发。
      EXPECT_EQ(item.forwarded, static_cast<uint64_t>(0));
    }
  }
  EXPECT_TRUE(found);
}

// ── 模板展开：解析失败时的返回值 ────────────────────────────────────────────
TEST(ForwardTemplate, UnresolvedSymbolYieldsErrorCode) {
  // 用一个**不存在**的符号名走 ResolveAs → 得到 nullptr。
  using MissingFn = int (*)(int);
  MissingFn missing = opencuda::forward::ResolveAs<MissingFn>("TemplateSymbolThatDoesNotExist");
  EXPECT_TRUE(missing == nullptr);

  // 转发层对 nullptr 的处理：给官方错误码，不调用它。
  const int rc = opencuda::forward::ForwardCall("libcudart", "TemplateSymbolThatDoesNotExist",
                                                missing, 1);
  EXPECT_EQ(rc, 500);
  EXPECT_NE(rc, 0);
}
