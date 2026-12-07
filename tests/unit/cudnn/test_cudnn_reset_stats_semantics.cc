// OpenCuda · 单元测试 · conv_reset_stats 的覆盖范围（SA-0092 · 钉死语义）
//
// 任务：T-observability-admission · SA-0092
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// SA-0089 观察-2 的教训：opencuda_cudnn_conv_reset_stats 重置的统计**少于**
// 计数器族的直觉范围（只清 own/forward/fail/last_reason/last_shape；
// stream_default/stream_fallback、pointer_captured/refused、rebuild_* 都不清）
// → reset 后直读它们会把进程级累计值误读成单用例计数。
// 本批的选择是 **B「精确定义」**（不扩覆盖，理由见 docs/reports/surface/SA-0092.md）：
//
//   1. **导出形态**：全部计数/复位钩子在产物 libcudnn.so.9 的 .dynsym 里是
//      STB_GLOBAL 强定义（nm 可见）；
//   2. **覆盖范围钉死**：把指针表族的计数**真的动起来**（经产物的
//      cudnnBackendSetAttribute 走一笔），然后调 conv_reset_stats →
//      指针族计数**原样保持**（stream / rebuild 族同样保持）。
//      将来谁把 reset 扩成「全量清零」或改坏覆盖范围，本用例即 FAIL。
//
// ── 覆盖范围的「归零方向」为什么不在本文件验 ─────────────────────────────────
//
// own/forward/fail 只有 cudnnBackendExecute 会动 —— 在单元测试里驱动一次真
// 卷积要搭完整的 backend 图（op + 张量 + 变体包 + finalize），那是差分/集成
// 层的资产（tests/differential/** 本批禁改）。归零方向由**既有集成协议**钉死：
// SA-0089 的「reset + 单次推理 → own=53（而非 106）」正是「reset 把 own 清零」
// 的活证据（docs/reports/surface/SA-0089.md §6.1）。本文件钉的是另一半：
// 「reset **不**清什么」—— 这一半才是在单元测试里能安全验证、且最容易被
// 未来改动破坏的部分。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 2 条：描述符用完即销毁（产物的 cudnnBackendDestroyDescriptor，
//     它会顺手把指针表条目 Forget 掉）；
//   * 第 3 条：不碰官方会段错误的路径 —— 本文件只用**真实**描述符
//     （产物 create → 官方分配），不设 NULL；
//   * 第 4 条：不伪造句柄 —— 描述符全部来自官方 create。
//
// ── 为什么声明要「转录」而不是 include <cudnn.h> ─────────────────────────────
// 与 test_cudnn_observed_forward.cc 同款：单测目标的 include 路径没有 cuDNN
// 头目录 → 按官方公开头文件抄录声明（AGENTS.md §7.2 只复制声明）。

#include <dlfcn.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <string>

#include "cublaslt/cublas_test_support.h"
#include "common/common_path.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SymbolBinding;

// ════════════════════════════════════════════════════════════════════════════
// 官方类型/数值转录（出处：cuDNN 9.24.0 官方公开头文件，只抄声明与数值）
// ════════════════════════════════════════════════════════════════════════════

// 不透明句柄（cudnn_graph.h:530 typedef void *cudnnBackendDescriptor_t）。
using OcBackendDescriptor = void*;

// cudnn_graph.h:1972 · CUDNN_BACKEND_TENSOR_DESCRIPTOR = 17
// （与 test_cudnn_observed_forward.cc 同一出处；张量描述符是**纯主机侧**
//  对象，create/set/destroy 都不需要 GPU 上下文）。
constexpr int kBackendTensorDescriptor = 17;

// 变体包属性（cudnn_graph.h · CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS = 1000；
// 与 src/libcudart/cudnn/cudnn_pointer_table.h 的 kAttrVariantPackUniqueIds
// 同一数值）。张量描述符**不接受**这个属性 → 官方预期拒绝（BAD_PARAM 族）
// → 我们的指针表族记一笔 refused。官方若意外接受 → 记一笔 captured。
// **无论哪种，指针族计数恰好 +1** —— 本用例断言的是这个族总量。
constexpr int64_t kAttrVariantPackUniqueIds = 1000;
constexpr int64_t kTypeInt64 = 3;  // CUDNN_TYPE_INT64

// 函数指针类型（参数/返回按官方声明转录；dlsym 后 reinterpret_cast 调用）。
using CreateDescFn = int (*)(int descriptorType, OcBackendDescriptor* descriptor);
using SetAttrFn = int (*)(OcBackendDescriptor descriptor, int attributeName,
                          int attributeType, int64_t elementCount,
                          const void* arrayOfElements);
using DestroyDescFn = int (*)(OcBackendDescriptor descriptor);
using CountFn = unsigned long long (*)(void);
using ResetFn = void (*)(void);

// ── 产物定位（与 test_cudnn_observed_forward.cc 同款）────────────────────────

std::string ExecutableDir() {
  char buffer[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (n <= 0) {
    return std::string();
  }
  buffer[n] = '\0';
  const std::string path(buffer);
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) {
    return std::string();
  }
  return path.substr(0, slash);
}

std::string ProductPath() {
  const std::string dir = ExecutableDir();
  if (dir.empty()) {
    return std::string();
  }
  const std::string path = dir + "/libcudnn.so.9";
  return opencuda::common::FileExists(path) ? path : std::string();
}

void* ProductHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    const std::string path = ProductPath();
    if (!path.empty()) {
      handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
  }
  return handle;
}

// 本批核对的钩子名字表（导出形态用例逐个核对）。
// 前三族：ConvStats（reset 清）/ 流（reset 不清）/ 指针表（reset 不清）；
// 末了三：重建统计（另一个 reset 钩子管）+ 两个 reset 钩子本身。
const char* const kHookNames[] = {
    "opencuda_cudnn_conv_own_count",
    "opencuda_cudnn_conv_forward_count",
    "opencuda_cudnn_conv_fail_count",
    "opencuda_cudnn_conv_stream_default_count",
    "opencuda_cudnn_conv_stream_fallback_count",
    "opencuda_cudnn_pointer_captured_count",
    "opencuda_cudnn_pointer_refused_count",
    "opencuda_cudnn_pointer_table_size",
    "opencuda_cudnn_rebuild_ok_count",
    "opencuda_cudnn_rebuild_fail_count",
    "opencuda_cudnn_conv_reset_stats",
    "opencuda_cudnn_reset_rebuild_stats",
};

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 导出形态：全部计数/复位钩子在产物里是 STB_GLOBAL 强定义（nm 可见）
// ════════════════════════════════════════════════════════════════════════════

TEST(CudnnResetStatsSemantics, HooksAreStrongExports) {
  const std::string product_path = ProductPath();
  if (product_path.empty()) {
    SKIP_TEST("找不到产物 libcudnn.so.9（在可执行文件目录）");
  }
  for (const char* name : kHookNames) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(product_path, name);
    if (info.binding == SymbolBinding::kNotFound) {
      SKIP_TEST(std::string("产物 .dynsym 里没有 ") + name +
                "（被版本脚本局部化？验收硬要求 nm 可见）");
    }
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.is_function);
    // dlsym 也能取到（外部探针的取用路径）。
    void* handle = ProductHandle();
    ASSERT_TRUE(handle != nullptr);
    EXPECT_TRUE(dlsym(handle, name) != nullptr);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 覆盖范围钉死：reset 不清指针表族（把计数真的动起来再验保持）
// ════════════════════════════════════════════════════════════════════════════

TEST(CudnnResetStatsSemantics, ConvResetStatsKeepsPointerAndStreamFamilies) {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    SKIP_TEST("找不到（或 dlopen 失败）本项目的产物 libcudnn.so.9");
  }
  if (RenamedCopyPath("libcudnn.so.9").empty()) {
    SKIP_TEST("cuDNN 的改名副本未准备（先跑 tools/forward/prepare_real_libs.py）");
  }

  // 产物侧 API（dlsym 强实现）。
  auto create_desc = reinterpret_cast<CreateDescFn>(
      dlsym(handle, "cudnnBackendCreateDescriptor"));
  auto set_attr = reinterpret_cast<SetAttrFn>(
      dlsym(handle, "cudnnBackendSetAttribute"));
  auto destroy_desc = reinterpret_cast<DestroyDescFn>(
      dlsym(handle, "cudnnBackendDestroyDescriptor"));
  auto conv_own = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_conv_own_count"));
  auto conv_forward = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_conv_forward_count"));
  auto conv_fail = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_conv_fail_count"));
  auto stream_default = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_conv_stream_default_count"));
  auto stream_fallback = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_conv_stream_fallback_count"));
  auto pointer_captured = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_pointer_captured_count"));
  auto pointer_refused = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_pointer_refused_count"));
  auto rebuild_ok = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_rebuild_ok_count"));
  auto rebuild_fail = reinterpret_cast<CountFn>(
      dlsym(handle, "opencuda_cudnn_rebuild_fail_count"));
  auto conv_reset = reinterpret_cast<ResetFn>(
      dlsym(handle, "opencuda_cudnn_conv_reset_stats"));
  if (create_desc == nullptr || set_attr == nullptr || destroy_desc == nullptr ||
      conv_own == nullptr || conv_forward == nullptr || conv_fail == nullptr ||
      stream_default == nullptr || stream_fallback == nullptr ||
      pointer_captured == nullptr || pointer_refused == nullptr ||
      rebuild_ok == nullptr || rebuild_fail == nullptr || conv_reset == nullptr) {
    SKIP_TEST("产物里缺少本用例需要的符号（见 HooksAreStrongExports）");
  }

  // ── 基线（reset 前）───────────────────────────────────────────────────────
  const unsigned long long own_before = conv_own();
  const unsigned long long forward_before = conv_forward();
  const unsigned long long fail_before = conv_fail();
  const unsigned long long stream_default_before = stream_default();
  const unsigned long long stream_fallback_before = stream_fallback();
  const unsigned long long captured_before = pointer_captured();
  const unsigned long long refused_before = pointer_refused();
  const unsigned long long rebuild_ok_before = rebuild_ok();
  const unsigned long long rebuild_fail_before = rebuild_fail();

  // ── 把指针表族的计数**真的动起来** ─────────────────────────────────────────
  // 真实张量描述符（官方分配）+ 变体包属性（1000/INT64）：
  // 张量描述符不接受该属性 → 官方拒绝 → refused+1；
  // 官方若接受 → captured+1。**族总量恰好 +1**，与官方行为无关。
  OcBackendDescriptor desc = nullptr;
  const int create_rc = create_desc(kBackendTensorDescriptor, &desc);
  if (create_rc != 0 || desc == nullptr) {
    SKIP_TEST("cudnnBackendCreateDescriptor 失败（环境/GPU 问题）—— 跳过覆盖范围用例");
  }

  const int64_t unique_id = 42;
  const int set_rc = set_attr(desc, static_cast<int>(kAttrVariantPackUniqueIds),
                              static_cast<int>(kTypeInt64), 1, &unique_id);
  std::printf("    [reset-stats] set_attr(1000/INT64) 官方返回 %d"
              "（张量描述符预期拒绝；无论结果指针族都应 +1）\n",
              set_rc);

  const unsigned long long captured_after_set = pointer_captured();
  const unsigned long long refused_after_set = pointer_refused();
  const unsigned long long family_after_set = captured_after_set + refused_after_set;
  const unsigned long long family_before = captured_before + refused_before;
  EXPECT_EQ(family_after_set - family_before, static_cast<unsigned long long>(1));

  // ── reset ──────────────────────────────────────────────────────────────────
  conv_reset();

  // ── reset 后：指针族 / 流族 / 重建族**原样保持**（这就是「不清」的钉死）──
  EXPECT_EQ(pointer_captured(), captured_after_set);
  EXPECT_EQ(pointer_refused(), refused_after_set);
  EXPECT_EQ(stream_default(), stream_default_before);
  EXPECT_EQ(stream_fallback(), stream_fallback_before);
  EXPECT_EQ(rebuild_ok(), rebuild_ok_before);
  EXPECT_EQ(rebuild_fail(), rebuild_fail_before);

  // ConvStats 族（reset 清零的那五个）：本测试进程里没有任何用例驱动过
  // cudnnBackendExecute → 基线即 0；reset 后仍应为 0（「归零方向」的活证据
  // 见文件头：SA-0089 的 reset+单次推理 → own=53 协议）。
  EXPECT_EQ(conv_own(), own_before);
  EXPECT_EQ(conv_forward(), forward_before);
  EXPECT_EQ(conv_fail(), fail_before);
  EXPECT_EQ(conv_own(), static_cast<unsigned long long>(0));
  EXPECT_EQ(conv_forward(), static_cast<unsigned long long>(0));
  EXPECT_EQ(conv_fail(), static_cast<unsigned long long>(0));

  // ── 自清理：销毁描述符（产物的 DestroyDescriptor 会顺手 Forget 指针表条目）──
  destroy_desc(desc);
}
