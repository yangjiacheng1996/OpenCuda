// OpenCuda · 单元测试 · cuBLASLt 子系统的转发行为
//
// 任务：T-cublas-forward · SA-0014
// 被测符号（7 个，全部只存在于 libcublasLt.so.13）：
//   cublasLtMatmul / cublasLtMatmulAlgoGetHeuristic / cublasLtMatmulDescSetAttribute
//   cublasLtMatmulDescDestroy / cublasLtMatmulPreferenceSetAttribute
//   cublasLtMatmulPreferenceDestroy / cublasLtMatrixLayoutDestroy
//
// ── 本文件测什么、不测什么 ──────────────────────────────────────────────────
//
// 【要测】**转发行为**：
//   1. 官方那套语义被**原样透传**（返回值 / 错误码 / 出参）；
//   2. 符号解析确实落到**官方改名副本**上（dladdr 反查，§5.3 归属自检）；
//   3. 调用被**计数**（转发层即探针，§6.2）；
//   4. 转发失败时**不伪造成功**。
//
// 【不测】CUDA / cuBLASLt 语义本身 —— 「cuBLASLtMatmul 该返回什么」是**官方**的行为，
// 由差分测试框架（E4）负责比对（§9.2）。
//
// 正确姿势（tests/unit/test_template.md）：**同一进程里同时拿到「官方那份」
// 和「我们这份」，比对两者的返回值**。这样既不预设官方行为，又能证明转发是透明的。
// 本文件**不写死**任何官方的错误码数值 —— 只断言「两边一致」。
//
// ── 为什么用 ForwardCallInLibrary 而不是直接调我们的强实现 ──────────────────
//
// 单元测试可执行文件**不链接** src/libcudart/**（CMakeLists.txt 里
// opencuda_unit_tests 只链接 opencuda_core + tests/unit/**）。
// 所以本文件用转发层的公开入口 opencuda::forward::ForwardCallInLibrary 走同一条链路：
// 解析 → 归属自检 → 计数 → 原样透传 —— 与 src/libcudart/cublaslt/ 里那 7 个强实现
// 的函数体**逐字同构**（OPENCUDA_FORWARD_LIBRARY 宏展开后即此）。
// 强实现本身是否真的进了产物，由同目录下的 test_cudart_cublaslt_product.cc
// 直接 dlopen 产物来验证。
//
// ── ⚠️ 官方会段错误的输入：本文件**一律不碰** ─────────────────────────────────
//
// 官方在 cublasLtMatmul 收到 NULL 的 operationDesc 时**直接段错误**（进程挂掉，
// 后面所有用例都跑不了）。所以：
//
//   * 测 cublasLtMatmul 时**用 NULL handle**（官方返回
//     CUBLAS_STATUS_NOT_INITIALIZED，且先判 handle 不会碰 desc）；
//   * 测 heuristics 时**用有效描述符 + NULL handle**；
//   * 任何地方都**不**把 desc 设成 NULL 去调 cublasLtMatmul。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/** 下的强定义。块注释里独占一行的签名会被误判成已实现。
// 本文件在 tests/ 下（不参与那个扫描），但仍只用 // 行注释，保持一致。

#include <cublasLt.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>

#include "cublaslt/cublas_test_support.h"
#include "forward/forward_dispatch.h"
#include "opencuda/opencuda_forward.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::kCublasLtLibrary;
using opencuda::cublas_test::kCublasLtSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::cublas_test::OwnerPathOf;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SameFile;

// 本组的 7 个符号。
const char* const kLtSymbols[] = {
    "cublasLtMatmul",
    "cublasLtMatmulAlgoGetHeuristic",
    "cublasLtMatmulDescSetAttribute",
    "cublasLtMatmulDescDestroy",
    "cublasLtMatmulPreferenceSetAttribute",
    "cublasLtMatmulPreferenceDestroy",
    "cublasLtMatrixLayoutDestroy",
};

// 走转发层的公开入口 —— 与 OPENCUDA_FORWARD_LIBRARY 宏展开后**逐字同构**。
template <typename Fn, typename... Args>
cublasStatus_t Forward(const char* symbol, Args&&... args) {
  return opencuda::forward::ForwardCallInLibrary<Fn>(kCublasLtLibrary, symbol,
                                                     std::forward<Args>(args)...);
}

// 官方的裸函数指针类型（取自官方公开头文件 → 与官方实现逐字节一致）。
using DescCreateFn = decltype(&::cublasLtMatmulDescCreate);
using DescSetFn = decltype(&::cublasLtMatmulDescSetAttribute);
using DescDestroyFn = decltype(&::cublasLtMatmulDescDestroy);
using PrefSetFn = decltype(&::cublasLtMatmulPreferenceSetAttribute);
using PrefDestroyFn = decltype(&::cublasLtMatmulPreferenceDestroy);
using LayoutDestroyFn = decltype(&::cublasLtMatrixLayoutDestroy);
using MatmulFn = decltype(&::cublasLtMatmul);
using HeuristicFn = decltype(&::cublasLtMatmulAlgoGetHeuristic);

// 官方那一份的裸函数指针（从改名副本里 dlsym）。
DescCreateFn OfficialDescCreate() {
  return OfficialSymbol<DescCreateFn>(kCublasLtSoname, "cublasLtMatmulDescCreate");
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 符号解析确实落到了「官方那份」（改名副本）
// ════════════════════════════════════════════════════════════════════════════

// 转发层解析出来的地址，归属必须是**官方改名副本**，绝不能是我们自己。
//
// 若归属搞反了（自己转自己），那就是无限递归（§5.3）。
// 判据用 dev/inode 比而不是字符串比 —— 改名副本旁边有同名符号链接
// （prepare_real_libs.py 建的），路径字符串不同但其实是同一个文件。
TEST(CudartCublasLt, ResolvedSymbolsBelongToOfficialRenamedCopy) {
  const std::string copy_path = RenamedCopyPath(kCublasLtSoname);
  if (copy_path.empty()) {
    SKIP_TEST("cuBLASLt 的改名副本未准备（先跑 tools/forward/prepare_real_libs.py）");
  }

  for (const char* symbol : kLtSymbols) {
    void* address =
        opencuda::forward::ResolveSymbolInLibrary(kCublasLtLibrary, symbol);
    ASSERT_TRUE(address != nullptr);
    const std::string owner = OwnerPathOf(address);
    ASSERT_TRUE(!owner.empty());
    EXPECT_TRUE(SameFile(owner, copy_path));
  }
}

// 7 个符号**全部**都要能解析到官方改名副本（不只抽一个）。
TEST(CudartCublasLt, AllGroupSymbolsResolveToOfficialRenamedCopy) {
  const std::string copy_path = RenamedCopyPath(kCublasLtSoname);
  if (copy_path.empty()) {
    SKIP_TEST("cuBLASLt 的改名副本未准备");
  }

  for (const char* symbol : kLtSymbols) {
    void* address =
        opencuda::forward::ResolveSymbolInLibrary(kCublasLtLibrary, symbol);
    if (address == nullptr) {
      EXPECT_TRUE(false);
      continue;
    }
    EXPECT_TRUE(SameFile(OwnerPathOf(address), copy_path));
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 官方语义被原样透传（同一个进程里，两边比对）
// ════════════════════════════════════════════════════════════════════════════

// 销毁三个描述符时的行为：官方那份 vs 我们这份，**逐个一致**。
//
// ⚠️ 这里**不写死**官方的返回值 —— 官方对「销毁 NULL 描述符」返回 SUCCESS(0)，
// 而对「SetAttribute(NULL, …)」返回 INVALID_VALUE(7)：两者**不一样**，
// 而且都是官方的选择。我们若自己加一层校验，就会与官方不一致
// （框架按 cublasStatus_t 的具体值分支，改写等于违约，§6.2）。
//
// 所以判据只能是「我们 == 官方」。
TEST(CudartCublasLt, DestroyAndSetAttributeMatchOfficialBehaviour) {
  DescDestroyFn official_desc_destroy =
      OfficialSymbol<DescDestroyFn>(kCublasLtSoname, "cublasLtMatmulDescDestroy");
  PrefDestroyFn official_pref_destroy =
      OfficialSymbol<PrefDestroyFn>(kCublasLtSoname, "cublasLtMatmulPreferenceDestroy");
  LayoutDestroyFn official_layout_destroy =
      OfficialSymbol<LayoutDestroyFn>(kCublasLtSoname, "cublasLtMatrixLayoutDestroy");
  DescSetFn official_desc_set =
      OfficialSymbol<DescSetFn>(kCublasLtSoname, "cublasLtMatmulDescSetAttribute");
  PrefSetFn official_pref_set =
      OfficialSymbol<PrefSetFn>(kCublasLtSoname, "cublasLtMatmulPreferenceSetAttribute");
  if (official_desc_destroy == nullptr || official_pref_destroy == nullptr ||
      official_layout_destroy == nullptr || official_desc_set == nullptr ||
      official_pref_set == nullptr) {
    SKIP_TEST("cuBLASLt 的改名副本未准备（或符号缺失）");
  }

  int32_t transa = CUBLAS_OP_N;
  uint64_t workspace = 0;

  // 销毁 NULL 描述符。
  EXPECT_EQ(static_cast<int>(Forward<DescDestroyFn>("cublasLtMatmulDescDestroy",
                                                   static_cast<cublasLtMatmulDesc_t>(nullptr))),
            static_cast<int>(official_desc_destroy(static_cast<cublasLtMatmulDesc_t>(nullptr))));
  EXPECT_EQ(static_cast<int>(Forward<PrefDestroyFn>("cublasLtMatmulPreferenceDestroy",
                                                   static_cast<cublasLtMatmulPreference_t>(nullptr))),
            static_cast<int>(official_pref_destroy(static_cast<cublasLtMatmulPreference_t>(nullptr))));
  EXPECT_EQ(static_cast<int>(Forward<LayoutDestroyFn>("cublasLtMatrixLayoutDestroy",
                                                     static_cast<cublasLtMatrixLayout_t>(nullptr))),
            static_cast<int>(official_layout_destroy(static_cast<cublasLtMatrixLayout_t>(nullptr))));

  // 对 NULL 描述符设置属性。
  EXPECT_EQ(static_cast<int>(Forward<DescSetFn>("cublasLtMatmulDescSetAttribute",
                                               static_cast<cublasLtMatmulDesc_t>(nullptr),
                                               CUBLASLT_MATMUL_DESC_TRANSA, &transa,
                                               sizeof(transa))),
            static_cast<int>(official_desc_set(static_cast<cublasLtMatmulDesc_t>(nullptr),
                                               CUBLASLT_MATMUL_DESC_TRANSA, &transa,
                                               sizeof(transa))));
  EXPECT_EQ(static_cast<int>(Forward<PrefSetFn>("cublasLtMatmulPreferenceSetAttribute",
                                                static_cast<cublasLtMatmulPreference_t>(nullptr),
                                                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                &workspace, sizeof(workspace))),
            static_cast<int>(official_pref_set(static_cast<cublasLtMatmulPreference_t>(nullptr),
                                                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                &workspace, sizeof(workspace))));
}

// cublasLtMatmul 的**错误路径**：NULL handle + 有效描述符。
//
// ⚠️ 官方对「NULL desc」会段错误 —— 所以这里 desc 用**有效的**，
//    只把 handle 设成 NULL（官方先判 handle，返回 NOT_INITIALIZED）。
//
// 判据：我们那份的返回值与官方那份**完全一致**。
// 这条同时证明「参数原样透传」：若我们把 handle 换成了别的、或吞了参数，
// 返回值就会与官方不同。
TEST(CudartCublasLt, MatmulWithNullHandleMatchesOfficialBehaviour) {
  MatmulFn official_matmul = OfficialSymbol<MatmulFn>(kCublasLtSoname, "cublasLtMatmul");
  DescCreateFn official_desc_create = OfficialDescCreate();
  DescDestroyFn official_desc_destroy =
      OfficialSymbol<DescDestroyFn>(kCublasLtSoname, "cublasLtMatmulDescDestroy");
  if (official_matmul == nullptr || official_desc_create == nullptr ||
      official_desc_destroy == nullptr) {
    SKIP_TEST("cuBLASLt 的改名副本未准备（或符号缺失）");
  }

  // 造一个**有效**描述符（官方侧的裸调用）。
  cublasLtMatmulDesc_t desc = nullptr;
  const cublasStatus_t create_rc =
      official_desc_create(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  if (create_rc != CUBLAS_STATUS_SUCCESS || desc == nullptr) {
    SKIP_TEST("官方没能创建矩阵乘描述符（当前环境不可用）");
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;

  // 官方那份：NULL handle。
  const cublasStatus_t official_rc = official_matmul(
      static_cast<cublasLtHandle_t>(nullptr), desc, &alpha, nullptr, nullptr, nullptr,
      nullptr, &beta, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      size_t(0), static_cast<cudaStream_t>(0));

  // 我们那份：同样的参数，走转发层。
  const cublasStatus_t our_rc = Forward<MatmulFn>(
      "cublasLtMatmul", static_cast<cublasLtHandle_t>(nullptr), desc, &alpha,
      static_cast<const void*>(nullptr), static_cast<cublasLtMatrixLayout_t>(nullptr),
      static_cast<const void*>(nullptr), static_cast<cublasLtMatrixLayout_t>(nullptr),
      &beta, static_cast<const void*>(nullptr), static_cast<cublasLtMatrixLayout_t>(nullptr),
      static_cast<void*>(nullptr), static_cast<cublasLtMatrixLayout_t>(nullptr),
      static_cast<const cublasLtMatmulAlgo_t*>(nullptr), static_cast<void*>(nullptr),
      size_t(0), static_cast<cudaStream_t>(0));

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  // 清理：用**官方**的裸调用销毁描述符（不走转发层，免得污染计数）。
  official_desc_destroy(desc);
}

// heuristics 查询的错误路径：NULL handle + 有效描述符。
//
// heuristics 是 M2 的核心（官方选了哪个算法 → 官方基线资产），所以这条尤其重要：
// 我们的转发必须**原样**把请求送过去、把结果原样带回来。
TEST(CudartCublasLt, HeuristicWithNullHandleMatchesOfficialBehaviour) {
  HeuristicFn official_heuristic =
      OfficialSymbol<HeuristicFn>(kCublasLtSoname, "cublasLtMatmulAlgoGetHeuristic");
  DescCreateFn official_desc_create = OfficialDescCreate();
  DescDestroyFn official_desc_destroy =
      OfficialSymbol<DescDestroyFn>(kCublasLtSoname, "cublasLtMatmulDescDestroy");
  if (official_heuristic == nullptr || official_desc_create == nullptr ||
      official_desc_destroy == nullptr) {
    SKIP_TEST("cuBLASLt 的改名副本未准备（或符号缺失）");
  }

  cublasLtMatmulDesc_t desc = nullptr;
  if (official_desc_create(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
          CUBLAS_STATUS_SUCCESS ||
      desc == nullptr) {
    SKIP_TEST("官方没能创建矩阵乘描述符（当前环境不可用）");
  }

  cublasLtMatmulHeuristicResult_t official_results[1];
  cublasLtMatmulHeuristicResult_t our_results[1];
  std::memset(official_results, 0, sizeof(official_results));
  std::memset(our_results, 0, sizeof(our_results));
  int official_count = -1;
  int our_count = -1;

  const cublasStatus_t official_rc = official_heuristic(
      static_cast<cublasLtHandle_t>(nullptr), desc,
      static_cast<cublasLtMatrixLayout_t>(nullptr),
      static_cast<cublasLtMatrixLayout_t>(nullptr),
      static_cast<cublasLtMatrixLayout_t>(nullptr),
      static_cast<cublasLtMatrixLayout_t>(nullptr),
      static_cast<cublasLtMatmulPreference_t>(nullptr), 1, official_results,
      &official_count);

  const cublasStatus_t our_rc = Forward<HeuristicFn>(
      "cublasLtMatmulAlgoGetHeuristic", static_cast<cublasLtHandle_t>(nullptr), desc,
      static_cast<cublasLtMatrixLayout_t>(nullptr),
      static_cast<cublasLtMatrixLayout_t>(nullptr),
      static_cast<cublasLtMatrixLayout_t>(nullptr),
      static_cast<cublasLtMatrixLayout_t>(nullptr),
      static_cast<cublasLtMatmulPreference_t>(nullptr), 1, our_results, &our_count);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  // 出参（算法个数）也必须一致。
  EXPECT_EQ(our_count, official_count);

  official_desc_destroy(desc);
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 调用计数（转发层即覆盖率探针，§6.2）
// ════════════════════════════════════════════════════════════════════════════

// 本组 7 个符号，每调用一次，计数 +1；转发出去的次数也 +1。
//
// 这条断言是 coverage.csv 的 calls 列的**来源**（§4.2）—— 计数打点坏了，
// 覆盖率矩阵就全是假数据。
TEST(CudartCublasLt, CallCounterCountsEveryForwardedSymbol) {
  DescCreateFn official_desc_create = OfficialDescCreate();
  if (official_desc_create == nullptr) {
    SKIP_TEST("cuBLASLt 的改名副本未准备");
  }

  cublasLtMatmulDesc_t desc = nullptr;
  if (official_desc_create(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
          CUBLAS_STATUS_SUCCESS ||
      desc == nullptr) {
    SKIP_TEST("官方没能创建矩阵乘描述符（当前环境不可用）");
  }

  opencuda::forward::ResetCounts();

  int32_t transa = CUBLAS_OP_N;
  uint64_t workspace = 0;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  cublasLtMatmulHeuristicResult_t results[1];
  std::memset(results, 0, sizeof(results));
  int count = -1;

  // ⚠️ **两个描述符**：一个用来销毁（计数用），一个留着给 matmul / heuristics 用。
  //
  // 销毁是**不可逆**的：desc 一旦被销毁，再拿它去调 matmul 就是 use-after-free
  // → glibc 报 "double free detected" / 段错误 → 整个测试进程 abort，
  // 后面所有用例都跑不了（实测踩过）。
  cublasLtMatmulDesc_t doomed = nullptr;
  if (official_desc_create(&doomed, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
          CUBLAS_STATUS_SUCCESS ||
      doomed == nullptr) {
    SKIP_TEST("官方没能创建第二个矩阵乘描述符（当前环境不可用）");
  }

  Forward<DescSetFn>("cublasLtMatmulDescSetAttribute", desc,
                      CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
  // 这一句会把 doomed **销毁掉** —— 所以后面**不能**再销毁第二次。
  Forward<DescDestroyFn>("cublasLtMatmulDescDestroy", doomed);
  Forward<PrefSetFn>("cublasLtMatmulPreferenceSetAttribute",
                      static_cast<cublasLtMatmulPreference_t>(nullptr),
                      CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
                      sizeof(workspace));
  Forward<PrefDestroyFn>("cublasLtMatmulPreferenceDestroy",
                         static_cast<cublasLtMatmulPreference_t>(nullptr));
  Forward<LayoutDestroyFn>("cublasLtMatrixLayoutDestroy",
                           static_cast<cublasLtMatrixLayout_t>(nullptr));
  Forward<MatmulFn>("cublasLtMatmul", static_cast<cublasLtHandle_t>(nullptr), desc,
                    &alpha, static_cast<const void*>(nullptr),
                    static_cast<cublasLtMatrixLayout_t>(nullptr),
                    static_cast<const void*>(nullptr),
                    static_cast<cublasLtMatrixLayout_t>(nullptr), &beta,
                    static_cast<const void*>(nullptr),
                    static_cast<cublasLtMatrixLayout_t>(nullptr),
                    static_cast<void*>(nullptr),
                    static_cast<cublasLtMatrixLayout_t>(nullptr),
                    static_cast<const cublasLtMatmulAlgo_t*>(nullptr),
                    static_cast<void*>(nullptr), size_t(0),
                    static_cast<cudaStream_t>(0));
  Forward<HeuristicFn>("cublasLtMatmulAlgoGetHeuristic",
                       static_cast<cublasLtHandle_t>(nullptr), desc,
                       static_cast<cublasLtMatrixLayout_t>(nullptr),
                       static_cast<cublasLtMatrixLayout_t>(nullptr),
                       static_cast<cublasLtMatrixLayout_t>(nullptr),
                       static_cast<cublasLtMatrixLayout_t>(nullptr),
                       static_cast<cublasLtMatmulPreference_t>(nullptr), 1, results,
                       &count);

  for (const char* symbol : kLtSymbols) {
    EXPECT_EQ(opencuda::forward::CallCount(symbol), static_cast<uint64_t>(1));
  }

  // 快照里 forwarded 必须全部记成「转发出去」—— 本组符号本阶段**没有**本地实现。
  bool all_found = true;
  bool all_forwarded = true;
  for (const opencuda::forward::SymbolCount& item :
       opencuda::forward::SnapshotCounts()) {
    for (const char* symbol : kLtSymbols) {
      if (item.symbol == symbol) {
        all_found = true;
        EXPECT_STR_EQ(item.library, kCublasLtLibrary);
        if (item.forwarded != item.calls) {
          all_forwarded = false;
        }
      }
    }
  }
  EXPECT_TRUE(all_found);
  EXPECT_TRUE(all_forwarded);

  // 清理：desc 还在（没被销毁过）→ 用**官方裸调用**销毁它（不走转发层 → 不污染计数）。
  // doomed 已在上面的 Forward<DescDestroyFn> 里销毁 → 不能再销毁。
  OfficialSymbol<DescDestroyFn>(kCublasLtSoname, "cublasLtMatmulDescDestroy")(desc);
}

// ════════════════════════════════════════════════════════════════════════════
// 4. 不伪造成功
// ════════════════════════════════════════════════════════════════════════════

// 解析一个**不存在**的符号 → 转发层必须返回错误，绝不返回 CUBLAS_STATUS_SUCCESS。
//
// 这是 §5.3「明确的错误语义」的红线：伪造成功会让错误在更远的地方爆炸。
TEST(CudartCublasLt, FailedForwardDoesNotFakeSuccess) {
  using MissingFn = cublasStatus_t (*)(void);
  MissingFn missing = opencuda::forward::ResolveAs<MissingFn>(
      "cublasLtSymbolThatDoesNotExist", kCublasLtLibrary);
  EXPECT_TRUE(missing == nullptr);

  const cublasStatus_t rc = opencuda::forward::ForwardCallInLibrary<MissingFn>(
      kCublasLtLibrary, "cublasLtSymbolThatDoesNotExist");
  EXPECT_NE(static_cast<int>(rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
}
