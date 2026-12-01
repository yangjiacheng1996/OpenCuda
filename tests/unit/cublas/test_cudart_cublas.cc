// OpenCuda · 单元测试 · cuBLAS 经典 API 子系统的转发行为
//
// 任务：T-cublas-forward · SA-0014
// 被测符号（1 个）：cublasCreate_v2（coverage.csv：P1，实测 1 次）
//
// ── 本文件测什么 ─────────────────────────────────────────────────────────────
//
// 【要测】**转发行为**：
//   1. 官方那套语义被**原样透传**（返回值 / 错误码 / 出参）；
//   2. 符号解析确实落到**官方改名副本**上（dladdr 反查，§5.3 归属自检）；
//   3. 调用被**计数**（转发层即探针，§6.2）；
//   4. 转发失败时**不伪造成功**。
//
// 【不测】cuBLAS 语义本身 —— 「cublasCreate_v2 该返回什么」是**官方**的行为，
// 由差分测试框架（E4）负责比对（§9.2）。
//
// 正确姿势（tests/unit/test_template.md）：同一进程里同时拿到「官方那份」和
// 「我们这份」，**比对两者的返回值**。本文件不写死官方的错误码数值。
//
// ── ⚠️ 关于「无后缀的 cublasSgemm」这个遗留陷阱（SA-0015 实测）───────────────
//
// 官方头文件 cublas_api.h **只声明** cublasSgemm_v2，但 .so 里仍导出
// 无后缀的 cublasSgemm（旧原型）。调用它会打印
// "On entry to SGEMM parameter number 1 had an illegal value"，
// 然后**返回 SUCCESS 但结果全 0** —— 静默错误，比崩溃更危险。
//
// → **本项目不转发无后缀的 cublasSgemm**（也不在本文件里引用它）。
//   这条已写进 src/libcudart/cublas/cublas_handle_lifecycle.cc 的注释里。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/** 下的强定义。块注释里独占一行的签名会被误判成已实现。
// 本文件在 tests/ 下（不参与那个扫描），但仍只用 // 行注释，保持一致。

#include <cublas_api.h>

#include <cstring>
#include <string>
#include <utility>

#include "cublaslt/cublas_test_support.h"
#include "forward/forward_dispatch.h"
#include "opencuda/opencuda_forward.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::kCublasLibrary;
using opencuda::cublas_test::kCublasSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::cublas_test::OwnerPathOf;
using opencuda::cublas_test::RenamedCopyPath;
using opencuda::cublas_test::SameFile;

// 走转发层的公开入口 —— 与 OPENCUDA_FORWARD_LIBRARY 宏展开后**逐字同构**。
template <typename Fn, typename... Args>
cublasStatus_t Forward(const char* symbol, Args&&... args) {
  return opencuda::forward::ForwardCallInLibrary<Fn>(kCublasLibrary, symbol,
                                                     std::forward<Args>(args)...);
}

// 官方的裸函数指针类型（取自官方公开头文件 → 与官方实现逐字节一致）。
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 符号解析确实落到了「官方那份」（改名副本）
// ════════════════════════════════════════════════════════════════════════════

// 转发层解析出来的地址，归属必须是**官方改名副本**，绝不能是我们自己。
//
// 特别重要：cublasCreate_v2 只存在于 **libcublas.so.13**，
// 而本组另外 7 个符号只存在于 **libcublasLt.so.13** —— 两个不同的库。
// 所以「库标识 → soname」的映射必须对，否则要么解析不到、要么被归属自检拒绝。
TEST(CudartCublas, ResolvedSymbolBelongsToOfficialRenamedCopy) {
  const std::string copy_path = RenamedCopyPath(kCublasSoname);
  if (copy_path.empty()) {
    SKIP_TEST("cuBLAS 的改名副本未准备（先跑 tools/forward/prepare_real_libs.py）");
  }

  void* address = opencuda::forward::ResolveSymbolInLibrary(kCublasLibrary, "cublasCreate_v2");
  ASSERT_TRUE(address != nullptr);
  const std::string owner = OwnerPathOf(address);
  ASSERT_TRUE(!owner.empty());
  EXPECT_TRUE(SameFile(owner, copy_path));
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 官方语义被原样透传（同一个进程里，两边比对）
// ════════════════════════════════════════════════════════════════════════════

// cublasCreate_v2：官方那份 vs 我们这份，返回值与出参都必须一致。
//
// 出参是**句柄指针** —— 官方写回一个非空句柄。若我们的转发把指针吃掉了，
// 这里就会拿到调用前的哨兵值。
TEST(CudartCublas, CreateMatchesOfficialBehaviour) {
  CreateFn official_create = OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2");
  DestroyFn official_destroy = OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2");
  if (official_create == nullptr || official_destroy == nullptr) {
    SKIP_TEST("cuBLAS 的改名副本未准备（或符号缺失）");
  }

  // 官方那份。
  cublasHandle_t official_handle = nullptr;
  const cublasStatus_t official_rc = official_create(&official_handle);

  // 我们那份（走转发层）。
  cublasHandle_t our_handle = nullptr;
  const cublasStatus_t our_rc = Forward<CreateFn>("cublasCreate_v2", &our_handle);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  // 出参：两边要么都拿到非空句柄，要么都拿到空 —— 必须**一致**。
  EXPECT_EQ(our_handle == nullptr, official_handle == nullptr);

  // 清理：句柄由**官方**销毁（不走转发层，免得污染计数）。
  if (official_handle != nullptr) {
    official_destroy(official_handle);
  }
  if (our_handle != nullptr) {
    official_destroy(our_handle);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 调用计数（转发层即覆盖率探针，§6.2）
// ════════════════════════════════════════════════════════════════════════════

// cublasCreate_v2 每调用一次，计数 +1；转发出去的次数也 +1。
TEST(CudartCublas, CallCounterCountsEveryForwardedSymbol) {
  CreateFn official_create = OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2");
  DestroyFn official_destroy = OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2");
  if (official_create == nullptr || official_destroy == nullptr) {
    SKIP_TEST("cuBLAS 的改名副本未准备（或符号缺失）");
  }

  opencuda::forward::ResetCounts();

  cublasHandle_t handle = nullptr;
  Forward<CreateFn>("cublasCreate_v2", &handle);

  EXPECT_EQ(opencuda::forward::CallCount("cublasCreate_v2"), static_cast<uint64_t>(1));

  bool all_found = false;
  bool all_forwarded = true;
  for (const opencuda::forward::SymbolCount& item :
       opencuda::forward::SnapshotCounts()) {
    if (item.symbol == "cublasCreate_v2") {
      all_found = true;
      EXPECT_STR_EQ(item.library, kCublasLibrary);
      if (item.forwarded != item.calls) {
        all_forwarded = false;
      }
    }
  }
  EXPECT_TRUE(all_found);
  EXPECT_TRUE(all_forwarded);

  if (handle != nullptr) {
    official_destroy(handle);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 4. 不伪造成功
// ════════════════════════════════════════════════════════════════════════════

// 解析一个**不存在**的符号 → 转发层必须返回错误，绝不返回 CUBLAS_STATUS_SUCCESS。
TEST(CudartCublas, FailedForwardDoesNotFakeSuccess) {
  using MissingFn = cublasStatus_t (*)(void);
  MissingFn missing = opencuda::forward::ResolveAs<MissingFn>(
      "cublasSymbolThatDoesNotExist", kCublasLibrary);
  EXPECT_TRUE(missing == nullptr);

  const cublasStatus_t rc = opencuda::forward::ForwardCallInLibrary<MissingFn>(
      kCublasLibrary, "cublasSymbolThatDoesNotExist");
  EXPECT_NE(static_cast<int>(rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
}
