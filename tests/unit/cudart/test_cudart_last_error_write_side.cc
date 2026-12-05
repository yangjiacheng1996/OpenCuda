// OpenCuda · 单元测试 · last-error 写侧插桩（SA-0055 / 0054b · ISSUE-0005 写侧闭环）
//
// 任务：T-fix-issue-0005b-last-error-instrument · SA-0055
// 规格依据：docs/reports/surface/SA-0053.md §4 的 S2/S3/S4 + §3 Q5（差距复现）
//           + docs/reports/surface/SA-0054.md §9（交接清单）。
//
// ── 测什么 ──────────────────────────────────────────────────────────────────
//
// 0054a 建了「状态容器 + 合并读」，但产物内当时没有任何写侧调用点 →
// 自研符号失败后产物的 cudaGetLastError 仍回 0（ISSUE-0005 的用户可见症状）。
// 0054b 把 15 个文件的漏斗（ToCudaError 本体）与 411 处裸校验接上了
// SetThreadLastError / OC_RETURN_ERR → 本文件做**产物级端到端**证明：
//
//   自研符号失败（返回非 0）→ 产物的 cudaPeekAtLastError 读得到且不清、
//   产物的 cudaGetLastError 取到**同一错误码**并清除、再读回 0。
//
// 这就是 SA-0053 Q5 的差距闭合证明（Q5 的 4 个输入里取 3 个 + 1 个漏斗
// 路径的非 1 码 + 1 个成功 no-op）。插桩前本文件的全部 EXPECT 中
// 「peek/get 读得到」部分都会是 0（差距实锤）。
//
// ── 为什么是产物级（dlsym）而不是直测 ───────────────────────────────────────
//
// 单测可执行文件不链接 src/libcudart/**（CMakeLists 只链 opencuda_core +
// tests/unit/**）→ 自研符号的实现只存在于产物 .so 里。写侧插桩是否生效
// 只能对产物验（dlsym 产物的导出符号）。产物的我们侧 TLS 与测试可执行
// 文件那份互相独立（版本脚本 local 化 + -Bsymbolic，last_error.h §五）；
// 官方侧是同一份（dlopen 按路径去重，SA-0053 Q8）。
//
// ── 状态卫生（§9.2.1 规矩 2 的同进程纪律）──────────────────────────────────
//
// 用例开头与结尾都清两侧：测试可执行文件实例（DrainBothSides）+ 产物实例
// （DrainProduct —— 产物的合并 get 每次最多清一侧 → 循环到净）。
//
// ── 输入的安全性（§9.2.1 规矩 3/4）──────────────────────────────────────────
//
// 全部输入都是**纯参数校验失败**或 SA-0045 已实测的驱动透传码，官方侧
// 均不段错误、不伪造句柄：
//   * cudaGetDeviceFlags(nullptr)        → 1（官方实测，Q1 电池同款纪律）
//   * cudaStreamCreateWithFlags(nullptr) → 1（SA-0053 Q5 原输入）
//   * cudaMemPoolCreate(nullptr,nullptr) → 1（SA-0053 Q5 原输入）
//   * cudaDeviceGetLimit(&v, 9)          → 215（SA-0045 实测驱动透传；
//                                          非 1 码 → 证明「等于该码」不是碰巧）
//   * cudaGetDeviceFlags(&f)             → 0（成功 → setter no-op，S3）
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 改名副本 / 产物没准备好 → SKIP（部署状态，不是代码缺陷；
// 同 cudart_test_support.h 的约定）。

#include <cuda_runtime_api.h>

#include <cstddef>

#include "common/last_error.h"
#include "cudart/cudart_test_support.h"
#include "test_framework.h"

namespace {

using opencuda::cudart_test::OfficialCopyPath;
using opencuda::cudart_test::OpenProduct;
using opencuda::cudart_test::ProductSymbol;

// ── 函数指针类型（显式写，与官方声明一致；不用 decltype 是为了 dlsym 直取）──
using GetFn = cudaError_t (*)(void);
using PeekFn = cudaError_t (*)(void);
using GetDeviceFlagsFn = cudaError_t (*)(unsigned int*);
using StreamCreateWithFlagsFn = cudaError_t (*)(cudaStream_t*, unsigned int);
using MemPoolCreateFn = cudaError_t (*)(cudaMemPool_t*, const struct cudaMemPoolProps*);
using DeviceGetLimitFn = cudaError_t (*)(size_t*, cudaLimit);

// 错误码常量（SA-0053 §8 的对照表）。
constexpr int kInvalidValue = 1;        // cudaErrorInvalidValue
constexpr int kUnsupportedLimit = 215;  // cudaErrorUnsupportedLimit（驱动透传）
constexpr int kSymbolNotFound = 500;    // 转发层故障码（只当故障信号，不当错误值）

// ── 清场①：测试可执行文件自己这份实例（我们侧 TLS + 官方侧）────────────────
//
// 与 test_cudart_last_error.cc 的同名 helper 同一逻辑（那份在匿名 namespace
// 里，跨文件不可见 → 这里自带一份）。GetMerged 每次最多清一侧 → 循环到净；
// 上限 8 圈防死循环；转发层坏了（恒 500）立即停。
void DrainBothSides() {
  for (int i = 0; i < 8; ++i) {
    const cudaError_t e = ::opencuda::error::GetMerged();
    if (e == cudaSuccess) {
      break;
    }
    if (static_cast<int>(e) == kSymbolNotFound) {
      break;
    }
  }
}

// ── 清场②：产物那份实例（产物的我们侧 TLS；顺带官方侧）──────────────────────
//
// 产物的合并 get 与直测版同语义（报谁清谁）→ 同样循环到净。
void DrainProduct(const GetFn& product_get) {
  for (int i = 0; i < 8; ++i) {
    const cudaError_t e = product_get();
    if (e == cudaSuccess) {
      break;
    }
    if (static_cast<int>(e) == kSymbolNotFound) {
      break;
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 自研符号失败 → 产物的 cudaGetLastError 回该码（ISSUE-0005 写侧闭环）
// ════════════════════════════════════════════════════════════════════════════
TEST(LastErrorWriteSide, ProductSelfImplementedFailureIsVisibleViaGetLastError) {
  if (OfficialCopyPath().empty()) {
    SKIP_TEST("改名副本未准备");
  }
  if (OpenProduct() == nullptr) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  GetFn product_get = ProductSymbol<GetFn>("cudaGetLastError");
  PeekFn product_peek = ProductSymbol<PeekFn>("cudaPeekAtLastError");
  GetDeviceFlagsFn product_get_flags = ProductSymbol<GetDeviceFlagsFn>("cudaGetDeviceFlags");
  StreamCreateWithFlagsFn product_stream_create =
      ProductSymbol<StreamCreateWithFlagsFn>("cudaStreamCreateWithFlags");
  MemPoolCreateFn product_mem_pool_create =
      ProductSymbol<MemPoolCreateFn>("cudaMemPoolCreate");
  DeviceGetLimitFn product_device_get_limit =
      ProductSymbol<DeviceGetLimitFn>("cudaDeviceGetLimit");
  if (product_get == nullptr || product_peek == nullptr || product_get_flags == nullptr ||
      product_stream_create == nullptr || product_mem_pool_create == nullptr ||
      product_device_get_limit == nullptr) {
    SKIP_TEST("产物里缺少被测符号");
  }

  DrainBothSides();
  DrainProduct(product_get);

  // 起点：两侧皆净。
  EXPECT_EQ(static_cast<int>(product_get()), static_cast<int>(cudaSuccess));

  // ── A. 裸校验路径（OC_RETURN_ERR）：出参 NULL → 1 ─────────────────────────
  //    插桩前：产物的 peek/get 都读不到（回 0）= ISSUE-0005。
  EXPECT_EQ(static_cast<int>(product_get_flags(nullptr)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(product_peek()), kInvalidValue);  // peek 不清（S4）
  EXPECT_EQ(static_cast<int>(product_peek()), kInvalidValue);
  EXPECT_EQ(static_cast<int>(product_get()), kInvalidValue);   // get 取走同一码
  EXPECT_EQ(static_cast<int>(product_get()), static_cast<int>(cudaSuccess));  // 已清

  // ── B. 裸校验路径（SA-0053 Q5 原输入 #1）：stream 出参 NULL → 1 ──────────
  EXPECT_EQ(static_cast<int>(product_stream_create(nullptr, 0)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(product_peek()), kInvalidValue);
  EXPECT_EQ(static_cast<int>(product_get()), kInvalidValue);
  EXPECT_EQ(static_cast<int>(product_get()), static_cast<int>(cudaSuccess));

  // ── C. 裸校验路径（SA-0053 Q5 原输入 #2）：poolProps NULL → 1 ────────────
  EXPECT_EQ(static_cast<int>(product_mem_pool_create(nullptr, nullptr)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(product_peek()), kInvalidValue);
  EXPECT_EQ(static_cast<int>(product_get()), kInvalidValue);
  EXPECT_EQ(static_cast<int>(product_get()), static_cast<int>(cudaSuccess));

  // ── D. 漏斗路径（ToCudaError 本体写）：limit=9 → 驱动透传 215 ────────────
  //    非 1 码 → 证明「get 回的是该调用的错误码」，不是碰巧撞上 1。
  //    （SA-0045 实测：官方 Get 对 limit 9 透传 215；本实现同一驱动调用。）
  size_t limit_value = 0;
  EXPECT_EQ(static_cast<int>(product_device_get_limit(&limit_value, static_cast<cudaLimit>(9))),
            kUnsupportedLimit);
  EXPECT_EQ(static_cast<int>(product_peek()), kUnsupportedLimit);
  EXPECT_EQ(static_cast<int>(product_get()), kUnsupportedLimit);
  EXPECT_EQ(static_cast<int>(product_get()), static_cast<int>(cudaSuccess));

  // ── E. 成功 no-op（S3）：成功调用不写也不清 ───────────────────────────────
  unsigned int flags = 0xDEADBEEFu;
  EXPECT_EQ(static_cast<int>(product_get_flags(&flags)), static_cast<int>(cudaSuccess));
  EXPECT_EQ(static_cast<int>(product_get()), static_cast<int>(cudaSuccess));

  DrainBothSides();
  DrainProduct(product_get);
}

}  // namespace
