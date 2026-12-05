// OpenCuda · 单元测试 · last-error 合并语义（SA-0054a / ISSUE-0005 读侧）
//
// 任务：T-fix-issue-0005a-last-error-semantics · SA-0054
// 规格依据：docs/reports/surface/SA-0053.md §4 的 S1–S7 + §一 的 PM 拍板。
//
// ── 测什么 ──────────────────────────────────────────────────────────────────
//
// 0054a 只建「状态容器 + 合并读」，写侧插桩在 0054b → 本文件用
// **直接调 SetThreadLastError** 代替真实失败路径，证明读侧语义正确
// （任务书 §七.4 的约定）：
//
//   1. S4：get 清 / peek 不清 / 清后再 get 回 0；
//   2. S3：setter 对 cudaSuccess 是 no-op（成功不写也不清）；
//   3. S1：状态 per-thread（线程 A 写 → 线程 B 读 = 0）；
//   4. 「报谁清谁」：报我们侧时**只清我们侧**，官方 pending 保留给下一次读
//      （Q9-seq2 策略 A：reads=(1,101,0) 不丢错误）；
//   5. **反例复现**：naive「总是先 drain 官方」会静默丢官方错误
//      （Q9-seq2-G3 的 reads=(1,0) 模式）—— 在本文件里用直连转发调用
//      复现该丢失，并对照策略 A 的无损；
//   6. 决策②：合并读「读官方」经转发层 → calls 计数 +1；我们侧命中短路
//      → 不打点（计数诚实）；
//   7. 产物级：dlsym 产物的 cudaGetLastError / cudaPeekAtLastError，
//      验「合并读官方」端到端（经产物的转发符号失败 → 产物 get/peek 读得到）。
//
// ── 两层实例的关系（为什么直测与产物测要分开）──────────────────────────────
//
// 单测可执行文件**不链接** src/libcudart/**（CMakeLists 只链 opencuda_core +
// tests/unit/**）→ 直测用 common/last_error.h 的 inline 定义（可执行文件这份
// 实例）；产物级用 dlsym 产物 .so 的导出符号（.so 那份实例）。两份实例的
// **我们侧** TLS 互相独立（版本脚本 local 化 + -Bsymbolic，见 last_error.h §五）；
// 但**官方侧**是同一份 —— 都经改名副本（dlopen 按路径去重，SA-0053 Q8 实证）。
// 0054a 产物内没有任何写侧调用点 → 产物侧我们状态恒 0，合并读 == 官方读。
//
// ── 状态卫生（§9.2.1 规矩 2 的同进程纪律）──────────────────────────────────
//
// 官方侧状态是**进程级共享**的（主线程那一份）→ 每个用例开头与结尾都
// DrainBothSides()，不把状态留给别的用例（也不受别的用例残留影响）。
//
// ── 不进本文件的输入（AGENTS.md §9.2.1）────────────────────────────────────
//
//   * 官方 cudaIpcGetMemHandle(nullptr, 合法devPtr) 会段错误（SA-0053 §5.6-②）
//     → 永不进任何测试；
//   * 伪造句柄类错误路径（官方段错误）→ 官方侧写入一律用**纯参数校验失败**
//     的 cudaSetDevice(-1)（Q1 电池同款，不碰 GPU、不崩）。
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 改名副本没准备好 → SKIP（部署状态，不是代码缺陷；同 cudart_test_support.h）。

#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>
#include <thread>

#include "common/last_error.h"
#include "cudart/cudart_test_support.h"
#include "forward/forward_dispatch.h"
#include "test_framework.h"

namespace {

using opencuda::cudart_test::OfficialSymbol;
using opencuda::cudart_test::ProductSymbol;

// ── 函数指针类型（显式写，与官方声明一致；不用 decltype 是为了 dlsym 直取）──
using SetDeviceFn = cudaError_t (*)(int);
using GetFn = cudaError_t (*)(void);
using PeekFn = cudaError_t (*)(void);

// 官方实测常量（SA-0053 Q1：cudaSetDevice(-1) → 101 并写 last-error）。
constexpr int kInvalidDevice = 101;  // cudaErrorInvalidDevice
constexpr int kInvalidValue = 1;     // cudaErrorInvalidValue
constexpr int kSymbolNotFound = 500; // cudaErrorSymbolNotFound（转发层故障码）

// ── 状态卫生：把两侧（我们侧直测实例 + 官方侧改名副本）读净 ────────────────
//
// GetMerged 每次最多清一侧（报谁清谁）→ 循环到净。上限 8 圈防死循环；
// 转发层坏了（解析失败恒回 500）时立即停 —— 500 在这里只当「故障信号」用，
// 不当错误值断言（本文件的官方写入只会产生 101）。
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

// 官方侧写入器：经**改名副本**的 cudaSetDevice(-1) 把 101 写进官方侧
// per-thread 状态（纯参数校验失败；SA-0053 Q1 同款）。
// 返回官方 rc；!= 101 说明环境异常 → 调用方 SKIP。
cudaError_t WriteOfficialState() {
  SetDeviceFn official_set = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
  if (official_set == nullptr) {
    return cudaErrorUnknown;
  }
  return official_set(-1);
}

// 官方侧直接 peek（绕过我们的合并读，用于观察「官方那份状态」本身）。
cudaError_t OfficialPeek() {
  PeekFn official_peek = OfficialSymbol<PeekFn>("cudaPeekAtLastError");
  if (official_peek == nullptr) {
    return cudaErrorUnknown;
  }
  return official_peek();
}

// ════════════════════════════════════════════════════════════════════════════
// 1. S4：get 取走即清；peek 不清；清后再 get 回 0
// ════════════════════════════════════════════════════════════════════════════
TEST(LastError, GetClearsWhilePeekDoesNot) {
  if (opencuda::cudart_test::OfficialCopyPath().empty()) {
    SKIP_TEST("改名副本未准备");
  }
  DrainBothSides();
  ::opencuda::error::SetThreadLastError(static_cast<cudaError_t>(kInvalidValue));

  // peek 不清：连续两次必须同值。
  EXPECT_EQ(static_cast<int>(::opencuda::error::PeekMerged()), kInvalidValue);
  EXPECT_EQ(static_cast<int>(::opencuda::error::PeekMerged()), kInvalidValue);

  // get 取走。
  EXPECT_EQ(static_cast<int>(::opencuda::error::GetMerged()), kInvalidValue);

  // 清后再读都是 0。
  EXPECT_EQ(static_cast<int>(::opencuda::error::PeekMerged()), static_cast<int>(cudaSuccess));
  EXPECT_EQ(static_cast<int>(::opencuda::error::GetMerged()), static_cast<int>(cudaSuccess));

  DrainBothSides();
}

// ════════════════════════════════════════════════════════════════════════════
// 2. S3：成功调用不写也不清（setter 对 cudaSuccess 是 no-op）
// ════════════════════════════════════════════════════════════════════════════
TEST(LastError, SuccessIsNoOpNeitherWritesNorClears) {
  if (opencuda::cudart_test::OfficialCopyPath().empty()) {
    SKIP_TEST("改名副本未准备");
  }
  DrainBothSides();

  // 干净状态下写成功 → 仍然干净。
  ::opencuda::error::SetThreadLastError(cudaSuccess);
  EXPECT_EQ(static_cast<int>(::opencuda::error::PeekMerged()), static_cast<int>(cudaSuccess));
  EXPECT_EQ(static_cast<int>(::opencuda::error::GetMerged()), static_cast<int>(cudaSuccess));

  // 有未读错误时写成功 → **不清**（官方 Q6 实测：成功调用保留旧值）。
  ::opencuda::error::SetThreadLastError(static_cast<cudaError_t>(kInvalidDevice));
  ::opencuda::error::SetThreadLastError(cudaSuccess);
  EXPECT_EQ(static_cast<int>(::opencuda::error::GetMerged()), kInvalidDevice);

  DrainBothSides();
}

// ════════════════════════════════════════════════════════════════════════════
// 3. S1：状态是 per-thread 的（线程 A 写 → 线程 B 读 = 0）
// ════════════════════════════════════════════════════════════════════════════
TEST(LastError, StateIsThreadLocal) {
  if (opencuda::cudart_test::OfficialCopyPath().empty()) {
    SKIP_TEST("改名副本未准备");
  }
  DrainBothSides();
  ::opencuda::error::SetThreadLastError(static_cast<cudaError_t>(kInvalidDevice));

  int thread_peek = -1;
  int thread_get = -1;
  int thread_get2 = -1;
  std::thread worker([&]() {
    // 新线程：我们侧与官方侧都应该是干净的（两侧状态都是 per-thread）。
    thread_peek = static_cast<int>(::opencuda::error::PeekMerged());
    thread_get = static_cast<int>(::opencuda::error::GetMerged());
    thread_get2 = static_cast<int>(::opencuda::error::GetMerged());
  });
  worker.join();

  EXPECT_EQ(thread_peek, static_cast<int>(cudaSuccess));
  EXPECT_EQ(thread_get, static_cast<int>(cudaSuccess));
  EXPECT_EQ(thread_get2, static_cast<int>(cudaSuccess));

  // 主线程的状态不受影响。
  EXPECT_EQ(static_cast<int>(::opencuda::error::GetMerged()), kInvalidDevice);

  DrainBothSides();
}

// ════════════════════════════════════════════════════════════════════════════
// 4. 「报谁清谁」（Q9-seq2 策略 A）：报我们侧时只清我们侧，官方 pending 保留
// ════════════════════════════════════════════════════════════════════════════
TEST(LastError, ReportWhomClearWhomKeepsOfficialPending) {
  if (opencuda::cudart_test::OfficialCopyPath().empty()) {
    SKIP_TEST("改名副本未准备");
  }
  DrainBothSides();

  // 官方侧先有一个新错误（101），我们侧后有一个旧错误（1）—— 混序场景。
  ASSERT_EQ(static_cast<int>(WriteOfficialState()), kInvalidDevice);
  ::opencuda::error::SetThreadLastError(static_cast<cudaError_t>(kInvalidValue));

  // peek：报我们侧（ours 优先），两侧都不清。
  EXPECT_EQ(static_cast<int>(::opencuda::error::PeekMerged()), kInvalidValue);
  EXPECT_EQ(static_cast<int>(OfficialPeek()), kInvalidDevice);

  // 第一次 get：报我们侧（ours 优先）。
  EXPECT_EQ(static_cast<int>(::opencuda::error::GetMerged()), kInvalidValue);

  // **关键断言**：报的是我们侧 → 只清我们侧，官方 pending 必须还在
  // （naive drain 会在这里把官方清掉 = Q9-seq2-G3 的丢失）。
  EXPECT_EQ(static_cast<int>(OfficialPeek()), kInvalidDevice);

  // 第二次 get：报官方侧（取走即清官方）。
  EXPECT_EQ(static_cast<int>(::opencuda::error::GetMerged()), kInvalidDevice);
  EXPECT_EQ(static_cast<int>(OfficialPeek()), static_cast<int>(cudaSuccess));

  // 第三次：两侧皆空 → 0。
  EXPECT_EQ(static_cast<int>(::opencuda::error::GetMerged()), static_cast<int>(cudaSuccess));

  DrainBothSides();
}

// ════════════════════════════════════════════════════════════════════════════
// 5. 反例复现：naive「总是先 drain 官方」静默丢官方错误（Q9-seq2-G3 模式）
// ════════════════════════════════════════════════════════════════════════════
//
// 本用例**故意**用被禁止的策略 B 写一遍读逻辑（直连转发调用，不经合并读），
// 复现 SA-0053 实测的 reads=(1,0) 丢失，再对照策略 A 的 reads=(1,101,0)。
// 它是 last_error.h §三.2「禁止 naive drain」的实证锚点 —— 谁将来想把
// GetMerged 改成「总是 drain」，这条会先红。
TEST(LastError, NaiveDrainLosesOfficialErrorAndStrategyAFixesIt) {
  if (opencuda::cudart_test::OfficialCopyPath().empty()) {
    SKIP_TEST("改名副本未准备");
  }
  DrainBothSides();

  // ── 策略 B（禁止）：每次 get 都先 drain 官方，再报我们侧 ────────────────
  ASSERT_EQ(static_cast<int>(WriteOfficialState()), kInvalidDevice);  // 官方新错 101
  ::opencuda::error::SetThreadLastError(static_cast<cudaError_t>(kInvalidValue));  // 我们旧错 1

  auto naive_get = []() -> int {
    // 先 drain 官方（取走即清）—— 这一步就是我们侧有错时「丢官方」的元凶。
    const cudaError_t off =
        ::opencuda::forward::ForwardCudart<decltype(&::cudaGetLastError)>("cudaGetLastError");
    cudaError_t& ours = ::opencuda::error::ThreadLastRef();
    if (ours != cudaSuccess) {
      const cudaError_t v = ours;
      ours = cudaSuccess;
      return static_cast<int>(v);
    }
    return static_cast<int>(off);
  };

  const int naive_r1 = naive_get();
  const int naive_r2 = naive_get();
  // Q9-seq2-G3 的复现：读到 (1, 0) —— 官方的 101 被 drain 掉且没人报 → 永久丢失。
  EXPECT_EQ(naive_r1, kInvalidValue);
  EXPECT_EQ(naive_r2, static_cast<int>(cudaSuccess));
  EXPECT_EQ(static_cast<int>(OfficialPeek()), static_cast<int>(cudaSuccess));

  // ── 策略 A（采用）：报谁清谁 ────────────────────────────────────────────
  // 重新建立同样的双侧状态，用合并读重放同一序列。
  ASSERT_EQ(static_cast<int>(WriteOfficialState()), kInvalidDevice);
  ::opencuda::error::SetThreadLastError(static_cast<cudaError_t>(kInvalidValue));

  const int a_r1 = static_cast<int>(::opencuda::error::GetMerged());
  const int a_r2 = static_cast<int>(::opencuda::error::GetMerged());
  const int a_r3 = static_cast<int>(::opencuda::error::GetMerged());
  // 策略 A：reads=(1,101,0) —— 两侧都不丢（官方状态在两次读之间保留）。
  EXPECT_EQ(a_r1, kInvalidValue);
  EXPECT_EQ(a_r2, kInvalidDevice);
  EXPECT_EQ(a_r3, static_cast<int>(cudaSuccess));

  DrainBothSides();
}

// ════════════════════════════════════════════════════════════════════════════
// 6. 决策②：合并读「读官方」经转发层打点；我们侧命中短路不打点
// ════════════════════════════════════════════════════════════════════════════
//
// 验证口径：直测实例与转发层同处单测可执行文件（链接 opencuda_core 对象）
// → CallCount 读的就是 GetMerged/PeekMerged 内部 RecordCall 写的那张表。
// 产物 .so 里那份计数表没有导出读取钩子（产物级计数由 E3 采集器口径覆盖），
// 但产物侧走的是**同一份 inline 代码**（last_error.h）→ 打点行为一致。
TEST(LastError, MergedReadsOfficialSideAreCounted) {
  if (opencuda::cudart_test::OfficialCopyPath().empty()) {
    SKIP_TEST("改名副本未准备");
  }
  DrainBothSides();  // 先清场（drain 本身可能打点，所以快照在 drain 之后取）

  const uint64_t peek_before = ::opencuda::forward::CallCount("cudaPeekAtLastError");
  const uint64_t get_before = ::opencuda::forward::CallCount("cudaGetLastError");

  // 我们侧空 → peek 走转发层读官方 → peek 计数 +1。
  EXPECT_EQ(static_cast<int>(::opencuda::error::PeekMerged()), static_cast<int>(cudaSuccess));
  EXPECT_EQ(::opencuda::forward::CallCount("cudaPeekAtLastError"), peek_before + 1);
  EXPECT_EQ(::opencuda::forward::CallCount("cudaGetLastError"), get_before);

  // 我们侧命中 → 短路，**不打点**（没到转发层，计数诚实）。
  ::opencuda::error::SetThreadLastError(static_cast<cudaError_t>(kInvalidValue));
  EXPECT_EQ(static_cast<int>(::opencuda::error::PeekMerged()), kInvalidValue);
  EXPECT_EQ(static_cast<int>(::opencuda::error::GetMerged()), kInvalidValue);
  EXPECT_EQ(::opencuda::forward::CallCount("cudaPeekAtLastError"), peek_before + 1);
  EXPECT_EQ(::opencuda::forward::CallCount("cudaGetLastError"), get_before);

  // 我们侧已清 → 下一次 get 走转发层读官方 → get 计数 +1。
  EXPECT_EQ(static_cast<int>(::opencuda::error::GetMerged()), static_cast<int>(cudaSuccess));
  EXPECT_EQ(::opencuda::forward::CallCount("cudaGetLastError"), get_before + 1);

  DrainBothSides();
}

// ════════════════════════════════════════════════════════════════════════════
// 7. 产物级：合并读官方端到端（dlsym 产物的导出符号）
// ════════════════════════════════════════════════════════════════════════════
//
// 0054a 产物内没有写侧调用点 → 产物侧我们状态恒 0 → 产物的合并读 == 官方读。
// 流程：经产物打一个失败的转发符号（cudaSetDevice(-1)，PURE_FWD → 官方记账）
// → 产物的 peek 两次都读得到（不清）→ 产物的 get 取走 → 再 peek 回 0。
// 这正是 ISSUE-0005 修复后「框架惯用法」能看到错误的端到端证明
// （我们侧的写入由 0054b 插桩后经同一条读路可见）。
TEST(LastError, ProductMergedReadSeesOfficialState) {
  if (opencuda::cudart_test::OfficialCopyPath().empty()) {
    SKIP_TEST("改名副本未准备");
  }
  GetFn product_get = ProductSymbol<GetFn>("cudaGetLastError");
  PeekFn product_peek = ProductSymbol<PeekFn>("cudaPeekAtLastError");
  SetDeviceFn product_set = ProductSymbol<SetDeviceFn>("cudaSetDevice");
  if (product_get == nullptr || product_peek == nullptr || product_set == nullptr) {
    SKIP_TEST("产物里没有 cudaGetLastError / cudaPeekAtLastError / cudaSetDevice");
  }

  DrainBothSides();
  // ⚠ 0054b（SA-0055）插桩后，产物的我们侧 TLS 成了真实的状态面：同进程里
  // 更早用例的失败自研符号会在那里留残留（如 cudaInitDevice(99) → 101，
  // 经漏斗写入）。产物那份 TLS 与本可执行文件这份互相独立（last_error.h §五）
  // → DrainBothSides 清不到它 → 用产物的合并 get 单独清产物侧（报谁清谁，
  // 每次最多清一侧 → 循环到净；500 = 转发层故障信号，立即停）。
  // 只加清场、不动任何断言（SA-0055 任务书 §三 的约定）。
  for (int i = 0; i < 8; ++i) {
    const cudaError_t oc_e = product_get();
    if (oc_e == cudaSuccess || static_cast<int>(oc_e) == kSymbolNotFound) {
      break;
    }
  }

  // 干净状态 → 产物的 get / peek 都回 0。
  EXPECT_EQ(static_cast<int>(product_get()), static_cast<int>(cudaSuccess));

  // 经产物打一个失败调用（转发 → 官方写 per-thread 状态；返回码原样透传）。
  EXPECT_EQ(static_cast<int>(product_set(-1)), kInvalidDevice);

  // 产物的合并 peek 读得到，且不清。
  EXPECT_EQ(static_cast<int>(product_peek()), kInvalidDevice);
  EXPECT_EQ(static_cast<int>(product_peek()), kInvalidDevice);

  // 产物的合并 get 取走 → 再 peek 回 0。
  EXPECT_EQ(static_cast<int>(product_get()), kInvalidDevice);
  EXPECT_EQ(static_cast<int>(product_peek()), static_cast<int>(cudaSuccess));

  DrainBothSides();
}

}  // namespace
