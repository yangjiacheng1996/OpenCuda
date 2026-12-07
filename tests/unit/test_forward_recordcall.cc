// OpenCuda · 单元测试 · RecordCall interned 计数表（SA-0099 · O2 红线 A 钉死）
//
// 任务书 §三 #2：「计数正确性 —— 单测：同负载下逐符号计数前后一致
// （interned id ↔ 符号名映射表钉死）；coverage 探针计数一致；钩子照常」。
//
// O2 把计数表从「unordered_map<string> + mutex」换成「interned 开放寻址表」，
// 本文件钉死**语义逐位不变**：
//
//   1. 两个 RecordCall 重载（const char* 快路径 / const std::string& 旧签名）
//      进**同一张表** —— 同符号同计数，无双条目；
//   2. key 只有符号名；library 首建时记录（首写者胜，与旧 CounterFor 同）；
//   3. forwarded 只计 forwarded=true 的调用；
//   4. 空符号 / nullptr 符号 no-op（旧：symbol.empty() 直接返回）；
//   5. ResetCounts 原地清零、条目留在表里（快照仍可见）；
//   6. 快照按符号名升序；ExportCountsJson schema 不变；
//   7. 并发下计数**精确**（原子加，无丢失）；
//   8. 超过初始容量 → 扩容路径正确（5000 个不同符号逐个计数精确）。
//
// ⚠️ 测试隔离：计数表是**进程级**的（单测可执行文件链接 opencuda_core 对象，
// 与产物 .so 里那份相互独立）—— 别的用例可能已插入过条目。所有断言都用
// 「Reset 后 + 本用例独有的符号名（SA0099_ 前缀）+ 相对量」，不依赖表的全局状态。
// 转发路径（ForwardCall → RecordCall）的集成计数由 test_forward_mechanism.cc /
// test_forward_template.cc 覆盖（它们走的是同一份 inline 代码）。

#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "opencuda/opencuda_forward.h"
#include "test_framework.h"

namespace {

using opencuda::forward::CallCount;
using opencuda::forward::ExportCountsJson;
using opencuda::forward::RecordCall;
using opencuda::forward::ResetCounts;
using opencuda::forward::SnapshotCounts;

// 在快照里找某符号（找不到返回 nullptr —— 快照按符号名有序，线性找足够）。
const opencuda::forward::SymbolCount* FindInSnapshot(
    const std::vector<opencuda::forward::SymbolCount>& snap, const std::string& symbol) {
  for (const auto& item : snap) {
    if (item.symbol == symbol) {
      return &item;
    }
  }
  return nullptr;
}

}  // namespace

// ── 1. 两个重载进同一张表 + library 首写者胜 ────────────────────────────────
TEST(ForwardRecordCall, OverloadsShareOneCounter) {
  ResetCounts();

  // 快路径（const char*）3 次，forwarded=true ×2 + false ×1。
  RecordCall("libcudart", "SA0099_shared", /*forwarded=*/true);
  RecordCall("libcudart", "SA0099_shared", /*forwarded=*/true);
  RecordCall("libcudart", "SA0099_shared", /*forwarded=*/false);
  // 旧签名（const std::string&）2 次 —— 必须累进**同一个**计数器。
  RecordCall(std::string("libcudart"), std::string("SA0099_shared"), /*forwarded=*/false);
  RecordCall(std::string("other-lib"), std::string("SA0099_shared"), /*forwarded=*/true);

  EXPECT_EQ(CallCount("SA0099_shared"), static_cast<uint64_t>(5));

  const std::vector<opencuda::forward::SymbolCount> snap = SnapshotCounts();
  const auto* item = FindInSnapshot(snap, "SA0099_shared");
  ASSERT_TRUE(item != nullptr);
  // library = **首写者**（"libcudart"）—— 后到的 "other-lib" 不改写（旧表语义）。
  EXPECT_STR_EQ(item->library, "libcudart");
  EXPECT_EQ(item->calls, static_cast<uint64_t>(5));
  EXPECT_EQ(item->forwarded, static_cast<uint64_t>(3));

  // 无双条目：快照里 "SA0099_shared" 只出现一次。
  int occurrences = 0;
  for (const auto& each : snap) {
    if (each.symbol == "SA0099_shared") {
      ++occurrences;
    }
  }
  EXPECT_EQ(occurrences, 1);
}

// ── 2. forwarded 标志语义 ───────────────────────────────────────────────────
TEST(ForwardRecordCall, ForwardedFlagCountedSeparately) {
  ResetCounts();

  RecordCall("cublas", "SA0099_fwd", /*forwarded=*/true);
  RecordCall("cublas", "SA0099_fwd", /*forwarded=*/true);
  RecordCall("cublas", "SA0099_fwd", /*forwarded=*/false);

  const std::vector<opencuda::forward::SymbolCount> snap = SnapshotCounts();
  const auto* item = FindInSnapshot(snap, "SA0099_fwd");
  ASSERT_TRUE(item != nullptr);
  EXPECT_EQ(item->calls, static_cast<uint64_t>(3));
  EXPECT_EQ(item->forwarded, static_cast<uint64_t>(2));
}

// ── 3. 空符号 / nullptr no-op（不崩、不建条目）──────────────────────────────
TEST(ForwardRecordCall, EmptyAndNullSymbolsAreNoOps) {
  ResetCounts();

  RecordCall("libcudart", "", /*forwarded=*/true);
  RecordCall("libcudart", nullptr, /*forwarded=*/true);
  RecordCall(std::string("libcudart"), std::string(""), /*forwarded=*/true);
  RecordCall(nullptr, "SA0099_nulllib", /*forwarded=*/false);  // library 空 → 记 ""

  EXPECT_EQ(CallCount(""), static_cast<uint64_t>(0));

  const std::vector<opencuda::forward::SymbolCount> snap = SnapshotCounts();
  // 空符号没有条目。
  EXPECT_TRUE(FindInSnapshot(snap, "") == nullptr);
  // library=nullptr 的调用不崩，且 library 记为空串。
  const auto* item = FindInSnapshot(snap, "SA0099_nulllib");
  ASSERT_TRUE(item != nullptr);
  EXPECT_STR_EQ(item->library, "");
  EXPECT_EQ(item->calls, static_cast<uint64_t>(1));
}

// ── 4. Reset 原地清零、条目留在表里 ─────────────────────────────────────────
TEST(ForwardRecordCall, ResetKeepsEntriesVisible) {
  ResetCounts();

  RecordCall("libcudart", "SA0099_reset", /*forwarded=*/true);
  RecordCall("libcudart", "SA0099_reset", /*forwarded=*/true);
  EXPECT_EQ(CallCount("SA0099_reset"), static_cast<uint64_t>(2));

  ResetCounts();

  EXPECT_EQ(CallCount("SA0099_reset"), static_cast<uint64_t>(0));
  const std::vector<opencuda::forward::SymbolCount> snap = SnapshotCounts();
  const auto* item = FindInSnapshot(snap, "SA0099_reset");
  // 条目**留在**表里（与旧实现一致：快照可见、计数为 0）。
  ASSERT_TRUE(item != nullptr);
  EXPECT_EQ(item->calls, static_cast<uint64_t>(0));
  EXPECT_EQ(item->forwarded, static_cast<uint64_t>(0));
}

// ── 5. 快照有序 + 导出 schema 不变 ──────────────────────────────────────────
TEST(ForwardRecordCall, SnapshotSortedAndExportSchemaStable) {
  ResetCounts();

  // 逆序插入三个符号。
  RecordCall("libcudart", "SA0099_zeta", /*forwarded=*/false);
  RecordCall("libcudart", "SA0099_mid", /*forwarded=*/false);
  RecordCall("libcudart", "SA0099_alpha", /*forwarded=*/false);

  const std::vector<opencuda::forward::SymbolCount> snap = SnapshotCounts();
  // 全快照必须按符号名升序（与旧实现的排序语义一致）。
  for (size_t i = 1; i < snap.size(); ++i) {
    EXPECT_TRUE(snap[i - 1].symbol < snap[i].symbol);
  }
  // 三个符号的相对顺序。
  const auto* a = FindInSnapshot(snap, "SA0099_alpha");
  const auto* m = FindInSnapshot(snap, "SA0099_mid");
  const auto* z = FindInSnapshot(snap, "SA0099_zeta");
  ASSERT_TRUE(a != nullptr && m != nullptr && z != nullptr);
  EXPECT_TRUE(a < m && m < z);  // 指针在同一 vector 里 → 比较即「先出现」

  const std::string json = ExportCountsJson();
  EXPECT_TRUE(json.find("opencuda.forward.counts/1") != std::string::npos);
  EXPECT_TRUE(json.find("\"source\": \"opencuda-forward-layer\"") != std::string::npos);
  EXPECT_TRUE(json.find("\"symbol\": \"SA0099_alpha\"") != std::string::npos);
  EXPECT_TRUE(json.find("\"library\": \"libcudart\"") != std::string::npos);
  EXPECT_TRUE(json.find("\"calls\": 1") != std::string::npos);
  EXPECT_TRUE(json.find("\"forwarded\": 0") != std::string::npos);
}

// ── 6. 并发计数精确（原子加，无丢失无重复）──────────────────────────────────
TEST(ForwardRecordCall, ConcurrentRecordsAreExact) {
  ResetCounts();

  constexpr int kThreads = 4;
  constexpr int kIters = 25000;
  constexpr int kSyms = 3;
  const char* const syms[kSyms] = {"SA0099_conc_a", "SA0099_conc_b", "SA0099_conc_c"};

  // 期望值：与实现无关的独立计算 —— 第 i 次迭代打 syms[i % kSyms]，
  // i 为偶数时 forwarded=true。所有线程做同一序列 → 期望 = 线程数 × 序列计数。
  uint64_t expected_calls[kSyms] = {0, 0, 0};
  uint64_t expected_fwd[kSyms] = {0, 0, 0};
  for (int i = 0; i < kIters; ++i) {
    const int s = i % kSyms;
    ++expected_calls[s];
    if ((i & 1) == 0) {
      ++expected_fwd[s];
    }
  }

  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&]() {
      for (int i = 0; i < kIters; ++i) {
        const char* s = syms[i % kSyms];
        if ((i & 1) == 0) {
          // 快路径重载（字面量库名）。
          RecordCall("libcudart", s, /*forwarded=*/true);
        } else {
          // 旧签名重载（string 实参）—— 两条路径并发混跑。
          RecordCall(std::string("libcudart"), std::string(s), /*forwarded=*/false);
        }
      }
    });
  }
  for (std::thread& th : threads) {
    th.join();
  }

  for (int s = 0; s < kSyms; ++s) {
    EXPECT_EQ(CallCount(syms[s]), expected_calls[s] * static_cast<uint64_t>(kThreads));
  }
  const std::vector<opencuda::forward::SymbolCount> snap = SnapshotCounts();
  for (int s = 0; s < kSyms; ++s) {
    const auto* item = FindInSnapshot(snap, syms[s]);
    ASSERT_TRUE(item != nullptr);
    EXPECT_EQ(item->calls, expected_calls[s] * static_cast<uint64_t>(kThreads));
    EXPECT_EQ(item->forwarded, expected_fwd[s] * static_cast<uint64_t>(kThreads));
  }
}

// ── 7. 超过初始容量 → 扩容路径正确 ──────────────────────────────────────────
//
// 初始容量 4096、负载因子 3/4 → 第 3072 个新符号触发扩容到 8192。
// 这里插 5000 个**不同**符号（每个 1 次）→ 必然走过扩容，且：
//   * 每个符号的计数精确为 1（扩容搬运不丢条目、不串条目）；
//   * 快照包含全部 5000 个（interned id ↔ 符号名映射表钉死）。
TEST(ForwardRecordCall, ManyDistinctSymbolsSurviveGrowth) {
  ResetCounts();

  constexpr int kDistinct = 5000;
  char name[64];
  for (int i = 0; i < kDistinct; ++i) {
    std::snprintf(name, sizeof(name), "SA0099_grow_%05d", i);
    RecordCall("libcudart", name, /*forwarded=*/(i & 1) == 0);
  }

  // 抽查（首/中/尾/扩容点附近）：计数精确。
  EXPECT_EQ(CallCount("SA0099_grow_00000"), static_cast<uint64_t>(1));
  EXPECT_EQ(CallCount("SA0099_grow_03071"), static_cast<uint64_t>(1));  // 扩容触发点前
  EXPECT_EQ(CallCount("SA0099_grow_03072"), static_cast<uint64_t>(1));  // 扩容触发点
  EXPECT_EQ(CallCount("SA0099_grow_04999"), static_cast<uint64_t>(1));

  const std::vector<opencuda::forward::SymbolCount> snap = SnapshotCounts();
  // 5000 个新符号全部在快照里（可能还混着别的用例的条目 → 只断言下界）。
  EXPECT_TRUE(snap.size() >= static_cast<size_t>(kDistinct));

  // 映射表钉死：逐个核对 grow 符号的 library / calls / forwarded。
  int found = 0;
  for (const auto& item : snap) {
    if (item.symbol.rfind("SA0099_grow_", 0) == 0) {
      ++found;
      EXPECT_STR_EQ(item.library, "libcudart");
      EXPECT_EQ(item.calls, static_cast<uint64_t>(1));
      // forwarded：名字尾号偶数 → 1。
      const int tail = item.symbol.back() - '0';
      const uint64_t want_fwd = (tail % 2 == 0) ? 1u : 0u;
      EXPECT_EQ(item.forwarded, want_fwd);
    }
  }
  EXPECT_EQ(found, kDistinct);
}
