// OpenCuda · 单元测试 · cuDNN 变体包「指针旁路表」的纯逻辑
//
// 任务：T-m3-cudnn-pointer-capture · SA-0028
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// 被测对象是 src/libcudart/cudnn/cudnn_pointer_table.h（**纯逻辑，不依赖 cuDNN**）
// 与 cudnn_graph_rebuild.h 里新增的「摘要带指针」部分：
//
//   1. 记录后能查回（uid / 指针的内容与顺序）；
//   2. 再次 SetAttribute 覆盖旧值（框架每次 execute 前都会重设 → 必须取最新）；
//   3. Forget 之后查不到（模拟 cudnnBackendDestroyDescriptor）；
//   4. DestroyDescriptor(NULL) 的路径不擦别的描述符；
//   5. 两个描述符互不串味；
//   6. UNIQUE_IDS 与 DATA_POINTERS 长度不一致 → available=false（不猜）；
//   7. 只设了其中一个 → available=false；
//   8. 类型不符 → 不记录（且 refused 计数 +1）；
//   9. element_count=0 / array=NULL → 清空对应字段，不算失败；
//  10. 表满后不无限增长（Size() 有上界，淘汰最久未更新）；
//  11. 多线程同时 Record / Lookup 不崩、结果自洽；
//  12. SummarizeRebuild() 在有指针时输出 ptrs=1 且地址是十六进制。
//
// ── 为什么这些用例能在单测里跑 ──────────────────────────────────────────────
//
// 单测目标 opencuda_unit_tests 的 include 路径不含 cuDNN 头目录，也不链
// libcudnn.so.9 的源文件 → 指针表被写成自包含头文件（枚举值写死 + inline 实现），
// 单测直接 include 同一份逻辑。
//
// ⚠️ 本文件**不**测「cudnnBackendSetAttribute / DestroyDescriptor 的转发」——
//    那需要真的官方 cuDNN（单测里禁止替换/加载官方库，R5）。转发路径由 PM 的
//    差分测试与真实流量验收覆盖；这里保证的是「抄下来的表是对的」。

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "libcudart/cudnn/cudnn_graph_rebuild.h"
#include "libcudart/cudnn/cudnn_pointer_table.h"
#include "test_framework.h"

namespace {

using opencuda::cudnn::GlobalPointerTableStore;
using opencuda::cudnn::kAttrTypeInt64;
using opencuda::cudnn::kAttrTypeVoidPtr;
using opencuda::cudnn::kAttrVariantPackDataPointers;
using opencuda::cudnn::kAttrVariantPackUniqueIds;
using opencuda::cudnn::kAttrVariantPackWorkspace;
using opencuda::cudnn::PointerTable;
using opencuda::cudnn::PointerTableStore;

// 一个「像描述符」的不透明地址（只用它的**值**当 key，不解引用）。
void* Key(int index) {
  static char storage[64];
  return static_cast<void*>(&storage[index]);
}

// 地址 → 摘要里 `%p` 的形式（单测拿它拼期望字符串）。
std::string Hex(const void* pointer) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%p", pointer);
  return std::string(buffer);
}

// 一份最小但**完整**的 plan JSON（单卷积 + 3 个张量），只用于第 12 条用例。
// 与 test_cudnn_graph_rebuild.cc 里的真实捕获件结构一致（schemaVersion 4），
// 但省掉了与摘要指针无关的 GPUProfile / engine。
constexpr const char* kMiniPlanJson =
    R"JSON({"schemaVersion":4,"cudnnVersion":92400,"operationGraph":{"finalizeMode":"CONV_FORWARD","tensors":[{"name":"11","dataType":"CUDNN_DATA_FLOAT","dim":[8,3,3,3],"stride":[27,9,3,1]},{"name":"12","dataType":"CUDNN_DATA_FLOAT","dim":[1,3,8,8],"stride":[192,64,8,1]},{"name":"13","dataType":"CUDNN_DATA_FLOAT","dim":[1,8,6,6],"stride":[288,36,6,1]}],"nodes":[{"operation":"CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR","mode":"CUDNN_CROSS_CORRELATION","mathPrec":"CUDNN_DATA_FLOAT","alpha":1.0,"beta":0.0,"pad":[0,0],"stride":[1,1],"dilation":[1,1],"X":"12","W":"11","Y":"13"}]}})JSON";

}  // namespace

// ── 1. 记录后能查回：内容与顺序一致 ─────────────────────────────────────────

TEST(CudnnPointerTable, RecordsAndLooksUp) {
  PointerTableStore store;
  const int64_t ids[3] = {11, 12, 13};
  int a = 0;
  int b = 0;
  int c = 0;
  void* pointers[3] = {&a, &b, &c};

  EXPECT_TRUE(store.RecordSetAttribute(Key(0), kAttrVariantPackUniqueIds, kAttrTypeInt64, 3, ids));
  EXPECT_TRUE(store.RecordSetAttribute(Key(0), kAttrVariantPackDataPointers, kAttrTypeVoidPtr, 3,
                                       pointers));
  EXPECT_EQ(store.captured(), 2ULL);
  EXPECT_EQ(store.refused(), 0ULL);

  PointerTable table;
  ASSERT_TRUE(store.Lookup(Key(0), &table));
  EXPECT_TRUE(table.available);
  ASSERT_EQ(table.unique_ids.size(), static_cast<size_t>(3));
  ASSERT_EQ(table.data_pointers.size(), static_cast<size_t>(3));
  EXPECT_EQ(table.unique_ids[0], 11);
  EXPECT_EQ(table.unique_ids[1], 12);
  EXPECT_EQ(table.unique_ids[2], 13);
  // **顺序**必须原样保留：uid 与指针是按下标配对的。
  EXPECT_TRUE(table.data_pointers[0] == &a);
  EXPECT_TRUE(table.data_pointers[1] == &b);
  EXPECT_TRUE(table.data_pointers[2] == &c);
  EXPECT_TRUE(table.workspace == nullptr);
}

// ── 2. 再次 SetAttribute 覆盖旧值（必须取最新）──────────────────────────────

TEST(CudnnPointerTable, LaterRecordOverwritesEarlier) {
  PointerTableStore store;
  const int64_t ids1[2] = {1, 2};
  const int64_t ids2[2] = {7, 8};
  int p1 = 0;
  int p2 = 0;
  void* ptrs1[2] = {&p1, &p1};
  void* ptrs2[2] = {&p2, &p2};

  EXPECT_TRUE(store.RecordSetAttribute(Key(1), kAttrVariantPackUniqueIds, kAttrTypeInt64, 2, ids1));
  EXPECT_TRUE(store.RecordSetAttribute(Key(1), kAttrVariantPackDataPointers, kAttrTypeVoidPtr, 2,
                                       ptrs1));
  EXPECT_TRUE(store.RecordSetAttribute(Key(1), kAttrVariantPackUniqueIds, kAttrTypeInt64, 2, ids2));
  EXPECT_TRUE(store.RecordSetAttribute(Key(1), kAttrVariantPackDataPointers, kAttrTypeVoidPtr, 2,
                                       ptrs2));

  PointerTable table;
  ASSERT_TRUE(store.Lookup(Key(1), &table));
  ASSERT_EQ(table.unique_ids.size(), static_cast<size_t>(2));
  EXPECT_EQ(table.unique_ids[0], 7);
  EXPECT_EQ(table.unique_ids[1], 8);
  EXPECT_TRUE(table.data_pointers[0] == &p2);
  EXPECT_TRUE(table.data_pointers[1] == &p2);
}

// ── 3. Forget 之后查不到（模拟 destroy）─────────────────────────────────────

TEST(CudnnPointerTable, ForgetRemovesEntry) {
  PointerTableStore store;
  const int64_t ids[1] = {5};
  int value = 0;
  void* pointers[1] = {&value};
  EXPECT_TRUE(store.RecordSetAttribute(Key(2), kAttrVariantPackUniqueIds, kAttrTypeInt64, 1, ids));
  EXPECT_TRUE(store.RecordSetAttribute(Key(2), kAttrVariantPackDataPointers, kAttrTypeVoidPtr, 1,
                                       pointers));
  EXPECT_EQ(store.Size(), static_cast<size_t>(1));

  store.Forget(Key(2));
  EXPECT_EQ(store.Size(), static_cast<size_t>(0));
  PointerTable table;
  EXPECT_FALSE(store.Lookup(Key(2), &table));
  EXPECT_FALSE(table.available);
}

// ── 4. DestroyDescriptor(NULL) 的路径不擦别的描述符 ────────────────────────
//
// 官方 `cudnnBackendDestroyDescriptor(NULL)` 返回 SUCCESS（实测），所以 .cc 里
// 「擦表」那一步只能对非 NULL 做。本用例固定这个**表级**性质：
// Forget(nullptr) 是空操作，绝不能误伤别的 key。

TEST(CudnnPointerTable, ForgetNullKeepsOtherDescriptors) {
  PointerTableStore store;
  const int64_t ids[1] = {42};
  int value = 0;
  void* pointers[1] = {&value};
  EXPECT_TRUE(store.RecordSetAttribute(Key(3), kAttrVariantPackUniqueIds, kAttrTypeInt64, 1, ids));
  EXPECT_TRUE(store.RecordSetAttribute(Key(3), kAttrVariantPackDataPointers, kAttrTypeVoidPtr, 1,
                                       pointers));

  store.Forget(nullptr);  // 对应 cudnnBackendDestroyDescriptor(NULL)

  EXPECT_EQ(store.Size(), static_cast<size_t>(1));
  PointerTable table;
  ASSERT_TRUE(store.Lookup(Key(3), &table));
  EXPECT_EQ(table.unique_ids[0], 42);
}

// ── 5. 两个描述符互不串味 ───────────────────────────────────────────────────

TEST(CudnnPointerTable, TwoDescriptorsDoNotMix) {
  PointerTableStore store;
  const int64_t ids_a[1] = {100};
  const int64_t ids_b[1] = {200};
  int a = 0;
  int b = 0;
  void* ptrs_a[1] = {&a};
  void* ptrs_b[1] = {&b};

  EXPECT_TRUE(store.RecordSetAttribute(Key(10), kAttrVariantPackUniqueIds, kAttrTypeInt64, 1,
                                       ids_a));
  EXPECT_TRUE(store.RecordSetAttribute(Key(10), kAttrVariantPackDataPointers, kAttrTypeVoidPtr, 1,
                                       ptrs_a));
  EXPECT_TRUE(store.RecordSetAttribute(Key(11), kAttrVariantPackUniqueIds, kAttrTypeInt64, 1,
                                       ids_b));
  EXPECT_TRUE(store.RecordSetAttribute(Key(11), kAttrVariantPackDataPointers, kAttrTypeVoidPtr, 1,
                                       ptrs_b));
  EXPECT_EQ(store.Size(), static_cast<size_t>(2));

  PointerTable table_a;
  PointerTable table_b;
  ASSERT_TRUE(store.Lookup(Key(10), &table_a));
  ASSERT_TRUE(store.Lookup(Key(11), &table_b));
  EXPECT_EQ(table_a.unique_ids[0], 100);
  EXPECT_TRUE(table_a.data_pointers[0] == &a);
  EXPECT_EQ(table_b.unique_ids[0], 200);
  EXPECT_TRUE(table_b.data_pointers[0] == &b);
}

// ── 6. 长度不一致 → available=false（不猜配对）──────────────────────────────

TEST(CudnnPointerTable, LengthMismatchIsUnavailable) {
  PointerTableStore store;
  const int64_t ids[2] = {1, 2};
  int a = 0;
  int b = 0;
  int c = 0;
  void* pointers[3] = {&a, &b, &c};
  EXPECT_TRUE(store.RecordSetAttribute(Key(20), kAttrVariantPackUniqueIds, kAttrTypeInt64, 2, ids));
  EXPECT_TRUE(store.RecordSetAttribute(Key(20), kAttrVariantPackDataPointers, kAttrTypeVoidPtr, 3,
                                       pointers));

  PointerTable table;
  EXPECT_FALSE(store.Lookup(Key(20), &table));
  EXPECT_FALSE(table.available);
  // 不露半份数据。
  EXPECT_TRUE(table.unique_ids.empty());
  EXPECT_TRUE(table.data_pointers.empty());
}

// ── 7. 只设了其中一个 → available=false ─────────────────────────────────────

TEST(CudnnPointerTable, PartialRecordIsUnavailable) {
  PointerTableStore store;

  const int64_t ids[1] = {9};
  EXPECT_TRUE(store.RecordSetAttribute(Key(30), kAttrVariantPackUniqueIds, kAttrTypeInt64, 1, ids));
  PointerTable only_ids;
  EXPECT_FALSE(store.Lookup(Key(30), &only_ids));
  EXPECT_FALSE(only_ids.available);

  int value = 0;
  void* pointers[1] = {&value};
  EXPECT_TRUE(store.RecordSetAttribute(Key(31), kAttrVariantPackDataPointers, kAttrTypeVoidPtr, 1,
                                       pointers));
  PointerTable only_pointers;
  EXPECT_FALSE(store.Lookup(Key(31), &only_pointers));
  EXPECT_FALSE(only_pointers.available);
}

// ── 8. 类型不符 → 不记录（refused++）──────────────────────────────────────
//
// 1000 必须是 CUDNN_TYPE_INT64(3)，1001/1003 必须是 CUDNN_TYPE_VOID_PTR(6)。
// 类型不符说明「我们以为它是那个属性」可能错了 → **不猜**，直接放弃这一笔。

TEST(CudnnPointerTable, RejectsWrongAttributeType) {
  PointerTableStore store;
  const int64_t ids[1] = {1};
  EXPECT_FALSE(
      store.RecordSetAttribute(Key(40), kAttrVariantPackUniqueIds, kAttrTypeVoidPtr, 1, ids));
  EXPECT_EQ(store.refused(), 1ULL);
  EXPECT_EQ(store.captured(), 0ULL);
  EXPECT_EQ(store.Size(), static_cast<size_t>(0));

  int value = 0;
  void* pointers[1] = {&value};
  EXPECT_FALSE(store.RecordSetAttribute(Key(41), kAttrVariantPackDataPointers, kAttrTypeInt64, 1,
                                        pointers));
  EXPECT_EQ(store.refused(), 2ULL);

  // workspace 只接受 1 个元素；形状不符也不猜。
  void* workspace_pointers[2] = {&value, &value};
  EXPECT_FALSE(store.RecordSetAttribute(Key(42), kAttrVariantPackWorkspace, kAttrTypeVoidPtr, 2,
                                        workspace_pointers));
  EXPECT_EQ(store.refused(), 3ULL);
}

// ── 「与我们无关的属性」不记录、也不计失败 ─────────────────────────────────
//
// ⚠️ 这条很重要：写成强定义之后，**每个**描述符的**每个**属性都会经过我们的
//    cudnnBackendSetAttribute。若把「不是变体包属性」也记成 refused，
//    refused 计数会被 tensor/conv/op 的属性淹没，失去观测价值。

TEST(CudnnPointerTable, IgnoresUnrelatedAttributes) {
  PointerTableStore store;
  const int64_t dims[4] = {1, 3, 224, 224};  // CUDNN_ATTR_TENSOR_DIMENSIONS = 902
  EXPECT_FALSE(store.RecordSetAttribute(Key(50), 902, kAttrTypeInt64, 4, dims));
  EXPECT_EQ(store.refused(), 0ULL);
  EXPECT_EQ(store.captured(), 0ULL);
  EXPECT_EQ(store.Size(), static_cast<size_t>(0));
}

// ── 9. element_count=0 / array=NULL → 清空对应字段，不算失败 ────────────────
//
// 这是 SetAttribute 的**合法用法**（例如把 workspace 设回 NULL）。

TEST(CudnnPointerTable, EmptyCountClearsFieldWithoutRefusal) {
  PointerTableStore store;
  const int64_t ids[1] = {3};
  int value = 0;
  void* pointers[1] = {&value};
  void* workspace = &value;

  EXPECT_TRUE(store.RecordSetAttribute(Key(60), kAttrVariantPackUniqueIds, kAttrTypeInt64, 1, ids));
  EXPECT_TRUE(store.RecordSetAttribute(Key(60), kAttrVariantPackDataPointers, kAttrTypeVoidPtr, 1,
                                       pointers));
  EXPECT_TRUE(
      store.RecordSetAttribute(Key(60), kAttrVariantPackWorkspace, kAttrTypeVoidPtr, 1, &workspace));
  PointerTable before;
  ASSERT_TRUE(store.Lookup(Key(60), &before));
  EXPECT_TRUE(before.workspace == &value);

  // 清空 workspace：element_count = 0 + array = NULL。
  EXPECT_TRUE(
      store.RecordSetAttribute(Key(60), kAttrVariantPackWorkspace, kAttrTypeVoidPtr, 0, nullptr));
  EXPECT_EQ(store.refused(), 0ULL);
  PointerTable after_workspace;
  ASSERT_TRUE(store.Lookup(Key(60), &after_workspace));
  EXPECT_TRUE(after_workspace.workspace == nullptr);
  EXPECT_TRUE(after_workspace.available);  // uid/指针仍在 → 表仍然可用

  // 清空 uid 数组 → 长度不再匹配 → 出表（但不算失败）。
  EXPECT_TRUE(
      store.RecordSetAttribute(Key(60), kAttrVariantPackUniqueIds, kAttrTypeInt64, 0, nullptr));
  EXPECT_EQ(store.refused(), 0ULL);
  PointerTable cleared;
  EXPECT_FALSE(store.Lookup(Key(60), &cleared));

  // 重新设回 uid（指针表还在）→ 又能出表：说明「清空」没有破坏其它字段。
  EXPECT_TRUE(store.RecordSetAttribute(Key(60), kAttrVariantPackUniqueIds, kAttrTypeInt64, 1, ids));
  PointerTable restored;
  ASSERT_TRUE(store.Lookup(Key(60), &restored));
  EXPECT_EQ(restored.unique_ids[0], 3);
  EXPECT_TRUE(restored.data_pointers[0] == &value);
}

// ── 10. 表满后不无限增长（淘汰最久未更新）──────────────────────────────────

TEST(CudnnPointerTable, BoundedSizeEvictsOldest) {
  PointerTableStore store;
  const int64_t ids[1] = {1};
  int value = 0;
  void* pointers[1] = {&value};

  // 填满 + 多塞 8 条（每条只设 uid，长度不匹配也无所谓 —— 这里测的是**表的上界**）。
  const size_t total = PointerTableStore::kMaxEntries + 8;
  for (size_t i = 0; i < total; ++i) {
    store.RecordSetAttribute(reinterpret_cast<void*>(0x10000 + i * 0x10), kAttrVariantPackUniqueIds,
                             kAttrTypeInt64, 1, ids);
    store.RecordSetAttribute(reinterpret_cast<void*>(0x10000 + i * 0x10), kAttrVariantPackDataPointers,
                             kAttrTypeVoidPtr, 1, pointers);
  }

  EXPECT_EQ(store.Size(), PointerTableStore::kMaxEntries);
  EXPECT_TRUE(store.refused() > 0ULL);  // 淘汰是可观测的

  // 最老的那条被淘汰；最后一条还在。
  PointerTable oldest;
  EXPECT_FALSE(store.Lookup(reinterpret_cast<void*>(0x10000), &oldest));
  PointerTable newest;
  ASSERT_TRUE(store.Lookup(reinterpret_cast<void*>(0x10000 + (total - 1) * 0x10), &newest));
  EXPECT_TRUE(newest.available);
}

// ── 11. 多线程同时 Record / Lookup 不崩、结果自洽 ──────────────────────────

TEST(CudnnPointerTable, ConcurrentRecordAndLookupIsConsistent) {
  PointerTableStore store;
  constexpr int kThreads = 4;
  constexpr int kIterations = 1000;
  int keys[kThreads] = {0, 0, 0, 0};
  std::atomic<int> failures{0};

  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&store, &keys, &failures, t]() {
      void* key = static_cast<void*>(&keys[t]);
      for (int i = 0; i < kIterations; ++i) {
        const int64_t ids[2] = {1000 + t, 2000 + t};
        int dummy = 0;
        void* pointers[2] = {&dummy, reinterpret_cast<void*>(0x1000 + t * 16)};
        if (!store.RecordSetAttribute(key, kAttrVariantPackUniqueIds, kAttrTypeInt64, 2, ids)) {
          ++failures;
        }
        if (!store.RecordSetAttribute(key, kAttrVariantPackDataPointers, kAttrTypeVoidPtr, 2,
                                      pointers)) {
          ++failures;
        }
        PointerTable table;
        if (!store.Lookup(key, &table) || !table.available) {
          ++failures;
          continue;
        }
        if (table.unique_ids.size() != 2 || table.data_pointers.size() != 2) {
          ++failures;
          continue;
        }
        if (table.unique_ids[0] != 1000 + t || table.unique_ids[1] != 2000 + t ||
            table.data_pointers[1] != reinterpret_cast<void*>(0x1000 + t * 16)) {
          ++failures;
        }
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }

  EXPECT_EQ(failures.load(), 0);
  EXPECT_EQ(store.Size(), static_cast<size_t>(kThreads));
}

// ── 12. 摘要：有指针时输出 ptrs=1 且地址是十六进制 ────────────────────────

TEST(CudnnPointerTable, SummaryCarriesPointersWhenAvailable) {
  opencuda::cudnn::RebuiltGraph graph;
  const opencuda::cudnn::RebuildResult result =
      opencuda::cudnn::RebuildFromPlanJson(kMiniPlanJson, &graph);
  ASSERT_TRUE(result.ok);
  ASSERT_EQ(graph.conv_ops.size(), static_cast<size_t>(1));

  // 不可用时保持历史的 ptrs=0（不打印野指针）。
  const std::string without = opencuda::cudnn::SummarizeRebuild(result, graph);
  EXPECT_TRUE(without.find("ptrs=0") != std::string::npos);
  EXPECT_TRUE(without.find(" x=0x") == std::string::npos);

  // 造一份与 JSON 里的 uid 对得上的指针表（uid 12 = X，11 = W，13 = Y）。
  int x = 0;
  int w = 0;
  int y = 0;
  graph.pointers.available = true;
  graph.pointers.unique_ids = {11, 12, 13};
  graph.pointers.data_pointers = {&w, &x, &y};
  graph.pointers.workspace = nullptr;

  const std::string summary = opencuda::cudnn::SummarizeRebuild(result, graph);
  EXPECT_TRUE(summary.find("ptrs=1") != std::string::npos);
  EXPECT_TRUE(summary.find(" x=" + Hex(&x)) != std::string::npos);
  EXPECT_TRUE(summary.find(" w=" + Hex(&w)) != std::string::npos);
  EXPECT_TRUE(summary.find(" y=" + Hex(&y)) != std::string::npos);
  EXPECT_TRUE(summary.find("ws=(nil)") != std::string::npos);
  // 摘要仍然以「一行、字段顺序固定」为前提：指针字段在最后。
  EXPECT_TRUE(summary.find("ptrs=1") > summary.find("stride="));
}

TEST(CudnnPointerTable, SummaryPrintsQuestionMarkForUnknownUid) {
  opencuda::cudnn::RebuiltGraph graph;
  const opencuda::cudnn::RebuildResult result =
      opencuda::cudnn::RebuildFromPlanJson(kMiniPlanJson, &graph);
  ASSERT_TRUE(result.ok);

  // 表里只有 W（uid 11）：X/Y 打印 `?`（而不是看起来像指针的 0x0）。
  int w = 0;
  graph.pointers.available = true;
  graph.pointers.unique_ids = {11};
  graph.pointers.data_pointers = {&w};
  graph.pointers.workspace = nullptr;

  const std::string summary = opencuda::cudnn::SummarizeRebuild(result, graph);
  EXPECT_TRUE(summary.find("ptrs=1") != std::string::npos);
  EXPECT_TRUE(summary.find(" x=?") != std::string::npos);
  EXPECT_TRUE(summary.find(" w=" + Hex(&w)) != std::string::npos);
  EXPECT_TRUE(summary.find(" y=?") != std::string::npos);
}

// ── 13. 全局单例：三个入口看到的是同一张表 ─────────────────────────────────

TEST(CudnnPointerTable, GlobalStoreIsSingleton) {
  PointerTableStore& first = GlobalPointerTableStore();
  PointerTableStore& second = GlobalPointerTableStore();
  EXPECT_TRUE(&first == &second);

  first.Clear();
  const int64_t ids[1] = {77};
  int value = 0;
  void* pointers[1] = {&value};
  EXPECT_TRUE(first.RecordSetAttribute(Key(70), kAttrVariantPackUniqueIds, kAttrTypeInt64, 1, ids));
  EXPECT_TRUE(
      first.RecordSetAttribute(Key(70), kAttrVariantPackDataPointers, kAttrTypeVoidPtr, 1, pointers));
  PointerTable table;
  ASSERT_TRUE(second.Lookup(Key(70), &table));
  EXPECT_EQ(table.unique_ids[0], 77);
  first.Clear();  // 不给后续用例留状态
  EXPECT_EQ(first.Size(), static_cast<size_t>(0));
}
