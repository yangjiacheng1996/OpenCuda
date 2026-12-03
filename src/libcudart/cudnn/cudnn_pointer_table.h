// OpenCuda · cuDNN · 「变体包指针表」的只读旁路记录
//
// 任务：T-m3-cudnn-pointer-capture · SA-0028
//
// ── 这个文件解决什么问题 ────────────────────────────────────────────────────
//
// S1（SA-0027）已经能用 plan 的 JSON 表示（405）把**卷积参数**完整重建出来。
// 但**设备指针读不回来**（实测见 docs/cudnn-profile.md 附录 F.4.3 / 附录 G）：
//
//   cudnnBackendGetAttribute(variantPack, UNIQUE_IDS(1000), …)   → NOT_SUPPORTED(3000)
//   cudnnBackendGetAttribute(variantPack, DATA_POINTERS(1001), …) → NOT_SUPPORTED(3000)
//
// 而 plan 的 JSON 里**也没有指针**。于是只剩一条路：框架把地址交到我们手上的
// 那一刻顺手抄一笔 —— 框架每次卷积前都会
// `cudnnBackendSetAttribute(variantPack, DATA_POINTERS, …)`。
//
// **边界（人类 2026-12-03 已确认，ADR-005 §3.0「修订 R1」）**：
// 描述符层允许**只读记录**、**禁止改变行为**。所以本文件只做「抄一份」，
// 不改官方对象、不改官方返回值（转发在调用方，见 cudnn_backend_set_attribute.cc）。
//
// ── 为什么逻辑放在**头文件**里（而不是 .cc）────────────────────────────────
//
// 单元测试目标 `opencuda_unit_tests` 只链 `opencuda_core` 的 OBJECT 文件 +
// `tests/unit/**`，**不链** src/libcudart/cudnn/*.cc（那是 libcudnn.so.9 的源）。
// 要「纯逻辑可单测」，实现必须是 header-only（与 cudnn_graph_rebuild.h 同一做法）。
// 本文件因此**不 include <cudnn.h>**：属性 id 与 attributeType 的数值写死并注明出处。
//
// ── 三条纪律（违反任何一条都会让「行为零改变」失效）────────────────────────
//
//   1. 只**读**调用方传进来的 elementCount / array，再 memcpy 进自己的表；
//      **不许**调用任何官方 setter 去改官方对象。
//   2. 抄表失败（类型不符 / 长度离谱 / 内存不足 / 表满）**只**记一次 refused
//      计数，**绝不**返回错误、**绝不**影响转发。
//   3. 转发必须在锁**外**（调用方负责），本文件只锁自己的表 ——
//      持锁调官方函数会与官方内部锁交叉死锁。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_POINTER_TABLE_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_POINTER_TABLE_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace opencuda {
namespace cudnn {

// ── 与官方数值对齐的枚举（**写死**，不 include <cudnn.h>）────────────────────
//
// 出处：官方公开头文件 `cudnn_graph.h`（cuDNN 9.24）。
//   CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS    = 1000  (CUDNN_TYPE_INT64,   0+ elements)
//   CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS = 1001  (CUDNN_TYPE_VOID_PTR, 0+ elements)
//   CUDNN_ATTR_VARIANT_PACK_INTERMEDIATES = 1002  (CUDNN_TYPE_VOID_PTR, 0+ elements)
//   CUDNN_ATTR_VARIANT_PACK_WORKSPACE     = 1003  (CUDNN_TYPE_VOID_PTR, 1 element)
//   CUDNN_TYPE_INT64                      = 3
//   CUDNN_TYPE_VOID_PTR                   = 6
//
// **改动这些数值 = 改变 ABI**，不要动。
inline constexpr int64_t kAttrVariantPackUniqueIds = 1000;
inline constexpr int64_t kAttrVariantPackDataPointers = 1001;
inline constexpr int64_t kAttrVariantPackIntermediates = 1002;
inline constexpr int64_t kAttrVariantPackWorkspace = 1003;
inline constexpr int64_t kAttrTypeInt64 = 3;    // CUDNN_TYPE_INT64
inline constexpr int64_t kAttrTypeVoidPtr = 6;  // CUDNN_TYPE_VOID_PTR

// 是否属于「我们要抄的三个属性」。
//
// ⚠️ 1002（INTERMEDIATES）**故意不在其中**：官方头文件写明
//    「Currently unsupported. Placeholder for future implementation.」
//    → 当前框架不会设它；将来若真用上，S2 需要时再加（**不猜**）。
inline bool IsCapturedVariantPackAttribute(int64_t attribute_name) {
  return attribute_name == kAttrVariantPackUniqueIds ||
         attribute_name == kAttrVariantPackDataPointers ||
         attribute_name == kAttrVariantPackWorkspace;
}

// 一个变体包的指针表。
//
// `available == false` 是**显式状态**：拿不到就明说，而不是悄悄传一堆 nullptr 下去
// （S2 要能凭它决定「这次不自己算」）。
struct PointerTable {
  bool available = false;
  std::vector<int64_t> unique_ids;    // CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS(1000)
  std::vector<void*> data_pointers;   // CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS(1001)
  void* workspace = nullptr;          // CUDNN_ATTR_VARIANT_PACK_WORKSPACE(1003)
};

// 旁路表：key = **变体包描述符的地址**（官方不透明对象，只能当 key 用，不解引用）。
//
// 为什么用地址当 key 是安全的：描述符在我们这里只被当作不透明句柄；官方
// `cudnnBackendDestroyDescriptor` 成功时我们会 `Forget` 掉那一行，所以地址被
// 复用（新建的描述符恰好落在同一地址）时不会有陈旧记录 —— 见 Forget 的说明。
class PointerTableStore {
 public:
  // 上界：框架会建很多描述符，表**不能**无限增长（见任务书 3.1）。
  static constexpr size_t kMaxEntries = 4096;

  // 单次记录的合理元素上限（防御性）：官方已经校验过 elementCount，
  // 但我们**绝不能**按一个离谱的 count 去读内存。一个卷积图不可能有这么多张量。
  static constexpr int64_t kMaxElements = 1 << 20;

  // 记录一条 SetAttribute。
  //
  // 契约（调用方必须遵守）：**官方已经返回 SUCCESS** 之后才调用本函数。
  //   * 只认变体包的 1000 / 1001 / 1003；其余属性返回 false 且**不计数**
  //     （那不是「抄失败」，只是「与我们无关」）；
  //   * attributeType 不符（1000 必须 INT64；1001/1003 必须 VOID_PTR）→ refused++，不记录；
  //   * elementCount <= 0 或 array == nullptr → **清空对应字段**
  //     （这是 SetAttribute 的合法用法，比如把 workspace 设回 NULL）→ 不算失败；
  //   * 表满 → 淘汰「最久未更新」的一条，refused++，仍然记录这一条；
  //   * 任何异常（如 bad_alloc）→ refused++，返回 false，绝不向外抛。
  //
  // 返回 true 表示「这一笔被接受了（记录或清空）」，false 表示「没记录」。
  bool RecordSetAttribute(void* descriptor, int64_t attribute_name, int64_t attribute_type,
                          int64_t element_count, const void* array) {
    if (descriptor == nullptr) {
      return false;
    }
    if (!IsCapturedVariantPackAttribute(attribute_name)) {
      return false;
    }
    const int64_t expected_type =
        (attribute_name == kAttrVariantPackUniqueIds) ? kAttrTypeInt64 : kAttrTypeVoidPtr;
    if (attribute_type != expected_type) {
      NoteRefused();
      return false;
    }
    if (element_count > kMaxElements) {
      NoteRefused();
      return false;
    }
    // workspace 官方只接受 1 个元素（头文件：「(CUDNN_TYPE_VOID_PTR, 1 element)」）。
    const bool clear = (element_count <= 0 || array == nullptr);
    if (!clear && attribute_name == kAttrVariantPackWorkspace && element_count != 1) {
      NoteRefused();
      return false;
    }

    // 先把字节抄到本地（读的是官方传进来的缓冲区）→ 再进锁。
    // 用 memcpy 而不是解引用强转指针：调用方给的数组对齐/别名都不由我们保证，
    // memcpy 是唯一没有未定义行为、也不会读到错误偏移的写法。
    std::vector<int64_t> ids;
    std::vector<void*> pointers;
    void* workspace = nullptr;
    try {
      if (!clear) {
        const size_t count = static_cast<size_t>(element_count);
        if (attribute_name == kAttrVariantPackUniqueIds) {
          ids.resize(count);
          std::memcpy(ids.data(), array, sizeof(int64_t) * count);
        } else if (attribute_name == kAttrVariantPackDataPointers) {
          pointers.resize(count);
          std::memcpy(pointers.data(), array, sizeof(void*) * count);
        } else {
          std::memcpy(&workspace, array, sizeof(void*));
        }
      }
    } catch (...) {
      NoteRefused();
      return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);

    auto it = entries_.find(descriptor);
    if (clear) {
      if (it == entries_.end()) {
        // 没有记录可清空：什么都不做（不建空条目，否则 Size() 会虚高）。
        return true;
      }
      ClearField(&it->second, attribute_name);
      if (IsEmpty(it->second)) {
        entries_.erase(it);
      } else {
        it->second.stamp = ++next_stamp_;
      }
      return true;
    }

    if (it == entries_.end()) {
      if (entries_.size() >= kMaxEntries) {
        EvictOldestLocked();
        ++refused_;  // 淘汰是「丢了一条记录」，要能观测到
      }
      it = entries_.emplace(descriptor, Entry()).first;
    }
    if (attribute_name == kAttrVariantPackUniqueIds) {
      it->second.unique_ids = std::move(ids);
    } else if (attribute_name == kAttrVariantPackDataPointers) {
      it->second.data_pointers = std::move(pointers);
    } else {
      it->second.workspace = workspace;
    }
    it->second.stamp = ++next_stamp_;
    ++captured_;
    return true;
  }

  // 「官方拒绝了这次 SetAttribute」的观测点：调用方在官方返回非 SUCCESS
  // 且属性属于我们关心的三个时调用（我们因此没有记录 —— 不能把官方根本没接受的
  // 指针表记成有效）。
  void NoteRefused() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++refused_;
  }

  // 查表（Execute 用）。
  //
  // 校验：`unique_ids.size() == data_pointers.size()` 且 `> 0` 才 `available = true`。
  // 换句话说：**只设了 UNIQUE_IDS 或只设了 DATA_POINTERS 时一律不出表**（不猜配对）。
  // 失败时 out 被清成 available == false（不给半份数据）。
  bool Lookup(void* variant_pack, PointerTable* out) const {
    if (out == nullptr) {
      return false;
    }
    *out = PointerTable();
    if (variant_pack == nullptr) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(variant_pack);
    if (it == entries_.end()) {
      return false;
    }
    const Entry& entry = it->second;
    if (entry.unique_ids.empty() || entry.unique_ids.size() != entry.data_pointers.size()) {
      return false;
    }
    out->unique_ids = entry.unique_ids;
    out->data_pointers = entry.data_pointers;
    out->workspace = entry.workspace;
    out->available = true;
    return true;
  }

  // 擦掉一个描述符的记录（只应在**官方销毁成功**之后调用）。
  //
  // `nullptr` 是合法的空操作：官方 `cudnnBackendDestroyDescriptor(NULL)` 返回 SUCCESS，
  // 我们绝不能因此擦掉**别的**描述符的记录。
  void Forget(void* descriptor) {
    if (descriptor == nullptr) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.erase(descriptor);
  }

  void Clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
  }

  size_t Size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.size();
  }

  // 观测：成功抄下来的次数（清空操作不计入）。
  unsigned long long captured() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return captured_;
  }

  // 观测：抄失败 / 官方拒绝 / 淘汰的次数。
  unsigned long long refused() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return refused_;
  }

 private:
  struct Entry {
    std::vector<int64_t> unique_ids;
    std::vector<void*> data_pointers;
    void* workspace = nullptr;
    unsigned long long stamp = 0;  // 「最久未更新」淘汰用
  };

  static bool IsEmpty(const Entry& entry) {
    return entry.unique_ids.empty() && entry.data_pointers.empty() && entry.workspace == nullptr;
  }

  static void ClearField(Entry* entry, int64_t attribute_name) {
    if (attribute_name == kAttrVariantPackUniqueIds) {
      entry->unique_ids.clear();
    } else if (attribute_name == kAttrVariantPackDataPointers) {
      entry->data_pointers.clear();
    } else {
      entry->workspace = nullptr;
    }
  }

  // 淘汰最久未更新的那一条。线性扫描是刻意的：kMaxEntries 只有 4096，
  // 而且淘汰路径只在表满时发生（框架稳态下几乎不会触发）。
  void EvictOldestLocked() {
    if (entries_.empty()) {
      return;
    }
    auto oldest = entries_.begin();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->second.stamp < oldest->second.stamp) {
        oldest = it;
      }
    }
    entries_.erase(oldest);
  }

  mutable std::mutex mutex_;
  std::unordered_map<void*, Entry> entries_;
  unsigned long long next_stamp_ = 0;
  unsigned long long captured_ = 0;
  unsigned long long refused_ = 0;
};

// 进程内单例。用堆上的对象 + 函数内 static：
//   * 避免静态析构顺序问题（表在进程退出时不需要被销毁）；
//   * C++11 起函数内 static 的初始化是线程安全的。
//
// 为什么 header-only 也能只有一份：本头被 libcudnn.so.9 的**多个** .cc 同时 include，
// inline 函数的 static 局部变量由链接器（vague linkage）合并成同一个实体 ——
// 三个入口（SetAttribute / DestroyDescriptor / Execute）看到的是同一张表。
inline PointerTableStore& GlobalPointerTableStore() {
  static PointerTableStore* store = new PointerTableStore();
  return *store;
}

}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_POINTER_TABLE_H_
