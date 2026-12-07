// OpenCuda · 转发层 · 调用计数实现（interned 开放寻址表；SA-0099 · O2）。
//
// 设计说明见 forward_counter.h 的头注释。这里只补实现层面的不变量：
//
//   I1  g_table 是唯一的表指针（atomic，release/acquire 发布）。
//       读路径只 load 一次 → 拿到的 (capacity, slots) 是**一致快照**，
//       不存在「旧 capacity × 新 slots」的错配。
//   I2  扩容在 mutex 下整表重建 + 原子换指针；**旧表不释放、不修改** →
//       拿着旧表指针的并发读路径仍能命中全部旧条目（新表是旧表的超集，
//       且条目指针本身不变 → 原子计数跨表连续）。
//   I3  插入串行化在 g_mutex 下（每符号一辈子一次）；mutex 内探测到空槽
//       即发布（store release）—— 无并发插入者，不需要 CAS。
//   I4  InternedCounter 的 library/symbol/name 在发布前写定、之后只读 →
//       读路径拷贝字符串不需要锁。
//
// 计数语义（红线 A，与旧 unordered_map 表逐位一致）：
//   * key 只有符号名；library 首建时记录（首写者胜）；
//   * 空符号 / nullptr 符号 no-op；
//   * ResetCounts 原地清零（条目留在表里）；
//   * 快照按符号名升序；ExportCountsJson schema 不变。

#include "forward/forward_counter.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <vector>

#include "opencuda/opencuda_forward.h"

namespace opencuda {
namespace forward {
namespace {

// 初始容量：2 的幂。单产物的可计数符号数 ≤ 官方导出集（~10² 量级），
// 4096 槽 = 32 KB/产物 → 生产路径**不会**触发扩容（扩容路径由单测覆盖：
// 插入超过 3/4 容量的不同符号名）。
constexpr std::size_t kInitialCapacity = 4096;

// FNV-1a 64 位 hash：无依赖、对短符号名（~10–40 字符）足够快且分布均匀。
// ⚠️ hash 只用于**选槽**，正确性由 Find 里的 strcmp 兜底（碰撞 = 多探一个槽，
// 不是错误）—— 所以换 hash 函数不影响计数语义。
std::uint64_t HashSymbol(const char* s) {
  std::uint64_t h = 1469598103934665603ULL;  // FNV-64 offset basis
  while (char c = *s++) {
    h ^= static_cast<unsigned char>(c);
    h *= 1099511628211ULL;  // FNV-64 prime
  }
  return h;
}

// 开放寻址表（linear probing）。发布后 slots 里只会有「nullptr → 非空」
// 的单向迁移（I3）→ 读路径可以无锁探测。
class InternTable {
 public:
  explicit InternTable(std::size_t capacity)
      : capacity_(capacity),
        mask_(capacity - 1),
        slots_(new std::atomic<InternedCounter*>[capacity]) {
    for (std::size_t i = 0; i < capacity_; ++i) {
      slots_[i].store(nullptr, std::memory_order_relaxed);
    }
  }

  InternTable(const InternTable&) = delete;
  InternTable& operator=(const InternTable&) = delete;

  // 无锁查找：命中 → 条目（strcmp 验名）；空槽 → 确定 miss（线性探测终止条件）。
  InternedCounter* Find(const char* symbol, std::uint64_t hash) const {
    std::size_t idx = static_cast<std::size_t>(hash) & mask_;
    while (InternedCounter* entry = slots_[idx].load(std::memory_order_acquire)) {
      if (std::strcmp(entry->name, symbol) == 0) {
        return entry;
      }
      idx = (idx + 1) & mask_;
    }
    return nullptr;
  }

  // 以下三个只在 g_mutex 下使用（插入 / 扩容重建）。
  InternedCounter* SlotLoad(std::size_t idx) const {
    return slots_[idx].load(std::memory_order_relaxed);
  }
  void SlotStore(std::size_t idx, InternedCounter* entry) const {
    slots_[idx].store(entry, std::memory_order_release);  // I3：发布
  }
  std::size_t capacity() const { return capacity_; }
  std::size_t mask() const { return mask_; }

 private:
  std::size_t capacity_;
  std::size_t mask_;  // capacity - 1（capacity 是 2 的幂 → 取模 = 按位与）
  std::unique_ptr<std::atomic<InternedCounter*>[]> slots_;
};

std::atomic<InternTable*> g_table{nullptr};  // I1：唯一表指针
std::mutex g_mutex;                          // 插入 / 扩容的串行化（冷路径）
std::size_t g_count = 0;                     // 已插入条目数（只在 g_mutex 下读写）

// 扩容（I2）：整表重建 → 原子换指针 → 旧表泄漏（有界、对数级次数）。
// 调用方已持有 g_mutex。返回新表。
InternTable* GrowTableLocked(const InternTable* old) {
  InternTable* fresh = new InternTable(old->capacity() * 2);
  for (std::size_t i = 0; i < old->capacity(); ++i) {
    InternedCounter* entry = old->SlotLoad(i);
    if (entry == nullptr) {
      continue;
    }
    std::size_t idx = static_cast<std::size_t>(HashSymbol(entry->name)) & fresh->mask();
    while (fresh->SlotLoad(idx) != nullptr) {
      idx = (idx + 1) & fresh->mask();
    }
    fresh->SlotStore(idx, entry);  // 条目指针不变 → 原子计数跨表连续（I2）
  }
  g_table.store(fresh, std::memory_order_release);
  return fresh;
}

// 慢路径：新符号首次出现（或表尚未建立）。调用时**不持有** g_mutex。
void RecordCallSlow(const char* library, const char* symbol, bool forwarded,
                    std::uint64_t hash) {
  std::lock_guard<std::mutex> guard(g_mutex);

  InternTable* table = g_table.load(std::memory_order_relaxed);  // mutex 下稳定
  if (table == nullptr) {
    table = new InternTable(kInitialCapacity);
    g_table.store(table, std::memory_order_release);  // I1
  }

  InternedCounter* entry = table->Find(symbol, hash);
  if (entry == nullptr) {
    // 负载因子 ≥ 3/4 → 先扩容（开放寻址的性能护栏；语义无影响）。
    if ((g_count + 1) * 4 >= table->capacity() * 3) {
      table = GrowTableLocked(table);
    }
    entry = new InternedCounter();  // 进程生命周期（与旧表的 map 条目同寿命）
    entry->library = (library != nullptr) ? library : "";
    entry->symbol = symbol;
    entry->name = entry->symbol.c_str();  // I4：写定后不再变
    std::size_t idx = static_cast<std::size_t>(hash) & table->mask();
    while (table->SlotLoad(idx) != nullptr) {  // I3：mutex 下探测到的空槽仍空
      idx = (idx + 1) & table->mask();
    }
    table->SlotStore(idx, entry);
    ++g_count;
  }

  entry->calls.fetch_add(1, std::memory_order_relaxed);
  if (forwarded) {
    entry->forwarded.fetch_add(1, std::memory_order_relaxed);
  }
}

// JSON 字符串转义（够用即可：覆盖引号、反斜杠、控制字符）。
std::string JsonEscape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 8);
  for (char c : in) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

}  // namespace

// ── 快路径（const char* 字面量调用点直接绑定到这里；零 string 构造）──────────
void RecordCall(const char* library, const char* symbol, bool forwarded) {
  // 与旧实现一致的 no-op 语义：空符号不打点（旧：symbol.empty() 直接返回）。
  if (symbol == nullptr || *symbol == '\0') {
    return;
  }
  const std::uint64_t hash = HashSymbol(symbol);
  InternTable* table = g_table.load(std::memory_order_acquire);  // I1
  if (table != nullptr) {
    if (InternedCounter* entry = table->Find(symbol, hash)) {
      entry->calls.fetch_add(1, std::memory_order_relaxed);
      if (forwarded) {
        entry->forwarded.fetch_add(1, std::memory_order_relaxed);
      }
      return;
    }
  }
  RecordCallSlow(library, symbol, forwarded, hash);
}

// ── 旧签名（const std::string&）：保留为适配（红线 C：调用点零改动）─────────
//
// 语义与快路径**同一个实现**（同一张表）—— 不存在「两个重载各记各的」。
void RecordCall(const std::string& library, const std::string& symbol, bool forwarded) {
  RecordCall(library.c_str(), symbol.c_str(), forwarded);
}

uint64_t CallCount(const std::string& symbol) {
  InternTable* table = g_table.load(std::memory_order_acquire);
  if (table == nullptr) {
    return 0;
  }
  const char* name = symbol.c_str();
  InternedCounter* entry = table->Find(name, HashSymbol(name));
  return entry != nullptr ? entry->calls.load(std::memory_order_relaxed) : 0;
}

std::vector<SymbolCount> SnapshotCounts() {
  std::vector<InternedCounter*> entries;
  {
    // 与旧实现同语义：快照是「一致切片」—— 持锁收集条目指针，
    // 锁外读原子值 + 排序（旧代码收集 shared_ptr 后也是锁外读）。
    std::lock_guard<std::mutex> guard(g_mutex);
    InternTable* table = g_table.load(std::memory_order_relaxed);
    if (table != nullptr) {
      entries.reserve(g_count);
      for (std::size_t i = 0; i < table->capacity(); ++i) {
        if (InternedCounter* entry = table->SlotLoad(i)) {
          entries.push_back(entry);
        }
      }
    }
  }

  std::vector<SymbolCount> out;
  out.reserve(entries.size());
  for (InternedCounter* entry : entries) {
    SymbolCount item;
    item.library = entry->library;  // I4：发布后只读
    item.symbol = entry->symbol;
    item.calls = entry->calls.load(std::memory_order_relaxed);
    item.forwarded = entry->forwarded.load(std::memory_order_relaxed);
    out.push_back(std::move(item));
  }
  // 按符号名排序：导出结果要稳定，否则 diff 每次都不一样（E3 踩过这个坑，
  // 见 registry SA-0004 的 pitfalls：JSON 字节哈希每次都不同）。
  // 符号名 intern 后**唯一** → 全序无并列 → std::sort 与旧的插入排序结果一致。
  std::sort(out.begin(), out.end(),
            [](const SymbolCount& a, const SymbolCount& b) { return a.symbol < b.symbol; });
  return out;
}

void ResetCounts() {
  // 原地清零（条目留在表里 —— 与旧实现一致：快照仍能看到它们，计数为 0）。
  // 不需要 mutex：只动原子值，不动表结构；与并发 RecordCall 的竞态语义
  // 与旧实现相同（reset 与计数并发时，个别符号可能计到 reset 之后的增量）。
  InternTable* table = g_table.load(std::memory_order_acquire);
  if (table == nullptr) {
    return;
  }
  for (std::size_t i = 0; i < table->capacity(); ++i) {
    if (InternedCounter* entry = table->SlotLoad(i)) {
      entry->calls.store(0, std::memory_order_relaxed);
      entry->forwarded.store(0, std::memory_order_relaxed);
    }
  }
}

std::string ExportCountsJson() {
  const std::vector<SymbolCount> counts = SnapshotCounts();

  std::ostringstream out;
  out << "{\n";
  out << "  \"schema\": \"opencuda.forward.counts/1\",\n";
  out << "  \"source\": \"opencuda-forward-layer\",\n";
  out << "  \"symbols\": [\n";
  for (std::size_t i = 0; i < counts.size(); ++i) {
    const SymbolCount& item = counts[i];
    out << "    {\"library\": \"" << JsonEscape(item.library) << "\", ";
    out << "\"symbol\": \"" << JsonEscape(item.symbol) << "\", ";
    out << "\"calls\": " << item.calls << ", ";
    out << "\"forwarded\": " << item.forwarded << "}";
    if (i + 1 < counts.size()) {
      out << ",";
    }
    out << "\n";
  }
  out << "  ]\n";
  out << "}\n";
  return out.str();
}

}  // namespace forward
}  // namespace opencuda
